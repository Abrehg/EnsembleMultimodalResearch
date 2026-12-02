"""
Tests for tools/derive_wide_dataset.py (CHANGELOG_derive_wide_dataset.md, Round 1): a tag made from another by filtering out wide sources keeps every other row,
split and order byte for byte, rewrites the meta, never touches the source tag or the base dataset, publishes compiled_<tag>.csv last, and refuses when the
record and the files disagree. Temporary folders only; the real data folder is never named.
    ~/t2tenv/bin/python test_derive_wide_dataset.py -v
"""
import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_wide_licenses  # noqa: E402
import derive_wide_dataset as D  # noqa: E402

FIELDS = ["input", "target", "source", "aux"]
WIDE = ["gsm8k", "orca_math", "qasc", "cnn_dailymail"]
BASE = ["logi_glue", "trivia_qa", "asqa"]
AWKWARD = 'a "quoted" line,\nwith a newline, a comma, é » and a tab\t'


def row(source, i, split):
    return {"input": f"{source} question {i} {AWKWARD if i % 3 == 0 else ''}", "target": f"{source} answer {i}\r\nsecond line" if i % 4 == 0 else f"{source} answer {i}",
            "source": source, "aux": json.dumps([f"{source}-{i}"])}


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_tag(data, tag, n_train=12, n_val=3, wide=None, text_escape=None, extends="long"):
    """A small finished wide tag: base rows in train / val, wide rows in train / val, compiled = the wide rows only (as text_to_text writes them)."""
    WIDE = wide or globals()["WIDE"]
    train = [row(s, i, "train") for i in range(n_train) for s in BASE + WIDE]
    val = [row(s, 100 + i, "val") for i in range(n_val) for s in BASE + WIDE]
    compiled = [r for r in train + val if r["source"] in WIDE]
    # the order is part of what must survive: interleave deterministically
    train.sort(key=lambda r: (hash_key(r), r["source"]))
    val.sort(key=lambda r: (hash_key(r), r["source"]))
    write_rows(os.path.join(data, f"train_{tag}.csv"), train)
    write_rows(os.path.join(data, f"val_{tag}.csv"), val)
    write_rows(os.path.join(data, f"compiled_{tag}.csv"), compiled)
    per_source = {s: sum(1 for r in compiled if r["source"] == s) for s in WIDE}
    meta = {"caps": {"max_input_len": 128, "input_len_overrides": {"logi_glue": 384, **{s: {"qasc": 140, "cnn_dailymail": 220}.get(s, 200) for s in WIDE}}}, "rows": len(compiled),
            "per_source": per_source, "extends": extends, "stage2_set": "wide", "wide_sources": WIDE,
            "licenses": {s: {"repo": f"org/{s}", "license": ["mit"], "decision": "ok"} for s in WIDE},
            "dropped": {s: {"too_long": 1, "kept": per_source[s]} for s in WIDE},
            "full": True, "target_caps": {s: {"gsm8k": 256, "orca_math": 512, "qasc": 32, "cnn_dailymail": 128}.get(s, 64) for s in WIDE}, "math_levels": [1, 2, 3, 4, 5],
            "text_escape": text_escape if text_escape is not None else {"version": "v1", "digits": False}}
    with open(os.path.join(data, f"compiled_{tag}.meta.json"), "w") as f:
        json.dump(meta, f)
    return meta


def hash_key(r):
    return hashlib.md5((r["input"] + r["source"]).encode()).hexdigest()


def read_text(path):
    with open(path, "rb") as f:
        return f.read()


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data = self._tmp.name
        self.meta = build_tag(self.data, "wide-clean")

    def tearDown(self):
        self._tmp.cleanup()

    def quiet(self, *args, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = D.derive(*args, **kw)
        return result, buf.getvalue()

    def files(self, tag):
        return {k: os.path.join(self.data, f"{k}_{tag}.csv") for k in D.KINDS}


class TestDerive(Base):
    def test_every_other_row_survives_byte_for_byte_in_the_same_order(self):
        self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        for kind in D.KINDS:
            with open(os.path.join(self.data, f"{kind}_wide-clean.csv"), newline="", encoding="utf-8") as f:
                kept = [r for r in csv.DictReader(f) if r["source"] != "cnn_dailymail"]
            expected = os.path.join(self.data, f"expected_{kind}.csv")
            write_rows(expected, kept)
            self.assertEqual(read_text(expected), read_text(os.path.join(self.data, f"{kind}_wide-core.csv")), kind)     # awkward text included

    def test_the_validation_rows_of_the_kept_sources_are_the_same_rows(self):
        self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        def val_rows(tag):
            with open(os.path.join(self.data, f"val_{tag}.csv"), newline="", encoding="utf-8") as f:
                return [r for r in csv.DictReader(f)]
        old, new = val_rows("wide-clean"), val_rows("wide-core")
        self.assertEqual([r for r in old if r["source"] != "cnn_dailymail"], new)
        self.assertTrue(any(r["source"] == "logi_glue" for r in new))          # the base rows are all still there
        self.assertFalse(any(r["source"] == "cnn_dailymail" for r in new))

    def test_the_source_tag_is_not_modified(self):
        before = {k: sha(p) for k, p in self.files("wide-clean").items()}
        before_meta = sha(os.path.join(self.data, "compiled_wide-clean.meta.json"))
        self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        self.assertEqual(before, {k: sha(p) for k, p in self.files("wide-clean").items()})
        self.assertEqual(before_meta, sha(os.path.join(self.data, "compiled_wide-clean.meta.json")))

    def test_the_meta_drops_the_source_everywhere_and_records_where_it_came_from(self):
        result, _ = self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        with open(os.path.join(self.data, "compiled_wide-core.meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta, result)
        self.assertEqual(meta["wide_sources"], ["gsm8k", "orca_math", "qasc"])
        self.assertEqual(set(meta["per_source"]), {"gsm8k", "orca_math", "qasc"})
        self.assertEqual(meta["rows"], sum(self.meta["per_source"][s] for s in ("gsm8k", "orca_math", "qasc")))
        self.assertEqual(set(meta["licenses"]), {"gsm8k", "orca_math", "qasc"})
        self.assertEqual(set(meta["dropped"]), {"gsm8k", "orca_math", "qasc"})
        self.assertEqual(set(meta["target_caps"]), {"gsm8k", "orca_math", "qasc"})
        self.assertEqual(meta["caps"]["input_len_overrides"], {"logi_glue": 384, "gsm8k": 200, "orca_math": 200, "qasc": 140})     # cnn_dailymail's goes, the base source's stays
        for key in ("extends", "stage2_set", "full", "math_levels", "text_escape"):
            self.assertEqual(meta[key], self.meta[key], key)
        self.assertEqual(meta["derived_from"]["tag"], "wide-clean")
        self.assertEqual(meta["derived_from"]["removed_sources"], ["cnn_dailymail"])
        self.assertEqual(meta["derived_from"]["removed_rows"]["compiled"], {"cnn_dailymail": self.meta["per_source"]["cnn_dailymail"]})
        self.assertEqual(self.meta["rows"], len(self.meta["per_source"]) and sum(self.meta["per_source"].values()))     # the fixture itself is consistent

    def test_the_derived_tag_passes_the_license_check_and_does_not_list_the_dropped_source(self):
        self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_wide_licenses.main([self.data, "wide-core"])
        self.assertEqual(code, 0)
        self.assertNotIn("cnn_dailymail", buf.getvalue())

    def test_two_sources_can_be_dropped_at_once(self):
        self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail", "qasc"])
        with open(os.path.join(self.data, "compiled_wide-core.meta.json")) as f:
            self.assertEqual(json.load(f)["wide_sources"], ["gsm8k", "orca_math"])

    def test_a_dry_run_reads_and_writes_nothing(self):
        before = sorted(os.listdir(self.data))
        result, out = self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"], dry_run=True)
        self.assertEqual(sorted(os.listdir(self.data)), before)
        self.assertIn("dry run", out)
        self.assertNotIn("cnn_dailymail", result["wide_sources"])

    def test_compiled_csv_is_published_last_and_no_temporary_file_is_left(self):
        order = []
        real = os.replace
        def spy(a, b):
            order.append(os.path.basename(b))
            return real(a, b)
        with mock.patch("derive_wide_dataset.os.replace", spy):
            self.quiet(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        self.assertEqual(order[-1], "compiled_wide-core.csv")
        self.assertEqual(set(order), {"train_wide-core.csv", "val_wide-core.csv", "compiled_wide-core.meta.json", "compiled_wide-core.csv"})
        self.assertFalse([f for f in os.listdir(self.data) if f.endswith(".tmp")])


class TestRefusals(Base):
    def refused(self, *args, **kw):
        before = sorted(os.listdir(self.data))
        with self.assertRaises(D.Refused) as ctx:
            with contextlib.redirect_stdout(io.StringIO()):
                D.derive(*args, **kw)
        self.assertEqual(sorted(os.listdir(self.data)), before, "a refusal must leave the folder exactly as it was (no partial or temporary file)")
        return str(ctx.exception)

    def test_a_base_source_cannot_be_dropped(self):
        msg = self.refused(self.data, "wide-clean", "wide-core", ["logi_glue"])
        self.assertIn("not wide sources", msg)
        self.assertIn("base dataset is never touched", msg)

    def test_a_source_that_is_not_in_the_tag_cannot_be_dropped(self):
        self.assertIn("not wide sources", self.refused(self.data, "wide-clean", "wide-core", ["sciq"]))

    def test_dropping_every_wide_source_is_refused(self):
        self.assertIn("nothing would be left", self.refused(self.data, "wide-clean", "wide-core", WIDE))

    def test_an_existing_file_of_the_new_tag_is_never_overwritten(self):
        for name in ("train_wide-core.csv", "compiled_wide-core.meta.json"):
            path = os.path.join(self.data, name)
            with open(path, "w") as f:
                f.write("keep me")
            self.assertIn("already has files", self.refused(self.data, "wide-clean", "wide-core", ["cnn_dailymail"]))
            with open(path) as f:
                self.assertEqual(f.read(), "keep me")
            os.remove(path)

    def test_a_missing_source_tag_or_file_is_refused(self):
        self.assertIn("is missing", self.refused(self.data, "nope", "wide-core", ["cnn_dailymail"]))
        os.remove(os.path.join(self.data, "val_wide-clean.csv"))
        self.assertIn("is missing", self.refused(self.data, "wide-clean", "wide-core", ["cnn_dailymail"]))

    def test_bad_tags_and_empty_drop_are_refused(self):
        self.assertIn("differ", self.refused(self.data, "wide-clean", "wide-clean", ["cnn_dailymail"]))
        self.assertIn("not a usable tag", self.refused(self.data, "wide-clean", "../escape", ["cnn_dailymail"]))
        self.assertIn("names no source", self.refused(self.data, "wide-clean", "wide-core", []))

    def test_a_record_that_disagrees_with_the_files_is_refused_and_leaves_no_partial_tag(self):
        path = os.path.join(self.data, "compiled_wide-clean.meta.json")
        with open(path) as f:
            meta = json.load(f)
        meta["per_source"]["cnn_dailymail"] += 5
        with open(path, "w") as f:
            json.dump(meta, f)
        self.assertIn("disagree", self.refused(self.data, "wide-clean", "wide-core", ["cnn_dailymail"]))

    def test_a_split_that_disagrees_with_the_compiled_file_is_refused(self):
        train = os.path.join(self.data, "train_wide-clean.csv")
        with open(train, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        dropped_one = False
        kept = []
        for r in rows:
            if r["source"] == "gsm8k" and not dropped_one:
                dropped_one = True
                continue
            kept.append(r)
        write_rows(train, kept)
        self.assertIn("compiled_wide-clean.csv", self.refused(self.data, "wide-clean", "wide-core", ["cnn_dailymail"]))

    def test_a_crash_while_writing_leaves_no_temporary_file(self):
        with mock.patch("derive_wide_dataset.json.dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                with contextlib.redirect_stdout(io.StringIO()):
                    D.derive(self.data, "wide-clean", "wide-core", ["cnn_dailymail"])
        self.assertFalse([f for f in os.listdir(self.data) if "wide-core" in f])


NEW = ["dolly_open", "oasst1"]


class TestAddFrom(Base):
    """Round 2: --add-from appends the wide sources of another finished tag (wide-newsrc: only the sources added to a mix) to a derived tag."""

    def setUp(self):
        super().setUp()
        self.add_meta = build_tag(self.data, "wide-newsrc", n_train=7, n_val=2, wide=NEW)

    def rows(self, kind, tag):
        with open(os.path.join(self.data, f"{kind}_{tag}.csv"), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def go(self, **kw):
        return self.quiet(self.data, "wide-clean", "wide-bal", kw.pop("drop", ["cnn_dailymail"]), add_from="wide-newsrc", **kw)

    def test_the_kept_rows_stay_byte_for_byte_and_the_added_rows_follow_them(self):
        self.go()
        for kind in D.KINDS:
            old = [r for r in self.rows(kind, "wide-clean") if r["source"] != "cnn_dailymail"]
            added = [r for r in self.rows(kind, "wide-newsrc") if r["source"] in NEW]
            expected = os.path.join(self.data, f"expected_{kind}.csv")
            write_rows(expected, old + added)
            self.assertEqual(read_text(expected), read_text(os.path.join(self.data, f"{kind}_wide-bal.csv")), kind)

    def test_the_old_validation_rows_are_the_same_rows_and_the_new_sources_bring_their_own(self):
        self.go()
        new_val = self.rows("val", "wide-bal")
        old_val = [r for r in self.rows("val", "wide-clean") if r["source"] != "cnn_dailymail"]
        self.assertEqual(new_val[:len(old_val)], old_val)
        self.assertEqual({r["source"] for r in new_val[len(old_val):]}, set(NEW))
        self.assertEqual(len(new_val) - len(old_val), 2 * len(NEW))              # 2 validation rows per added source in the fixture
        train_sources = {r["source"] for r in self.rows("train", "wide-bal")}
        self.assertTrue(set(NEW) <= train_sources and "cnn_dailymail" not in train_sources)
        self.assertTrue({"logi_glue", "trivia_qa", "asqa"} <= train_sources)      # the base rows come from the source tag, once
        base_train = [r for r in self.rows("train", "wide-bal") if r["source"] == "logi_glue"]
        self.assertEqual(len(base_train), len([r for r in self.rows("train", "wide-clean") if r["source"] == "logi_glue"]))

    def test_the_added_tags_base_rows_are_ignored_and_the_source_tag_and_added_tag_are_not_modified(self):
        before = {k: sha(p) for k, p in {**self.files("wide-clean"), **{f"n{k}": v for k, v in self.files("wide-newsrc").items()}}.items()}
        self.go()
        after = {k: sha(p) for k, p in {**self.files("wide-clean"), **{f"n{k}": v for k, v in self.files("wide-newsrc").items()}}.items()}
        self.assertEqual(before, after)

    def test_the_meta_merges_the_added_sources(self):
        result, _ = self.go()
        with open(os.path.join(self.data, "compiled_wide-bal.meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta, result)
        self.assertEqual(meta["wide_sources"], ["gsm8k", "orca_math", "qasc"] + NEW)
        n_old = sum(self.meta["per_source"][s] for s in ("gsm8k", "orca_math", "qasc"))
        self.assertEqual(meta["per_source"], {**{s: self.meta["per_source"][s] for s in ("gsm8k", "orca_math", "qasc")}, **{s: self.add_meta["per_source"][s] for s in NEW}})
        self.assertEqual(meta["rows"], n_old + sum(self.add_meta["per_source"].values()))
        self.assertEqual(set(meta["licenses"]), {"gsm8k", "orca_math", "qasc"} | set(NEW))
        self.assertEqual(set(meta["target_caps"]), {"gsm8k", "orca_math", "qasc"} | set(NEW))
        self.assertEqual(meta["caps"]["input_len_overrides"], {"dolly_open": 200, "gsm8k": 200, "logi_glue": 384, "oasst1": 200, "orca_math": 200, "qasc": 140})
        self.assertEqual(meta["derived_from"]["added_from"]["tag"], "wide-newsrc")
        self.assertEqual(meta["derived_from"]["added_from"]["sources"], NEW)
        self.assertEqual(meta["derived_from"]["added_from"]["added_rows"]["compiled"], {s: self.add_meta["per_source"][s] for s in NEW})
        for key in ("extends", "stage2_set", "full", "text_escape"):
            self.assertEqual(meta[key], self.meta[key], key)

    def test_the_license_check_lists_every_source_of_the_new_tag(self):
        self.go()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_wide_licenses.main([self.data, "wide-bal"])
        self.assertEqual(code, 0)
        for s in NEW + ["gsm8k"]:
            self.assertIn(s, buf.getvalue())
        self.assertNotIn("cnn_dailymail", buf.getvalue())

    def test_nothing_needs_dropping_when_something_is_added(self):
        result, _ = self.go(drop=[])
        self.assertEqual(result["wide_sources"], WIDE + NEW)
        self.assertEqual(len(self.rows("train", "wide-bal")), len(self.rows("train", "wide-clean")) + 7 * len(NEW))

    def test_a_dry_run_with_add_from_writes_nothing(self):
        before = sorted(os.listdir(self.data))
        result, out = self.go(dry_run=True)
        self.assertEqual(sorted(os.listdir(self.data)), before)
        self.assertIn("adding", out)
        self.assertEqual(result["wide_sources"][-2:], NEW)

    def test_the_command_line_takes_add_from(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/derive_wide_dataset.py"), self.data, "wide-clean", "wide-bal", "--drop", "cnn_dailymail", "--add-from", "wide-newsrc"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("wrote 'wide-bal'", r.stdout)


class TestAddFromRefusals(Base):
    def setUp(self):
        super().setUp()
        build_tag(self.data, "wide-newsrc", n_train=7, n_val=2, wide=NEW)

    def refused(self, drop=("cnn_dailymail",), add="wide-newsrc"):
        before = sorted(os.listdir(self.data))
        with self.assertRaises(D.Refused) as ctx:
            with contextlib.redirect_stdout(io.StringIO()):
                D.derive(self.data, "wide-clean", "wide-bal", list(drop), add_from=add)
        self.assertEqual(sorted(os.listdir(self.data)), before, "a refusal leaves the folder exactly as it was")
        return str(ctx.exception)

    def test_a_source_that_would_appear_twice_is_refused(self):
        build_tag(self.data, "wide-dup", n_train=5, n_val=2, wide=["qasc", "oasst1"])
        self.assertIn("appear twice", self.refused(add="wide-dup"))                 # qasc is a kept source of wide-clean
        self.assertNotIn("appear twice", D.derive.__doc__ or "")

    def test_a_dropped_source_may_come_back_from_the_added_tag(self):
        build_tag(self.data, "wide-back", n_train=5, n_val=2, wide=["cnn_dailymail"])
        with contextlib.redirect_stdout(io.StringIO()):
            result = D.derive(self.data, "wide-clean", "wide-bal", ["cnn_dailymail"], add_from="wide-back")
        self.assertIn("cnn_dailymail", result["wide_sources"])

    def test_tags_that_disagree_on_the_text_layer_the_base_or_the_cap_are_refused(self):
        build_tag(self.data, "wide-raw2", n_train=5, n_val=2, wide=["quartz"], text_escape={"version": "v1", "digits": True})
        self.assertIn("one character space", self.refused(add="wide-raw2"))
        build_tag(self.data, "wide-other", n_train=5, n_val=2, wide=["quartz"], extends="other")
        self.assertIn("'extends'", self.refused(add="wide-other"))
        path = os.path.join(self.data, "compiled_wide-newsrc.meta.json")
        with open(path) as f:
            meta = json.load(f)
        meta["caps"]["max_input_len"] = 96
        with open(path, "w") as f:
            json.dump(meta, f)
        self.assertIn("word caps differ", self.refused())

    def test_a_missing_added_tag_or_the_same_tag_is_refused(self):
        self.assertIn("is missing", self.refused(add="wide-nope"))
        self.assertIn("other than", self.refused(add="wide-clean"))
        self.assertIn("other than", self.refused(add="wide-bal"))

    def test_a_record_or_split_that_disagrees_with_the_added_files_is_refused(self):
        path = os.path.join(self.data, "compiled_wide-newsrc.meta.json")
        with open(path) as f:
            meta = json.load(f)
        meta["per_source"]["oasst1"] += 3
        with open(path, "w") as f:
            json.dump(meta, f)
        self.assertIn("disagree", self.refused())

    def test_the_columns_must_match(self):
        path = os.path.join(self.data, "train_wide-newsrc.csv")
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["input", "target", "source", "aux", "extra"])
            w.writeheader()
            w.writerows([{**r, "extra": ""} for r in rows])
        self.assertIn("columns", self.refused())

    def test_without_drop_and_without_add_from_it_is_still_refused(self):
        with self.assertRaises(D.Refused):
            with contextlib.redirect_stdout(io.StringIO()):
                D.derive(self.data, "wide-clean", "wide-bal", [])


class TestCommandLine(Base):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "tools/derive_wide_dataset.py"), *args], capture_output=True, text=True)

    def test_exit_codes(self):
        ok = self.run_cli(self.data, "wide-clean", "wide-core", "--drop", "cnn_dailymail")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertIn("wrote 'wide-core'", ok.stdout)
        again = self.run_cli(self.data, "wide-clean", "wide-core", "--drop", "cnn_dailymail")
        self.assertEqual(again.returncode, 2)
        self.assertIn("REFUSED", again.stdout)
        base = self.run_cli(self.data, "wide-clean", "wide-other", "--drop", "logi_glue")
        self.assertEqual(base.returncode, 2)

    def test_it_is_standard_library_only(self):
        src = open(os.path.join(ROOT, "tools/derive_wide_dataset.py"), encoding="utf-8").read()
        for name in ("torch", "numpy", "pandas", "text_to_text", "datasets"):
            self.assertNotIn(f"import {name}", src, name)


if __name__ == "__main__":
    unittest.main()
