"""
Tests for t2t_replay.py (CHANGELOG_t2t_replay.md, Round 1) and the stage hooks of text_escape.py (CHANGELOG_text_escape.md, Round 3): the sources of a
text_to_text dataset tag and their license decisions, the token caps of the long targets, the rows read in the character space of a stage, the
per-epoch windows, the clean validation rows, and the marker file that tells a later stage which character space its starting weights live in.

Standard library only (no torch); everything runs in temporary folders and the project's real weights and progress files are compared before and after.
    python test_t2t_replay.py -v
"""
import csv
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import t2t_replay as TR  # noqa: E402
import text_escape as TE  # noqa: E402

ON = {"version": "v1", "digits": False}


def _real_state():
    w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(w)) if os.path.isdir(w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if "_progress" in n and n.endswith(".json")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real weights or progress files"


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["input", "target", "source", "aux"])
        w.writeheader()
        w.writerows(rows)


def make_data(tmp, escaped=True):
    """A data folder with the tag 'wide-full' (meta + train/val csv) and the tag 'long' (csv only, no meta)."""
    d = os.path.join(tmp, "data")
    os.makedirs(d)
    meta = {"wide_sources": ["orca_math", "sciq", "xsum"], "target_caps": {"orca_math": 512, "sciq": 32, "xsum": 64},
            "licenses": {"orca_math": {"decision": "ok", "license": ["mit"]},
                         "sciq": {"decision": "noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)", "license": ["cc-by-nc-3.0"]},
                         "xsum": {"decision": "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)", "license": ["unknown"]}}}
    if escaped:
        meta["text_escape"] = ON
    with open(os.path.join(d, "compiled_wide-full.meta.json"), "w") as f:
        json.dump(meta, f)
    esc = (lambda t: TE.escape(t)) if escaped else (lambda t: t)
    train = []
    for src in ["trivia_qa", "asqa", "orca_math", "sciq", "xsum"]:
        for i in range(30):
            train.append({"input": esc(f"{src} question {i} with a*b"), "target": esc(f"{src} answer {i} x^2"),
                          "source": src, "aux": "|".join(esc(a) for a in (f"alias {i} a_b", f"other {i}"))})
    write_csv(os.path.join(d, "train_wide-full.csv"), train)
    write_csv(os.path.join(d, "val_wide-full.csv"),
              [{"input": esc(f"{src} question {i} with a*b"), "target": esc("v"), "source": src, "aux": ""}
               for src in ["trivia_qa", "asqa", "orca_math"] for i in range(3, 9)])           # questions 3..8: 3..8 also occur in train
    write_csv(os.path.join(d, "train_long.csv"),
              [{"input": f"plain a*b {i}", "target": f"t{i}", "source": "trivia_qa", "aux": ""} for i in range(10)])
    return d


class TestSources(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="t2tr_")
        self.d = make_data(self.tmp)
        self.meta = TR.meta_for(self.d, "wide-full")

    def test_meta_of_a_tag_and_of_a_tag_without_one(self):
        self.assertEqual(self.meta["wide_sources"], ["orca_math", "sciq", "xsum"])
        self.assertEqual(TR.meta_for(self.d, "long"), {})
        self.assertEqual(TR.meta_for(self.d, "nonexistent"), {})

    def test_only_sources_the_license_gate_accepted_without_a_switch_are_clean(self):
        self.assertEqual(TR.clean_wide_sources(self.meta), ["orca_math"])
        flagged = TR.flagged_wide_sources(self.meta)
        self.assertEqual(sorted(flagged), ["sciq", "xsum"])
        self.assertIn("noncommercial", flagged["sciq"])
        self.assertIn("unverified", flagged["xsum"])
        self.assertEqual(TR.clean_wide_sources({}), [])

    def test_the_source_notation(self):
        self.assertEqual(TR.parse_sources("X", "", self.meta, default="old"), TR.OLD_SOURCES)
        self.assertEqual(TR.parse_sources("X", "old,wide", self.meta, default="old"), TR.OLD_SOURCES + ["orca_math"])
        self.assertEqual(TR.parse_sources("X", "asqa, orca_math", self.meta, default="old"), ["asqa", "orca_math"])
        self.assertEqual(TR.parse_sources("X", "", self.meta, default=TR.default_sources_text(self.meta)), TR.OLD_SOURCES + ["orca_math"])
        self.assertEqual(TR.default_sources_text({}), "old")

    def test_a_flagged_source_is_replayed_only_when_it_is_named(self):
        self.assertNotIn("sciq", TR.parse_sources("X", "old,wide", self.meta, default="old"))
        self.assertNotIn("xsum", TR.parse_sources("X", "old,wide", self.meta, default="old"))
        self.assertEqual(TR.parse_sources("X", "orca_math,sciq", self.meta, default="old"), ["orca_math", "sciq"])

    def test_bad_lists_raise(self):
        for raw in ("nonsense", "asqa,asqa", "old,asqa", ",", "docvqa"):
            with self.assertRaises(ValueError, msg=raw):
                TR.parse_sources("X", raw, self.meta, default="old")
        with self.assertRaises(ValueError):
            TR.parse_sources("X", "wide", {}, default="old")                          # a dataset with no wide sources
        with self.assertRaises(ValueError):
            TR.parse_sources("X", "orca_math", {}, default="old")                     # a source the dataset does not have

    def test_caps_are_the_metas_plus_asqa_for_the_chosen_sources_only(self):
        self.assertEqual(TR.target_caps(self.meta, ["asqa", "orca_math", "trivia_qa"]), {"asqa": 256, "orca_math": 512})
        self.assertEqual(TR.target_caps({}, ["asqa", "trivia_qa"]), {"asqa": 256})
        self.assertEqual(TR.target_caps(self.meta, ["sciq"]), {"sciq": 32})


class TestReadRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="t2tr_")
        self.d = make_data(self.tmp)
        self.meta = TR.meta_for(self.d, "wide-full")

    def test_filtered_and_in_the_layer_of_the_stage(self):
        rows = TR.read_rows(self.d, "wide-full", "train", ["asqa", "orca_math"], ON, meta=self.meta, per_source_cap=None)
        self.assertEqual(len(rows), 60)
        self.assertEqual({r["source"] for r in rows}, {"asqa", "orca_math"})
        self.assertTrue(all(r["image"] is None for r in rows))
        self.assertIn("a@sb", rows[0]["input"])                                       # recorded in the layer, wanted in the layer: unchanged

    def test_converted_to_plain_text_when_the_stage_has_no_layer(self):
        rows = TR.read_rows(self.d, "wide-full", "train", ["orca_math"], None, meta=self.meta, per_source_cap=None)
        self.assertIn("a*b", rows[0]["input"])
        self.assertNotIn("@", rows[0]["input"] + rows[0]["target"])
        self.assertEqual(rows[0]["aux"].split("|")[0], "alias 0 a_b")                  # each alias converted on its own, the real separator kept
        self.assertEqual(len(rows[0]["aux"].split("|")), 2)

    def test_a_dataset_without_a_layer_is_escaped_for_a_stage_that_has_one(self):
        rows = TR.read_rows(self.d, "long", "train", ["trivia_qa"], ON, per_source_cap=None)
        self.assertEqual(rows[0]["input"], "plain a@sb 0")

    def test_the_per_source_cap_keeps_that_many_rows_deterministically(self):
        a = TR.read_rows(self.d, "wide-full", "train", ["asqa", "orca_math"], ON, meta=self.meta, per_source_cap=10, seed=3)
        b = TR.read_rows(self.d, "wide-full", "train", ["asqa", "orca_math"], ON, meta=self.meta, per_source_cap=10, seed=3)
        c = TR.read_rows(self.d, "wide-full", "train", ["asqa", "orca_math"], ON, meta=self.meta, per_source_cap=10, seed=4)
        self.assertEqual(len(a), 20)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual({r["source"] for r in a}, {"asqa", "orca_math"})
        self.assertEqual(len({r["input"] for r in a}), 20)                             # a sample of distinct rows

    def test_the_prefix_names_the_sources(self):
        rows = TR.read_rows(self.d, "wide-full", "val", ["asqa"], ON, meta=self.meta, per_source_cap=None, prefix="t2t_")
        self.assertEqual({r["source"] for r in rows}, {"t2t_asqa"})

    def test_a_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            TR.read_rows(self.d, "nonexistent", "train", ["asqa"], None)


class TestWindows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="t2tr_")
        self.d = make_data(self.tmp)
        self.meta = TR.meta_for(self.d, "wide-full")
        self.train = TR.read_rows(self.d, "wide-full", "train", ["asqa", "orca_math"], ON, meta=self.meta, per_source_cap=None, prefix="t2t_")

    def test_pools_need_rows_for_every_source(self):
        pools = TR.pools_for(self.train, ["asqa", "orca_math"], 1, prefix="t2t_")
        self.assertEqual({k: len(v) for k, v in pools.items()}, {"asqa": 30, "orca_math": 30})
        with self.assertRaises(RuntimeError):
            TR.pools_for(self.train, ["asqa", "xsum"], 1, prefix="t2t_")

    def test_every_epoch_has_exactly_the_requested_rows_from_a_moving_window(self):
        pools = TR.pools_for(self.train, ["asqa", "orca_math"], 1, prefix="t2t_")
        e0, e1 = TR.rows_for_epoch(pools, 20, 0), TR.rows_for_epoch(pools, 20, 1)
        self.assertEqual((len(e0), len(e1)), (20, 20))
        self.assertEqual(sorted({r["source"] for r in e0}), ["t2t_asqa", "t2t_orca_math"])
        self.assertEqual(sum(r["source"] == "t2t_asqa" for r in e0), 10)
        self.assertFalse({r["input"] for r in e0} & {r["input"] for r in e1})            # a new window each epoch
        self.assertEqual(TR.rows_for_epoch(pools, 20, 1), e1)                            # a resumed run rebuilds the same rows from the epoch number
        self.assertEqual(len(TR.rows_for_epoch(pools, 20, 7)), 20)                       # wraps

    def test_uneven_totals_are_split_without_losing_a_row(self):
        self.assertEqual(sum(TR.split_evenly(7, 3)), 7)
        self.assertEqual(TR.split_evenly(7, 3), [3, 2, 2])
        pools = TR.pools_for(self.train, ["asqa", "orca_math"], 1, prefix="t2t_")
        self.assertEqual(len(TR.rows_for_epoch(pools, 7, 0)), 7)

    def test_validation_rows_exclude_questions_trained_on(self):
        val = TR.read_rows(self.d, "wide-full", "val", ["asqa", "orca_math"], ON, meta=self.meta, per_source_cap=None, prefix="t2t_")
        # val questions are 3..8 and training questions are 0..29 of the same source: every val question was trained on
        picked, avail = TR.clean_val_rows(self.train, val, ["asqa", "orca_math"], 6, 0, prefix="t2t_")
        self.assertEqual(picked, [])
        self.assertEqual(avail, {"asqa": 0, "orca_math": 0})
        small_train = [r for r in self.train if int(r["input"].split()[2]) < 3]            # training questions 0..2 only
        picked, avail = TR.clean_val_rows(small_train, val, ["asqa", "orca_math"], 6, 0, prefix="t2t_")
        self.assertEqual(len(picked), 6)
        self.assertEqual(avail, {"asqa": 6, "orca_math": 6})


class TestMarkers(unittest.TestCase):
    def setUp(self):
        self.w = tempfile.mkdtemp(prefix="marker_")

    def test_round_trip_and_the_unmarked_weights(self):
        self.assertIsNone(TE.read_marker(self.w, "t2t_stage2_long_p1"))
        self.assertIsNone(TE.read_marker(self.w, None))
        path = TE.write_marker(self.w, "ocr2t", ON)
        self.assertTrue(path.endswith("ocr2t_text_escape.json"))
        self.assertEqual(TE.read_marker(self.w, "ocr2t"), ON)
        self.assertEqual(sorted(os.listdir(self.w)), ["ocr2t_text_escape.json"])           # no temporary file left behind

    def test_no_marker_is_written_when_the_layer_is_off(self):
        self.assertIsNone(TE.write_marker(self.w, "ocr2t", None))
        self.assertEqual(os.listdir(self.w), [])

    def test_the_file_is_the_one_text_to_text_writes(self):
        sys.path.insert(0, ROOT)
        self.assertEqual(TE.marker_path("w", "t2t_stage2_wide-full_cf"), os.path.join("w", "t2t_stage2_wide-full_cf_text_escape.json"))

    def test_an_existing_marker_that_says_something_else_is_never_overwritten(self):
        TE.write_marker(self.w, "ocr2t", ON)
        TE.write_marker(self.w, "ocr2t", ON)                                              # the same setting again is fine
        with self.assertRaises(ValueError):
            TE.write_marker(self.w, "ocr2t", {"version": "v1", "digits": True})
        self.assertEqual(TE.read_marker(self.w, "ocr2t"), ON)


class TestResolveLayer(unittest.TestCase):
    def test_unset_follows_the_starting_weights(self):
        self.assertEqual(TE.resolve_layer("X", "", "", ON, "cf"), ON)
        self.assertIsNone(TE.resolve_layer("X", "", "", None, "p1"))
        self.assertIsNone(TE.resolve_layer("X", None, None, None, "a fresh start"))
        out = TE.resolve_layer("X", "", "", ON, "cf")
        out["digits"] = True                                                              # a copy: the marker's dict is not shared
        self.assertEqual(TE.resolve_layer("X", "", "", ON, "cf"), ON)

    def test_an_explicit_value_that_agrees_is_accepted(self):
        self.assertEqual(TE.resolve_layer("X", "1", "", ON, "cf"), ON)
        self.assertIsNone(TE.resolve_layer("X", "0", "", None, "p1"))
        self.assertEqual(TE.resolve_layer("X", "1", "1", {"version": "v1", "digits": True}, "cf"), {"version": "v1", "digits": True})

    def test_an_explicit_value_that_contradicts_the_weights_raises_and_says_how_to_proceed(self):
        for raw, digits, marker in (("0", "", ON), ("1", "", None), ("1", "1", ON), ("1", "", {"version": "v1", "digits": True})):
            with self.assertRaises(ValueError, msg=(raw, digits, marker)) as cm:
                TE.resolve_layer("R2T_TEXT_ESCAPE", raw, digits, marker, "the weights")
            self.assertIn("R2T_TEXT_ESCAPE", str(cm.exception))
            self.assertIn("unset", str(cm.exception))

    def test_malformed_switches_raise(self):
        for raw, digits in (("2", ""), ("yes", ""), ("0", "1"), ("", "1")):
            with self.assertRaises(ValueError, msg=(raw, digits)):
                TE.parse_switch("X", raw, digits)


class TestConvert(unittest.TestCase):
    def test_conversion_between_settings(self):
        plain = "a*b and x^2 {y} me@s.com"
        escaped = TE.escape(plain)
        self.assertEqual(TE.convert(plain, None, ON), escaped)
        self.assertEqual(TE.convert(escaped, ON, None), TE.canonicalize(plain))
        self.assertEqual(TE.convert(escaped, ON, ON), escaped)
        self.assertEqual(TE.convert(plain, None, None), plain)
        self.assertEqual(TE.convert("", None, ON), "")
        digits = {"version": "v1", "digits": True}
        self.assertEqual(TE.convert(escaped, ON, digits), TE.escape(plain, digits=True))
        self.assertEqual(TE.unescape(TE.convert(escaped, ON, digits)), TE.unescape(escaped))

    def test_aliases_are_converted_one_by_one(self):
        aux = "a*b|c_d|e"
        out = TE.convert_aliases(aux, None, ON)
        self.assertEqual(out, TE.escape_aliases(aux))
        self.assertEqual(len(out.split("|")), 3)
        self.assertEqual(TE.convert_aliases(out, ON, None), "a*b|c_d|e")
        self.assertEqual(TE.convert_aliases("", None, ON), "")


if __name__ == "__main__":
    unittest.main()
