"""
Tests for tools/check_wide_licenses.py (CHANGELOG_check_wide_licenses.md, Round 1): the table of a tag's wide sources with their card licenses and the gate's
decisions, and the exit codes (0 clean, 3 not clean, 2 no record). Temporary folders only.
    ~/t2tenv/bin/python test_check_wide_licenses.py -v
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_wide_licenses as C  # noqa: E402

# What the user's check of compiled_wide-full.meta.json printed on 2026-10-30 (the decisions the gate recorded when cf's dataset was built).
WIDE_FULL = {"gsm8k": "ok", "orca_math": "ok", "math_l1_3": "ok", "dolly_ctx": "ok",
             "sciq": "noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)", "arc": "ok", "ecqa": "ok",
             "xsum": "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)"}
LICENSE_OF = {"sciq": ["cc-by-nc-3.0"], "xsum": ["unknown"], "qasc": ["cc-by-4.0"], "cnn_dailymail": ["apache-2.0"]}


def meta_of(decisions):
    return {"wide_sources": list(decisions),
            "licenses": {s: {"repo": f"org/{s}", "license": LICENSE_OF.get(s, ["mit"]), "decision": d} for s, d in decisions.items()}}


class TestCheckWideLicenses(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, tag, meta):
        with open(os.path.join(self.data, f"compiled_{tag}.meta.json"), "w") as f:
            json.dump(meta, f)

    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = C.main(list(args))
        return rc, out.getvalue()

    def test_the_table_lists_sources_in_the_metas_order(self):
        rows = C.table(meta_of(WIDE_FULL))
        self.assertEqual([r[0] for r in rows], list(WIDE_FULL))
        self.assertEqual(rows[4], ("sciq", ["cc-by-nc-3.0"], "noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)", "org/sciq"))

    def test_the_wide_full_record_is_not_clean_and_names_sciq_and_xsum(self):
        self.write("wide-full", meta_of(WIDE_FULL))
        rc, out = self.run_main(self.data, "wide-full")
        self.assertEqual(rc, C.NOT_OK)
        self.assertIn("NOT CLEAN: ['sciq', 'xsum']", out)
        self.assertIn("cc-by-nc-3.0", out)
        self.assertIn("unknown", out)

    def test_the_replacement_record_is_clean(self):
        clean = {**{k: v for k, v in WIDE_FULL.items() if k not in ("sciq", "xsum")}, "qasc": "ok", "cnn_dailymail": "ok"}
        self.write("wide-clean", meta_of(clean))
        rc, out = self.run_main(self.data, "wide-clean")
        self.assertEqual(rc, C.OK)
        self.assertIn("every wide source passed the license gate without a switch", out)
        self.assertIn("cc-by-4.0", out)
        self.assertIn("apache-2.0", out)
        self.assertNotIn("NOT CLEAN", out)

    def test_a_source_without_a_record_is_not_clean(self):
        meta = meta_of({"gsm8k": "ok", "qasc": "ok"})
        del meta["licenses"]["qasc"]
        self.write("t", meta)
        rc, out = self.run_main(self.data, "t")
        self.assertEqual(rc, C.NOT_OK)
        self.assertIn("NOT CLEAN: ['qasc']", out)
        self.assertIn("not recorded", out)

    def test_a_missing_or_empty_record_is_exit_2(self):
        rc, out = self.run_main(self.data, "nothing")
        self.assertEqual(rc, C.NO_META)
        self.assertIn("missing or lists no wide sources", out)
        self.write("empty", {"wide_sources": [], "licenses": {}})
        self.assertEqual(self.run_main(self.data, "empty")[0], C.NO_META)
        self.assertEqual(self.run_main(self.data)[0], C.NO_META)                      # wrong argument count

    def test_it_runs_as_a_script_with_only_the_standard_library(self):
        self.write("wide-full", meta_of(WIDE_FULL))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/check_wide_licenses.py"), self.data, "wide-full"], cwd=self.data, capture_output=True, text=True)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("NOT CLEAN: ['sciq', 'xsum']", r.stdout)

    def test_it_only_reads(self):
        self.write("wide-full", meta_of(WIDE_FULL))
        before = sorted(os.listdir(self.data))
        self.run_main(self.data, "wide-full")
        self.assertEqual(sorted(os.listdir(self.data)), before)


if __name__ == "__main__":
    unittest.main()
