"""Tests for stage_gates.py (CHANGELOG_stage_gates.md): record, check and require, with a tripwire on the project's real gate folder."""
import json
import os
import shutil
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_GATES = os.path.join(ROOT, "Logs", "gates")


def _listing():
    return sorted((f, os.path.getmtime(os.path.join(REAL_GATES, f))) for f in os.listdir(REAL_GATES)) if os.path.isdir(REAL_GATES) else None


_BEFORE = _listing()


def tearDownModule():
    assert _listing() == _BEFORE, "a test changed the project's real gate records"


class TestGates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="gates_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.saved = {k: os.environ.get(k) for k in ("STAGE_GATE_DIR", "STAGE_GATES")}
        os.environ["STAGE_GATE_DIR"] = os.path.join(self.tmp, "gates")
        os.environ.pop("STAGE_GATES", None)
        self.addCleanup(self.restore)
        import stage_gates
        self.g = stage_gates
        self.w = os.path.join(self.tmp, "enc_best_epoch_0001.pt")
        with open(self.w, "wb") as f:
            f.write(b"x" * 100)

    def restore(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_missing_record_stops_the_stage_with_the_instruction(self):
        with self.assertRaises(self.g.GateError) as cm:
            self.g.require("ocr_encoder", [self.w], how_to_run="sbatch ocr_read_pretrain.sh --gate-only", log=lambda m: None)
        self.assertIn("no record", str(cm.exception))
        self.assertIn("sbatch ocr_read_pretrain.sh --gate-only", str(cm.exception))

    def test_passed_record_for_the_same_file_is_accepted(self):
        self.g.write_record("ocr_encoder", True, {"rel_l2_page_vs_blank": 0.4}, {"min": 0.1}, [self.w])
        rec = self.g.require("ocr_encoder", [self.w], log=lambda m: None)
        self.assertTrue(rec["passed"])

    def test_failed_record_stops_the_stage_and_shows_the_numbers(self):
        self.g.write_record("ocr_encoder", False, {"rel_l2_page_vs_blank": 0.0011}, {"min": 0.1}, [self.w])
        with self.assertRaises(self.g.GateError) as cm:
            self.g.require("ocr_encoder", [self.w], log=lambda m: None)
        self.assertIn("FAILED", str(cm.exception))
        self.assertIn("0.0011", str(cm.exception))

    def test_a_record_does_not_transfer_to_other_weights(self):
        self.g.write_record("ocr_encoder", True, {}, {}, [self.w])
        other = os.path.join(self.tmp, "enc_best_epoch_0002.pt")
        with open(other, "wb") as f:
            f.write(b"y" * 100)
        with self.assertRaises(self.g.GateError) as cm:
            self.g.require("ocr_encoder", [other], log=lambda m: None)
        self.assertIn("other weights", str(cm.exception))
        with open(self.w, "ab") as f:                      # same name, different size: also another file
            f.write(b"z")
        with self.assertRaises(self.g.GateError):
            self.g.require("ocr_encoder", [self.w], log=lambda m: None)

    def test_switches(self):
        os.environ["STAGE_GATES"] = "off"
        msgs = []
        self.assertIsNone(self.g.require("never_written", [self.w], log=msgs.append))
        self.assertIn("NOT checked", msgs[0])
        os.environ["STAGE_GATES"] = "warn"
        msgs.clear()
        self.assertIsNone(self.g.require("never_written", [self.w], log=msgs.append))
        self.assertIn("WARNING", msgs[0])
        os.environ["STAGE_GATES"] = "banana"
        with self.assertRaises(ValueError):
            self.g.require("x", [], log=lambda m: None)

    def test_record_is_valid_json_and_names_are_checked(self):
        path = self.g.write_record("g1", True, {"a": 1.5}, {"b": 2}, [self.w], notes="n")
        with open(path) as f:
            rec = json.load(f)
        self.assertEqual(rec["subjects"], [{"file": "enc_best_epoch_0001.pt", "bytes": 100}])
        with self.assertRaises(ValueError):
            self.g.record_path("../escape")

    def test_no_subjects_means_the_record_alone_is_enough(self):
        self.g.write_record("data_ready", True, {}, {})
        self.assertTrue(self.g.check("data_ready")[0])


if __name__ == "__main__":
    unittest.main()
