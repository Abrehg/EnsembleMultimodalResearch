"""
Tests for the checkpoint guards of text_to_text.py (CHANGELOG_text_to_text.md, Round 31): T2T_CKPT_MAX_FAILS (stop after n consecutive failed saves),
T2T_CKPT_PREFLIGHT_GB (write real bytes before training), and the check that a stage whose last save failed is not marked complete. Job 4889111
trained 12 epochs over 18 hours with every save after the first failing (a full quota) and ended with an error in the very last step.
train_stage itself is covered by `tools/mock_runs.py ckpt-guard`. Everything runs in temporary folders; the real weights and progress files are compared
before and after.
    <environment with torch> test_ckpt_guard.py -v
"""
import errno
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))
_TMP = tempfile.mkdtemp(prefix="t2t_ckpt_")
os.environ.setdefault("T2T_SCRATCH_DIR", os.path.join(_TMP, "scratch") + os.sep)
for k in ("T2T_CKPT_MAX_FAILS", "T2T_CKPT_PREFLIGHT_GB", "T2T_RUN_TAG", "T2T_STAGE1_TAG", "T2T_STAGE2_TAG"):
    os.environ.pop(k, None)

import text_to_text as t2t  # noqa: E402


def _real_state():
    real_w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(real_w)) if os.path.isdir(real_w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith("text_to_text_progress")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real progress files or weights"


class Part:
    """A model component whose store_weights writes a small file, or fails the way a full quota does."""

    def __init__(self, fail):
        self.fail = fail

    def store_weights(self, directory, filename, extra=None):
        if self.fail["on"]:
            raise RuntimeError("[enforce fail at inline_container.cc:337] . unexpected pos 100 vs 90")
        with open(os.path.join(directory, filename), "wb") as f:
            f.write(b"x" * 16)


class FakeModel:
    def __init__(self):
        self.fail = {"on": False}
        part = Part(self.fail)
        self.combine = self.router = part

        class Registry(Part):
            def get_expert(self_inner, name):
                return part

        self.expert_registry = Registry(self.fail)


class FakeOptimizer:
    def state_dict(self):
        return {}


class TestParse(unittest.TestCase):
    def test_off_by_default_and_numbers(self):
        self.assertEqual(t2t.parse_nonneg_number("X", None), 0)
        self.assertEqual(t2t.parse_nonneg_number("X", ""), 0)
        self.assertEqual(t2t.parse_nonneg_number("X", "3", integer=True), 3)
        self.assertEqual(t2t.parse_nonneg_number("X", "12"), 12.0)
        self.assertEqual(t2t.parse_nonneg_number("X", "0.5"), 0.5)

    def test_bad_values_raise(self):
        for raw, integer in (("-1", True), ("two", True), ("1.5", True), ("-0.1", False), ("x", False)):
            with self.assertRaises(ValueError, msg=raw):
                t2t.parse_nonneg_number("T2T_CKPT_MAX_FAILS", raw, integer=integer)

    def test_the_module_defaults_are_off(self):
        self.assertEqual(t2t.CKPT_MAX_FAILS, 0)
        self.assertEqual(t2t.CKPT_PREFLIGHT_GB, 0)


class TestPreflight(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="pre_", dir=_TMP)

    def test_zero_does_nothing(self):
        t2t.checkpoint_space_preflight(self.dir, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_good_disk_passes_and_leaves_nothing(self):
        t2t.checkpoint_space_preflight(self.dir, 0.03)                       # 30 MB, chunks of 256 MB are written once at least
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_failing_write_raises_with_the_cause_and_leaves_nothing(self):
        with mock.patch.object(t2t.os, "fsync", side_effect=OSError(errno.EDQUOT, "Disk quota exceeded")):
            with self.assertRaises(RuntimeError) as cm:
                t2t.checkpoint_space_preflight(self.dir, 0.03)
        self.assertIn("preflight: writing 0.03 GB", str(cm.exception))
        self.assertIn("Disk quota exceeded", str(cm.exception))
        self.assertEqual(os.listdir(self.dir), [])

    def test_the_folder_is_created_when_missing(self):
        sub = os.path.join(self.dir, "weights_new")
        t2t.checkpoint_space_preflight(sub, 0.01)
        self.assertEqual(os.listdir(sub), [])


class TestSaveCheckpoint(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="sv_", dir=_TMP)
        self.model, self.opt = FakeModel(), FakeOptimizer()
        patches = [mock.patch.object(t2t, "WEIGHTS_DIR", self.dir), mock.patch.dict(t2t.CKPT_STATE, {"consecutive": 0, "total": 0})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def save(self, batch, **kw):
        t2t.save_checkpoint(self.model, self.opt, 0, batch, batch // 32, 9.9, checkpoint_prefix="t2t_stage2_x", **kw)

    def test_a_good_save_writes_the_four_files_and_resets_the_count(self):
        t2t.CKPT_STATE["consecutive"] = 2
        self.save(3200)
        self.assertEqual(len(os.listdir(self.dir)), 4)
        self.assertEqual(t2t.CKPT_STATE["consecutive"], 0)

    def test_defaults_swallow_failures_as_before_but_count_them(self):
        self.save(3200)
        self.model.fail["on"] = True
        for batch in (6400, 9600, 12800, 16000):
            self.save(batch)                                                 # never raises with the option off
        self.assertEqual(t2t.CKPT_STATE["consecutive"], 4)
        self.assertEqual(t2t.CKPT_STATE["total"], 4)
        self.assertEqual(len(os.listdir(self.dir)), 4)                       # the first set is untouched

    def test_the_nth_consecutive_failure_raises_with_the_cause_when_enabled(self):
        self.save(3200)
        self.model.fail["on"] = True
        with mock.patch.object(t2t, "CKPT_MAX_FAILS", 3):
            self.save(6400)
            self.save(9600)
            with self.assertRaises(RuntimeError) as cm:
                self.save(12800)
        msg = str(cm.exception)
        self.assertIn("3 consecutive checkpoint saves failed", msg)
        self.assertIn("T2T_CKPT_MAX_FAILS=3", msg)
        self.assertIn("unexpected pos", msg)
        self.assertIn("resubmit the same command", msg)

    def test_a_success_in_between_resets_the_run_of_failures(self):
        with mock.patch.object(t2t, "CKPT_MAX_FAILS", 2):
            self.model.fail["on"] = True
            self.save(3200)
            self.model.fail["on"] = False
            self.save(6400)
            self.assertEqual(t2t.CKPT_STATE["consecutive"], 0)
            self.model.fail["on"] = True
            self.save(9600)                                                  # one in a row again: no error
            self.assertEqual(t2t.CKPT_STATE["consecutive"], 1)
            self.assertEqual(t2t.CKPT_STATE["total"], 2)

    def test_the_log_line_shows_the_count_only_when_the_option_is_on(self):
        import io
        from contextlib import redirect_stdout
        self.model.fail["on"] = True
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.save(3200)
        self.assertNotIn("in a row", buf.getvalue())
        buf = io.StringIO()
        with mock.patch.object(t2t, "CKPT_MAX_FAILS", 3), redirect_stdout(buf):
            self.save(6400)
        self.assertIn("(2 in a row; the job stops at 3)", buf.getvalue())


class TestStageEnd(unittest.TestCase):
    def test_the_guard_comes_before_the_strip_and_the_completion_message(self):
        src = open(os.path.join(ROOT, "training_scripts", "text_to_text.py"), encoding="utf-8").read()
        guard = src.index('if CKPT_STATE["consecutive"] > 0:')
        strip = src.index('_strip_training_state(f"{checkpoint_prefix}_expert_registry")')
        done = src.index('print(f"\\n[done] text_to_text {checkpoint_prefix} complete.")')
        self.assertLess(guard, strip)
        self.assertLess(strip, done)
        self.assertIn("NOT marked complete", src[guard:strip])

    def test_the_preflight_runs_on_rank_0_before_the_data_is_loaded(self):
        src = open(os.path.join(ROOT, "training_scripts", "text_to_text.py"), encoding="utf-8").read()
        start = src.index("def train_stage(")
        pre = src.index("checkpoint_space_preflight(WEIGHTS_DIR, CKPT_PREFLIGHT_GB)", start)
        load = src.index("all_train_rows = load_csv_rows(TRAIN_CSV)", start)
        self.assertLess(pre, load)
        self.assertIn("if main:", src[start:pre][-120:])


if __name__ == "__main__":
    unittest.main()
