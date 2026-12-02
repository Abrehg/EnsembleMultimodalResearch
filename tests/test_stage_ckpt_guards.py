"""
Tests for the checkpoint guards ported to ocr_to_text.py, reasoning_to_text.py and image_to_text.py (CHANGELOG_text_to_text.md, Round 36): the n-th
consecutive failed save raises ({OCR2T,R2T,IMG2T}_CKPT_MAX_FAILS), a write test of the weights folder before training ({..}_CKPT_PREFLIGHT_GB), and a stage
whose last save failed is not completed. The stage entry points themselves are covered by `tools/mock_runs.py ckpt-guard-stages`. Everything runs in temporary
folders; the real weights and progress files are compared before and after.
    <environment with torch> test_stage_ckpt_guards.py -v
"""
import errno
import importlib
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))
_TMP = tempfile.mkdtemp(prefix="stage_guard_")
for prefix in ("OCR2T_", "R2T_"):
    os.environ[prefix + "SCRATCH_DIR"] = os.path.join(_TMP, "scratch") + os.sep
    os.environ[prefix + "STATE_DIR"] = os.path.join(_TMP, "state")
    os.environ[prefix + "WEIGHTS_DIR"] = os.path.join(_TMP, "weights")
for k in ("OCR2T_CKPT_MAX_FAILS", "OCR2T_CKPT_PREFLIGHT_GB", "R2T_CKPT_MAX_FAILS", "R2T_CKPT_PREFLIGHT_GB", "IMG2T_CKPT_MAX_FAILS", "IMG2T_CKPT_PREFLIGHT_GB",
          "R2T_PHASE", "R2T_OVERRIDES", "OCR2T_OVERRIDES", "OCR2T_INIT_PREFIX", "R2T_INIT_PREFIX"):
    os.environ.pop(k, None)

import ocr_to_text  # noqa: E402
import reasoning_to_text  # noqa: E402
import image_to_text  # noqa: E402

MODULES = {"ocr_to_text": (ocr_to_text, "OCR2T_", "ocr2t"), "reasoning_to_text": (reasoning_to_text, "R2T_", "reasoning_trm_text"),
           "image_to_text": (image_to_text, "IMG2T_", "img2t")}


def _real_state():
    real_w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(real_w)) if os.path.isdir(real_w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.endswith("_progress.json") or "_progress_" in n}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real progress files or weights"


class Part:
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


def save(mod, prefix, model, batch):
    if mod is reasoning_to_text:
        mod.save_checkpoint(prefix, model, FakeOptimizer(), 0, batch, batch // 32, 9.9)
    else:
        mod.save_checkpoint(model, FakeOptimizer(), 0, batch, batch // 32, 9.9)


class PerModule(unittest.TestCase):
    def each(self):
        for name, (mod, env, prefix) in MODULES.items():
            wdir = tempfile.mkdtemp(prefix=name + "_", dir=_TMP)
            with mock.patch.object(mod, "WEIGHTS_DIR", wdir), mock.patch.dict(mod.CKPT_STATE, {"consecutive": 0, "total": 0}):
                yield name, mod, env, prefix, wdir


class TestParseAndDefaults(PerModule):
    def test_off_by_default(self):
        for name, (mod, env, _) in MODULES.items():
            self.assertEqual((mod.CKPT_MAX_FAILS, mod.CKPT_PREFLIGHT_GB), (0, 0), name)

    def test_parse(self):
        for name, (mod, env, _) in MODULES.items():
            self.assertEqual(mod._parse_nonneg_number("X", None), 0, name)
            self.assertEqual(mod._parse_nonneg_number("X", "3", integer=True), 3, name)
            self.assertEqual(mod._parse_nonneg_number("X", "0.5"), 0.5, name)
            for raw, integer in (("-1", True), ("two", True), ("1.5", True), ("-0.1", False)):
                with self.assertRaises(ValueError, msg=f"{name} {raw}"):
                    mod._parse_nonneg_number(env + "CKPT_MAX_FAILS", raw, integer=integer)

    def test_the_variable_names_are_the_scripts_own(self):
        for name, (mod, env, _) in MODULES.items():
            src = open(os.path.join(ROOT, name + ".py"), encoding="utf-8").read()
            self.assertIn(f'os.environ.get("{env}CKPT_MAX_FAILS")', src, name)
            self.assertIn(f'os.environ.get("{env}CKPT_PREFLIGHT_GB")', src, name)


class TestPreflight(PerModule):
    def test_zero_does_nothing_and_a_good_disk_passes_and_leaves_nothing(self):
        for name, mod, env, prefix, wdir in self.each():
            mod.checkpoint_space_preflight(wdir, 0)
            self.assertEqual(os.listdir(wdir), [], name)
            buf = StringIO()
            with redirect_stdout(buf):
                mod.checkpoint_space_preflight(wdir, 0.03)
            self.assertEqual(os.listdir(wdir), [], name)
            self.assertIn("preflight: 0.03 GB written", buf.getvalue(), name)

    def test_a_failing_write_raises_with_the_cause_and_leaves_nothing(self):
        for name, mod, env, prefix, wdir in self.each():
            with mock.patch.object(mod.os, "fsync", side_effect=OSError(errno.EDQUOT, "Disk quota exceeded")):
                with self.assertRaises(RuntimeError, msg=name) as cm:
                    mod.checkpoint_space_preflight(wdir, 0.03)
            self.assertIn("Disk quota exceeded", str(cm.exception), name)
            self.assertEqual(os.listdir(wdir), [], name)


class TestSave(PerModule):
    def test_a_good_save_writes_files_and_resets_the_count(self):
        for name, mod, env, prefix, wdir in self.each():
            mod.CKPT_STATE["consecutive"] = 2
            save(mod, prefix, FakeModel(), 3200)
            self.assertGreaterEqual(len(os.listdir(wdir)), 4, name)
            self.assertEqual(mod.CKPT_STATE["consecutive"], 0, name)

    def test_defaults_swallow_failures_as_before_but_count_them(self):
        for name, mod, env, prefix, wdir in self.each():
            model = FakeModel()
            save(mod, prefix, model, 3200)
            before = sorted(os.listdir(wdir))
            model.fail["on"] = True
            for batch in (6400, 9600, 12800):
                save(mod, prefix, model, batch)
            self.assertEqual((mod.CKPT_STATE["consecutive"], mod.CKPT_STATE["total"]), (3, 3), name)
            self.assertEqual(sorted(os.listdir(wdir)), before, name)                       # the good set is untouched

    def test_the_nth_consecutive_failure_raises_when_enabled_and_a_success_resets_the_run(self):
        for name, mod, env, prefix, wdir in self.each():
            model = FakeModel()
            save(mod, prefix, model, 3200)
            model.fail["on"] = True
            with mock.patch.object(mod, "CKPT_MAX_FAILS", 3):
                save(mod, prefix, model, 6400)
                save(mod, prefix, model, 9600)
                with self.assertRaises(RuntimeError, msg=name) as cm:
                    save(mod, prefix, model, 12800)
                msg = str(cm.exception)
                self.assertIn("3 consecutive checkpoint saves failed", msg, name)
                self.assertIn(f"{env}CKPT_MAX_FAILS=3", msg, name)
                self.assertIn("resubmit the same command", msg, name)
                mod.CKPT_STATE["consecutive"] = 0
                model.fail["on"] = False
                save(mod, prefix, model, 16000)
                model.fail["on"] = True
                save(mod, prefix, model, 19200)                                              # one in a row again: no error
                self.assertEqual(mod.CKPT_STATE["consecutive"], 1, name)

    def test_the_log_line_shows_the_count_only_when_the_option_is_on(self):
        for name, mod, env, prefix, wdir in self.each():
            model = FakeModel()
            model.fail["on"] = True
            buf = StringIO()
            with redirect_stdout(buf):
                save(mod, prefix, model, 3200)
            self.assertNotIn("in a row", buf.getvalue(), name)
            buf = StringIO()
            with mock.patch.object(mod, "CKPT_MAX_FAILS", 3), redirect_stdout(buf):
                save(mod, prefix, model, 6400)
            self.assertIn("(2 in a row; the job stops at 3)", buf.getvalue(), name)


class TestStageEnd(PerModule):
    def test_a_stage_whose_last_save_failed_is_not_completed(self):
        for name, mod, env, prefix, wdir in self.each():
            mod._require_last_checkpoint_saved()                                             # nothing failed: passes
            mod.CKPT_STATE.update({"consecutive": 2, "total": 5})
            with self.assertRaises(RuntimeError, msg=name) as cm:
                mod._require_last_checkpoint_saved()
            self.assertIn("NOT marked complete", str(cm.exception), name)
            self.assertIn("5 in all", str(cm.exception), name)

    def test_the_guard_comes_before_every_strip_and_the_preflight_before_the_data_is_loaded(self):
        for name, (mod, env, prefix) in MODULES.items():
            src = open(os.path.join(ROOT, name + ".py"), encoding="utf-8").read()
            strips = [i for i in range(len(src)) if src.startswith("    _strip_training_state(", i)]
            self.assertTrue(strips, name)
            for i in strips:
                self.assertTrue(src[:i].rstrip().endswith("_require_last_checkpoint_saved()"), f"{name}: a strip call without the guard before it")
            for entry in ("def train(", "def reasoning_rl(") if name == "reasoning_to_text" else ("def train(",):
                start = src.index("\n" + entry) + 1
                pre = src.index("checkpoint_space_preflight(WEIGHTS_DIR, CKPT_PREFLIGHT_GB)", start)
                line_start = src.rindex("\n", 0, pre) + 1                    # the pre-flight must sit inside the nearest preceding `if main:` block, however long the banner above it is
                call_line = src[line_start:src.index("\n", pre)]
                block = src[start:line_start]
                at = block.rindex("\n    if main:")
                lines = block[at + 1:].splitlines()[1:] + [call_line]
                self.assertTrue(all(l.startswith("        ") or not l.strip() for l in lines), f"{name}: the pre-flight is not inside an if main: block")
                self.assertLess(pre, src.index("rank0_first(rank, world_size, ensure_dataset_ready)", start) if entry == "def train(" else pre + 1, name)

    def test_the_reasoning_rl_save_is_counted_too(self):
        src = open(os.path.join(ROOT, "reasoning_to_text.py"), encoding="utf-8").read()
        i = src.index("RL checkpoint save failed")
        self.assertIn("_checkpoint_failed(e,", src[i - 400:i])
        self.assertIn("_checkpoint_ok()", src[i:i + 700])


if __name__ == "__main__":
    unittest.main()
