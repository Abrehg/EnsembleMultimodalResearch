"""Tests of smoke_depth_arms.py (Logs/CHANGELOG_reasoning_to_text.md Round 16): it passes on a healthy arm and fails, loudly and before the long job, on the defect that killed job 4938228
(a parameter of the block on the wrong device). CPU, fabricated weights, nothing real is touched."""
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHILD = textwrap.dedent('''
    import os, sys
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import reasoning_to_text as rt
    import test_r2t_data as T
    import smoke_depth_arms as S
    TMP = {tmp!r}
    env, hub, pages, ocr = T.make_env(TMP, numinamath_base_cap=12, metamath_cap=10, openmath2_cap=10, ruletaker_cap=10, drop_cap=10)
    env.mix = rt.MIX
    rt._V2_ENV["env"] = env
    rt.HYPERPARAMS["global"].update({{"d_model": 64, "image_size": 32, "half_precision_encoder": False, "doc_image_size": 64}})
    rt.ensure_dataset_ready()
    import torch
    saved_prefix, rt.INIT_PREFIX = rt.INIT_PREFIX, None
    model = rt.build_model("cpu", 64, False)
    rt.INIT_PREFIX = saved_prefix
    W = rt.WEIGHTS_DIR
    os.makedirs(W, exist_ok=True)
    name = lambda comp: f"t2t_fake_cb_{{comp}}_best_epoch_0001_complete_valLoss3.0000.pt"
    model.expert_registry.store_weights(W, name("expert_registry"))
    model.combine.store_weights(W, name("combine"))
    model.router.store_weights(W, name("router"))
    model.expert_registry.get_expert("text_output").store_weights(W, name("text_output"))
    {patch}
    sys.exit(S.main(["--device", "cpu", "--d-model", "64", "--rows", "3"]))
''')


class TestSmoke(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="smoke_depth_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_child(self, phase, patch="pass"):
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "R2T_", "IMG2T_", "T2T_", "STAGE_GATE"))}
        env.update({"R2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(self.tmp, "state"), "R2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"),
                    "R2T_MIX": "v3", "R2T_PHASE": phase, "R2T_SELECTOR": "fixed", "R2T_INIT_PREFIX": "t2t_fake_cb", "R2T_ALLOW_RANDOM_ENCODER": "1", "STAGE_GATE_DIR": os.path.join(self.tmp, "gates"),
                    "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        code = CHILD.format(root=ROOT, tmp=self.tmp, patch=patch)
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1500)

    def test_the_context_arm_passes_and_reports_its_checks(self):
        r = self.run_child("trm3_text")
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        self.assertIn("ALL CHECKS OK", r.stdout)
        self.assertIn("[ok] every parameter is on the target device", r.stdout)
        self.assertIn("[ok] broadcast_parameters' precondition", r.stdout)
        self.assertIn("[ok] the block has its context parameters exactly when the phase gives it context", r.stdout)
        self.assertIn("[ok] gradients reach the context", r.stdout)
        self.assertIn("[ok] the state handed to the decoder carries neither the context nor a token memory", r.stdout)
        self.assertIn("context on 3 of 3 rows", r.stdout)
        self.assertIn("seconds per row", r.stdout)
        self.assertFalse(any(f.startswith("reasoning_trm3") for f in os.listdir(os.path.join(self.tmp, "weights"))), "the smoke writes nothing")

    def test_the_other_arms_pass_too(self):
        for phase, depth_note in (("trm2_text", "[ok] gradients reach the block"), ("trm3p_text", "[ok] gradients reach the context")):
            r = self.run_child(phase)
            self.assertEqual(r.returncode, 0, phase + (r.stdout + r.stderr)[-3000:])
            self.assertIn("ALL CHECKS OK", r.stdout, phase)
            self.assertIn(depth_note, r.stdout, phase)
        self.assertNotIn("gradients reach the context", self.run_child("trm2_text").stdout)       # no context in trm2: that check is not made

    def test_a_parameter_on_the_wrong_device_is_the_failure_it_reports_first(self):
        # the defect of job 4938228, reproduced: a context parameter that is not where the rest of the model is (the meta device stands in for the CPU/GPU split)
        r = self.run_child("trm3_text", patch=(
            "_orig = rt.build_model\n"
            "def _broken(*a, **k):\n"
            "    m = _orig(*a, **k)\n"
            "    m.expert_registry.get_expert('reasoning').ctx_proj.to('meta')\n"
            "    return m\n"
            "rt.build_model = _broken"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("[FAIL] every parameter is on the target device", r.stdout + r.stderr)
        self.assertIn("[FAIL] broadcast_parameters' precondition", r.stdout + r.stderr)

    def test_a_phase_that_is_not_a_depth_trained_arm_is_refused(self):
        r = self.run_child("trm_text")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is not one of the depth-trained arms", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
