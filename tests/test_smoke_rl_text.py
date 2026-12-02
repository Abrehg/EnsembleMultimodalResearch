"""Tests of smoke_rl_text.py (Logs/CHANGELOG_reasoning_to_text.md Round 17): it passes on a healthy text-only RL setup (CPU, fabricated data, no OCR data built at all) and says so loudly when
the setup is wrong: the RL sets not built, the phase not continuing from the text arm. Nothing real is touched."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from test_reasoning_v2 import Child, tearDownModule  # noqa: E402,F401

V3 = {"R2T_MIX": "v3", "R2T_PHASE": "rl_text", "R2T_ARCH": "trm", "R2T_SELECTOR": "fixed", "R2T_COLD_START": "1"}


class TestSmokeRl(Child):
    def smoke(self, build="rt.ensure_v2_ready('rl_text')", **env):
        e = dict(V3)
        e.update({"R2T_RL_TEXT_FROM": "arm"})
        e.update(env)
        return self.run_child(f'''
            import smoke_rl_text as S
            env = fake_env()
            {build}
            small_model()
            code = S.main(["--device", "cpu", "--d-model", "64", "--iters", "2", "--batch", "3"])
            print("EXIT:" + str(code))
        ''', **e)

    def test_a_healthy_text_only_setup_passes_with_no_ocr_data_built(self):
        r = self.smoke()
        self.assertIn("ALL CHECKS OK", r.stdout, (r.stdout + r.stderr)[-3000:])
        self.assertIn("EXIT:0", r.stdout)
        for line in ("[ok] the phase continues from the text arm, not from the OCR phase", "[ok] no OCR or vision encoder is needed",
                     "[ok] the block has a VAE exactly when the chosen architecture has one", "[ok] the block runs the form of the arm",
                     "[ok] every parameter is on the device and dense", "[ok] no row has an image", "[ok] every reward is in [0, 1]", "[ok] gradients reach the decoder",
                     "[ok] gradients reach the block", "[ok] no frozen encoder received a gradient", "[ok] the optimizer steps changed the decoder's weights"):
            self.assertIn(line, r.stdout, line)
        self.assertIn("seconds per iteration", r.stdout)
        self.assertFalse(any(f.startswith("reasoning_rl") for f in os.listdir(os.path.join(self.tmp, "weights"))), "the smoke writes nothing")

    def test_the_default_chain_through_the_ocr_phase_is_reported_as_the_failure_it_is_for_this_smoke(self):
        r = self.smoke(R2T_RL_TEXT_FROM="ocr_reason", build="rt.ensure_v2_ready('rl_text'); rt.ensure_v2_ready('trm_text'); rt.ensure_v2_ready('ocr_reason')")
        self.assertIn("EXIT:1", r.stdout, (r.stdout + r.stderr)[-2000:])
        self.assertIn("[FAIL] the phase continues from the text arm, not from the OCR phase", r.stdout)
        self.assertIn("[FAIL] no OCR or vision encoder is needed", r.stdout)

    def test_unbuilt_rl_sets_are_a_clear_failure_not_a_download_on_the_node(self):
        r = self.smoke(build="pass")
        self.assertIn("EXIT:1", r.stdout, (r.stdout + r.stderr)[-2000:])
        self.assertIn("[FAIL] the RL rows exist", r.stdout)
        self.assertIn("reasoning_prepare_data.sh", r.stdout)                                          # it says how to build them
        self.assertNotIn("ALL CHECKS OK", r.stdout)

    def test_another_phase_is_refused(self):
        r = self.run_child('''
            import smoke_rl_text as S
            S.main(["--device", "cpu"])
        ''', **{**V3, "R2T_PHASE": "trm_text"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("this smoke is for the phase rl_text", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
