"""Tests of analyze_reasoning_module.py (Logs/CHANGELOG_analyze_reasoning_module.md Round 1). The replay of the module's forward is checked against the module's own forward on random weights
(under the halting cases that matter), the readings on constructed numbers, and a full CPU run with fabricated weights, including the guard that stops the run when the replay is wrong.
Nothing here touches the real weights, scratch or gate folders."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import analyze_reasoning_module as A  # noqa: E402
from models.Experts.Reasoning import ReasoningExpert, ReasoningVAE  # noqa: E402


def make_expert(bias=None, seed=0, d=32, steps=4):
    torch.manual_seed(seed)
    e = ReasoningExpert(d_model=d, nhead=4, dim_feedforward=64, dropout=0.1, max_steps=steps).eval()
    if bias is not None:
        e.act.halt_proj.weight.data.zero_()
        e.act.halt_proj.bias.data.fill_(bias)
    return e


class TestUnroll(unittest.TestCase):
    def check(self, expert, state, steps=None):
        with torch.no_grad():
            real = expert(state)[1]
            tr = A.unroll(expert, state, steps=steps)
        if steps is None:
            self.assertTrue(torch.allclose(tr["out"], real, atol=1e-5, rtol=1e-5), float((tr["out"] - real).abs().max()))
            self.assertTrue(torch.allclose(tr["used"], expert.last_ponder_cost))
        w = torch.stack(tr["weights"]).sum(0)
        self.assertTrue(torch.allclose(w, torch.ones_like(w), atol=1e-5), w)             # the Graves weights always sum to 1
        return tr

    def test_replay_equals_forward_at_every_halting_behaviour(self):
        state = torch.randn(1, 6, 32)
        for bias, expected_steps in ((6.0, 1), (0.0, 2), (-6.0, 4)):
            tr = self.check(make_expert(bias), state)
            self.assertEqual(int(tr["used"]), expected_steps, f"bias {bias}")

    def test_halting_head_at_initialisation_stops_after_two_steps(self):
        # the hypothesis behind reading 1: a halting probability of 0.5 per step sums to 1 after two steps whatever the budget
        tr = self.check(make_expert(0.0, steps=8), torch.randn(1, 6, 32))
        self.assertEqual(int(tr["used"]), 2)
        self.assertEqual([round(float(w), 3) for w in tr["weights"]], [0.5, 0.5])

    def test_replay_equals_forward_on_random_halting_heads_and_batches(self):
        for seed in range(6):
            e = make_expert(None, seed=seed)
            self.check(e, torch.randn(3, 7, 32))
            self.check(e, torch.randn(1, 5, 32))

    def test_a_smaller_budget_puts_the_remainder_on_its_last_step(self):
        e = make_expert(-6.0)
        tr = self.check(e, torch.randn(2, 4, 32), steps=2)
        self.assertEqual(len(tr["hs"]), 2)
        self.assertTrue(bool((tr["used"] <= 2).all()))

    def test_fixed_mode_returns_the_state_after_the_last_step_and_can_exceed_the_budget(self):
        e = make_expert(0.0, steps=4)
        state = torch.randn(1, 6, 32)
        with torch.no_grad():
            fx = A.unroll(e, state, steps=7, act="fixed")
            tr = A.unroll(e, state)
        self.assertEqual(len(fx["hs"]), 7)
        self.assertTrue(torch.equal(fx["out"], fx["hs"][-1]))
        self.assertTrue(torch.allclose(fx["hs"][0], tr["hs"][0]))                       # the steps themselves do not depend on the halting
        self.assertTrue(torch.allclose(fx["hs"][1], tr["hs"][1]))
        self.assertEqual(fx["weights"], [])

    def test_the_vae_variants_are_refused(self):
        e = make_expert(0.0)
        e.set_vae(ReasoningVAE(32))
        with self.assertRaises(ValueError):
            A.unroll(e, torch.randn(1, 4, 32))

    def test_carry_keeps_the_token_memory_of_the_routed_state(self):
        s = torch.randn(1, 3, 4)
        s.token_memory = "memory"
        out = A.carry(torch.randn(1, 3, 4), s)
        self.assertEqual(out.token_memory, "memory")
        plain = A.carry(torch.randn(1, 3, 4), torch.randn(1, 3, 4))
        self.assertFalse(hasattr(plain, "token_memory"))


class TestHelpers(unittest.TestCase):
    def test_relative_change(self):
        a = torch.ones(1, 2, 3)
        self.assertAlmostEqual(A.rel_change(a, a), 0.0, places=7)
        self.assertAlmostEqual(A.rel_change(a, a * 2), 1.0, places=6)
        self.assertAlmostEqual(A.rel_change(a, torch.zeros_like(a)), 1.0, places=6)

    def test_macro_weighs_sources_equally_and_skips_missing_values(self):
        rows = [{"source": "a", "x": 1.0}, {"source": "a", "x": 3.0}, {"source": "b", "x": 10.0}, {"source": "b", "x": None}]
        self.assertAlmostEqual(A.macro_of(rows, "x"), (2.0 + 10.0) / 2)

    def test_paired_difference_of_a_constant_shift_has_a_degenerate_interval(self):
        rows = [{"source": "a", "p": float(i) + 0.5, "q": float(i)} for i in range(30)]
        m, lo, hi = A.paired(rows, "p", "q")
        self.assertAlmostEqual(m, 0.5)
        self.assertAlmostEqual(lo, 0.5)
        self.assertAlmostEqual(hi, 0.5)


class TestVerdicts(unittest.TestCase):
    def test_halting_readings(self):
        self.assertEqual(A.verdicts({"steps_mean": 2.0})["halting"]["reading"], "shallow")
        self.assertEqual(A.verdicts({"steps_mean": 2.7})["halting"]["reading"], "partial")
        self.assertEqual(A.verdicts({"steps_mean": 3.6})["halting"]["reading"], "uses_depth")

    def test_contribution_readings(self):
        self.assertEqual(A.verdicts({"rel_change_mean": 0.02})["contribution"]["reading"], "near_identity")
        self.assertEqual(A.verdicts({"rel_change_mean": 0.1})["contribution"]["reading"], "moderate")
        self.assertEqual(A.verdicts({"rel_change_mean": 0.9})["contribution"]["reading"], "substantial")

    def test_depth_readings(self):
        v = A.verdicts({"ce_by_depth": {1: 2.30, 2: 2.25, 3: 2.22, 4: 2.20, 6: 2.20, 8: 2.195}})["depth"]      # 0.005 below the CE after 4 steps: under the 0.01 margin
        self.assertTrue(v["contributes_within_trained_depth"])
        self.assertFalse(v["improves_beyond_trained_depth"])
        self.assertFalse(v["degrades_beyond_trained_depth"])
        v = A.verdicts({"ce_by_depth": {1: 2.30, 4: 2.20, 6: 2.18, 8: 2.17}})["depth"]
        self.assertTrue(v["improves_beyond_trained_depth"])
        v = A.verdicts({"ce_by_depth": {1: 2.21, 4: 2.20, 8: 2.40}})["depth"]
        self.assertFalse(v["contributes_within_trained_depth"])
        self.assertTrue(v["degrades_beyond_trained_depth"])

    def test_read_reading_compares_the_two_gaps(self):
        self.assertTrue(A.verdicts({"gap_dec": 1.0, "gap_trm": 0.6})["read"]["module_output_is_read"])
        self.assertFalse(A.verdicts({"gap_dec": 1.0, "gap_trm": 0.3})["read"]["module_output_is_read"])

    def test_free_gain_needs_the_margin_and_an_interval_above_zero(self):
        v = A.verdicts({"reward_vs_trained": {8: (0.02, 0.005, 0.03), 4: (0.02, -0.01, 0.05), 2: (0.004, 0.001, 0.007)}})["free_gain"]
        self.assertTrue(v["8"]["gain"])
        self.assertFalse(v["4"]["gain"])
        self.assertFalse(v["2"]["gain"])

    def test_missing_pieces_give_no_reading_instead_of_an_error(self):
        self.assertEqual(A.verdicts({}), {})


CHILD = textwrap.dedent('''
    import json, os, sys
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import reasoning_to_text as rt
    import test_r2t_data as T
    import analyze_reasoning_module as A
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
    def store(prefix, val):
        torch.manual_seed(hash(prefix) % 1000)
        for p in model.parameters():
            if p.requires_grad:
                p.data.add_(torch.randn_like(p) * 0.01)
        name = lambda comp: f"{{prefix}}_{{comp}}_best_epoch_0001_complete_valLoss{{val:.4f}}.pt"
        model.expert_registry.store_weights(W, name("expert_registry"))
        model.combine.store_weights(W, name("combine"))
        model.router.store_weights(W, name("router"))
        model.expert_registry.get_expert("text_output").store_weights(W, name("text_output"))
    store("t2t_fake_cb", 3.0)
    store("reasoning_trm_text", 2.0)
    store("reasoning_dec_text", 2.2)
    store("reasoning_trm2_text", 2.05)
    rt.apply_arm(model.expert_registry.get_expert("reasoning"), "trm3")
    store("reasoning_trm3_text", 2.04)                                   # a checkpoint of the context arm carries the block's context parameters
    rt.apply_arm(model.expert_registry.get_expert("reasoning"), "cb")
    {patch}
    out = os.path.join(TMP, "out.json")
    A.main(["--d-model", "64", "--n-per-source", "3", "--n-reward-per-source", "2", "--depths", "1,2,4", "--reward-depths", "1,2", "--arms", {arms!r}, "--out", out])
    print("OUT:" + out)
''')


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="analyze_reasoning_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_child(self, patch="pass", arms="dec,trm"):
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "R2T_", "IMG2T_", "T2T_", "STAGE_GATE"))}
        env.update({"R2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(self.tmp, "state"), "R2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"),
                    "R2T_MIX": "v3", "R2T_PHASE": "trm_text", "R2T_SELECTOR": "fixed", "R2T_INIT_PREFIX": "t2t_fake_cb", "R2T_ALLOW_RANDOM_ENCODER": "1", "STAGE_GATE_DIR": os.path.join(self.tmp, "gates"),
                    "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        code = CHILD.format(root=ROOT, tmp=self.tmp, patch=patch, arms=arms)
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1500)

    def test_a_full_run_on_the_cpu_reports_every_measurement_and_leaves_the_gates_alone(self):
        r = self.run_child()
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        out = json.load(open(os.path.join(self.tmp, "out.json")))
        self.assertEqual(set(out["arms"]), {"dec", "trm"})
        trm, dec = out["arms"]["trm"], out["arms"]["dec"]
        self.assertGreaterEqual(trm["steps_mean"], 1.0)
        self.assertLessEqual(trm["steps_mean"], 4.0)
        self.assertAlmostEqual(sum(trm["steps_hist"].values()), 1.0, places=6)
        self.assertEqual(set(trm["ce_by_depth"]), {"1", "2", "4"})
        for key in ("ce", "ce_skip", "ce_other", "gap", "rel_change_mean", "cos_pooled_mean", "norm_in", "norm_out", "weights_mean", "halt_mean", "step_change_mean", "ponder_term_has_gradient"):
            self.assertIn(key, trm, key)
        self.assertIsInstance(trm["ponder_term_has_gradient"], bool)
        self.assertEqual(set(trm["reward_macro"]), {"trained", "1", "2"})
        self.assertIn("gap", dec)
        self.assertNotIn("steps_mean", dec)                                              # the control has no module to measure
        for k in ("halting", "contribution", "depth", "read", "free_gain"):
            self.assertIn(k, out["verdicts"], k)
        self.assertIn("=== readings", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "gates", "reasoning_text.json")))   # read-only: no gate record

    def test_the_depth_trained_arm_is_measured_at_its_fixed_depth_without_halting_statistics(self):
        r = self.run_child(arms="dec,trm2")
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        out = json.load(open(os.path.join(self.tmp, "out.json")))
        self.assertEqual(out["module_arm"], "trm2")
        a = out["arms"]["trm2"]
        self.assertEqual(a["steps_mean"], 4.0)                                           # the evaluation depth (R2T_TRM_EVAL_DEPTH default)
        self.assertEqual((a["weights_mean"], a["halt_mean"]), ([], []))                  # no ACT in the path: nothing to report
        self.assertEqual(set(a["ce_by_depth"]), {"1", "2", "4"})
        self.assertEqual(set(a["reward_macro"]), {"trained", "1", "2"})
        self.assertNotIn("halting", out["verdicts"])
        for k in ("contribution", "depth", "read", "free_gain"):
            self.assertIn(k, out["verdicts"], k)
        self.assertIn("A. depth: fixed at 4 steps", r.stdout)

    def test_the_context_arm_is_replayed_with_its_tokens_and_every_module_arm_gets_its_reward_table(self):
        r = self.run_child(arms="dec,trm2,trm3")
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])            # the guard compares the replay with the real forward on real rows: without the context in the replay it would stop
        out = json.load(open(os.path.join(self.tmp, "out.json")))
        self.assertEqual((out["module_arm"], out["module_arms"]), ("trm3", ["trm2", "trm3"]))
        for arm in ("trm2", "trm3"):
            a = out["arms"][arm]
            self.assertEqual(a["steps_mean"], 4.0)
            self.assertEqual(set(a["reward_macro"]), {"trained", "1", "2"})
            self.assertEqual(set(a["ce_by_depth"]), {"1", "2", "4"})
        self.assertIn("module arm trm2", r.stdout)
        self.assertIn("module arm trm3", r.stdout)
        self.assertIn("readings of the arm trm3", r.stdout)

    def test_a_replay_that_differs_from_the_modules_forward_stops_the_run(self):
        r = self.run_child("orig = A.unroll\nA.unroll = lambda *a, **k: dict(orig(*a, **k), out=orig(*a, **k)['out'] + (0.5 if k.get('act', 'trained') == 'trained' else 0.0))")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("replay of the module's forward differs", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
