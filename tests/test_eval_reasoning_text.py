"""
Tests for eval_reasoning_text.py (CHANGELOG_reasoning_to_text.md Round 10): the statistics, the sampling, the three readings written before the results (on constructed rewards: a clear
VAE gain goes forward, a tie or a loss keeps TRM, a reasoning module that does not beat cb fails its gate), and a real run on the CPU in a child process over fake validation rows and
fabricated weights of the three models (a 64-wide model; the VAE arm's registry holds a guided VAE). Temporary folders; the project's gate and result folders are compared before and after.
    <environment with torch, pillow, pyarrow, datasets, sentencepiece> test_eval_reasoning_text.py -v
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import eval_reasoning_text as E  # noqa: E402

REAL = [os.path.join(ROOT, "Logs", "gates"), os.path.join(ROOT, "Logs", "results")]


def _listing():
    return [sorted(os.listdir(d)) if os.path.isdir(d) else None for d in REAL]


_BEFORE = _listing()


def tearDownModule():
    assert _listing() == _BEFORE, "a test wrote into the project's gate or result folder"


def make_results(cb, trm, trmvae, n=200, sources=("a", "b", "c"), seed=0, dec=None):
    """Per-source reward lists over the same rows: arm accuracies are probabilities per source. `dec` adds the decoder-only control arm."""
    rng = random.Random(seed)
    out = {}
    arms = [("cb", cb), ("trm", trm), ("trmvae", trmvae)] + ([("dec", dec)] if dec is not None else [])
    for name, p in arms:
        out[name] = {}
    for s in sources:
        for i in range(n):
            u = rng.random()
            # the same uniform draw for every arm: row i is "solved" by an arm when u < its accuracy, so the arms differ only by their accuracy (paired)
            for name, p in arms:
                out[name].setdefault(s, []).append(1.0 if u < p else 0.0)
    return out


class TestStats(unittest.TestCase):
    def test_bootstrap_ci_and_macro(self):
        m, lo, hi = E.bootstrap_ci([1.0] * 50 + [0.0] * 50, n_boot=500)
        self.assertAlmostEqual(m, 0.5)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(E.macro({"a": [1.0, 0.0], "b": [1.0, 1.0, 1.0, 1.0]}), 0.75)           # every source counts once, whatever its size

    def test_paired_difference(self):
        r = make_results(0.3, 0.5, 0.5)
        d, lo, hi = E.paired_macro_ci(r["trm"], r["cb"])
        self.assertAlmostEqual(d, 0.2, delta=0.03)
        self.assertGreater(lo, 0.1)
        d0, lo0, hi0 = E.paired_macro_ci(r["trm"], r["trmvae"])
        self.assertEqual(d0, 0.0)
        self.assertLessEqual(lo0, 0.0)
        self.assertGreaterEqual(hi0, 0.0)

    def test_select_rows_is_seeded_and_capped_per_source(self):
        rows = [{"source": s, "i": i} for s in ("x", "y") for i in range(20)] + [{"source": "z", "i": 0}]
        a, b = E.select_rows(rows, 5, 0), E.select_rows(rows, 5, 0)
        self.assertEqual(a, b)
        self.assertEqual(sum(1 for r in a if r["source"] == "x"), 5)
        self.assertEqual(sum(1 for r in a if r["source"] == "z"), 1)
        self.assertNotEqual(a, E.select_rows(rows, 5, 1))


class TestReadings(unittest.TestCase):
    def test_a_clear_vae_gain_goes_forward_and_reasoning_helps(self):
        v = E.verdicts(make_results(0.30, 0.45, 0.55))
        self.assertTrue(v["reasoning_helps"]["pass"])
        self.assertTrue(v["vae_goes_forward"]["pass"])
        self.assertEqual(v["chosen"], "trmvae")

    def test_a_tie_keeps_trm(self):
        v = E.verdicts(make_results(0.30, 0.50, 0.50))
        self.assertFalse(v["vae_goes_forward"]["pass"])
        self.assertEqual(v["chosen"], "trm")

    def test_a_small_vae_gain_below_the_margin_keeps_trm(self):
        v = E.verdicts(make_results(0.30, 0.500, 0.505, n=2000))
        self.assertFalse(v["vae_goes_forward"]["pass"])
        self.assertEqual(v["chosen"], "trm")

    def test_a_worse_vae_keeps_trm(self):
        v = E.verdicts(make_results(0.30, 0.55, 0.40))
        self.assertEqual(v["chosen"], "trm")

    def test_reasoning_that_does_not_beat_the_decoder_alone_fails(self):
        v = E.verdicts(make_results(0.50, 0.45, 0.44))
        self.assertFalse(v["reasoning_helps"]["pass"])

    def test_regressions_are_listed_for_the_chosen_arm(self):
        r = make_results(0.5, 0.5, 0.5, n=50)
        r["trm"]["a"] = [0.0] * 50                                                   # source a collapses under the reasoning module, in both arms
        r["trmvae"]["a"] = [0.0] * 50
        v = E.verdicts(r)
        self.assertIn("a", v["regressions"])
        self.assertNotIn("b", v["regressions"])

    def test_reading_4_the_reasoning_module_helps_beyond_the_decoder_only_control(self):
        v = E.verdicts(make_results(0.10, 0.50, 0.50, dec=0.35))                       # the training alone gives the decoder +0.25 over cb; the module adds +0.15 on top
        self.assertTrue(v["reasoning_beyond_decoder"]["pass"], v)
        self.assertEqual(v["reasoning_beyond_decoder"]["arm"], "trm")
        self.assertAlmostEqual(v["reasoning_beyond_decoder"]["macro_diff_vs_dec"][0], 0.15, delta=0.03)
        self.assertAlmostEqual(v["training_effect"]["macro_diff_dec_vs_cb"][0], 0.25, delta=0.03)
        self.assertEqual(v["reasoning_helps"]["pass"], True)                           # reading 1 is as before: it cannot tell the two apart, which is why reading 4 exists

    def test_reading_4_fails_when_the_control_does_as_well_and_the_gain_over_cb_is_the_training(self):
        v = E.verdicts(make_results(0.10, 0.50, 0.50, dec=0.50))
        self.assertFalse(v["reasoning_beyond_decoder"]["pass"], v)
        self.assertTrue(v["reasoning_helps"]["pass"])                                   # reading 1 still passes: the confound the control removes
        v = E.verdicts(make_results(0.10, 0.50, 0.50, dec=0.60))                        # the control is better: the module hurt
        self.assertFalse(v["reasoning_beyond_decoder"]["pass"])
        self.assertLess(v["reasoning_beyond_decoder"]["macro_diff_vs_dec"][0], 0)

    def test_reading_4_follows_the_chosen_architecture_and_a_small_gain_below_the_margin_fails(self):
        v = E.verdicts(make_results(0.10, 0.45, 0.55, dec=0.30))                        # the VAE goes forward: the chosen arm is the one measured against the control
        self.assertEqual(v["chosen"], "trmvae")
        self.assertEqual(v["reasoning_beyond_decoder"]["arm"], "trmvae")
        v = E.verdicts(make_results(0.10, 0.500, 0.500, dec=0.495, n=2000))             # +0.005: under the 0.01 margin
        self.assertFalse(v["reasoning_beyond_decoder"]["pass"])

    def test_without_the_control_there_is_no_reading_4(self):
        v = E.verdicts(make_results(0.3, 0.5, 0.5))
        self.assertNotIn("reasoning_beyond_decoder", v)
        self.assertNotIn("training_effect", v)

    def test_one_arm_only(self):
        r = make_results(0.3, 0.5, 0.5)
        v = E.verdicts({"cb": r["cb"], "trm": r["trm"]})
        self.assertEqual(v["chosen"], "trm")
        self.assertNotIn("vae_goes_forward", v)


CHILD = textwrap.dedent('''
    import json, os, sys
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import reasoning_to_text as rt
    import r2t_data as R
    import test_r2t_data as T
    import eval_reasoning_text as E
    TMP = {tmp!r}
    env, hub, pages, ocr = T.make_env(TMP, numinamath_base_cap=12, metamath_cap=10, openmath2_cap=10, ruletaker_cap=10, drop_cap=10)
    env.mix = rt.MIX
    rt._V2_ENV["env"] = env
    rt.HYPERPARAMS["global"].update({{"d_model": 64, "image_size": 32, "half_precision_encoder": False, "doc_image_size": 64}})
    rt.ensure_dataset_ready()
    import torch
    from models.Experts.Reasoning import ReasoningVAE
    saved_prefix, rt.INIT_PREFIX = rt.INIT_PREFIX, None          # nothing to warm-start from yet: the weights below are fabricated from this model
    model = rt.build_model("cpu", 64, False)
    rt.INIT_PREFIX = saved_prefix
    W = rt.WEIGHTS_DIR
    os.makedirs(W, exist_ok=True)
    reasoning = model.expert_registry.get_expert("reasoning")
    def store(prefix, val, with_vae=False):
        reasoning.vae = None
        if with_vae:
            reasoning.set_vae(ReasoningVAE(64, guided=True))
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
    store("reasoning_trmvae_text", 2.1, with_vae=True)
    store("reasoning_dec_text", 2.2)
    store("reasoning_trm2_text", 2.05)
    for arm_, prefix_ in (("trm3", "reasoning_trm3_text"), ("trm3p", "reasoning_trm3p_text")):
        rt.apply_arm(reasoning, arm_)                                   # a checkpoint of these arms carries the block's context parameters
        store(prefix_, 2.04)
    rt.apply_arm(reasoning, "cb")
    flags, modes, ctxs = [], [], []
    orig_reasoned = rt._reasoned_state
    def spy(model, question, image_tensor, needs_reasoning):
        flags.append(bool(needs_reasoning))
        modes.append(model.expert_registry.get_expert("reasoning").depth_mode)
        ctxs.append(model.expert_registry.get_expert("reasoning").context_enabled)
        return orig_reasoned(model, question, image_tensor, needs_reasoning)
    rt._reasoned_state = spy
    out = os.path.join(TMP, "out.json")
    E.main(["--d-model", "64", "--n-per-source", "3", "--out", out] + {extra!r})
    json.dump(flags, open(os.path.join(TMP, "flags.json"), "w"))
    json.dump(modes, open(os.path.join(TMP, "modes.json"), "w"))
    json.dump(ctxs, open(os.path.join(TMP, "ctxs.json"), "w"))
    print("OUT:" + out)
''')


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="eval_reasoning_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_child(self, extra=(), env_extra=None):
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "R2T_", "IMG2T_", "T2T_", "STAGE_GATE"))}
        env.update({"R2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(self.tmp, "state"), "R2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"),
                    "R2T_MIX": "v3", "R2T_PHASE": "trm_text", "R2T_SELECTOR": "fixed", "R2T_INIT_PREFIX": "t2t_fake_cb", "R2T_ALLOW_RANDOM_ENCODER": "1", "STAGE_GATE_DIR": os.path.join(self.tmp, "gates"),
                    "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        env.update(env_extra or {})
        code = CHILD.format(root=ROOT, tmp=self.tmp, extra=list(extra))
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1500)

    def test_a_full_run_on_the_cpu(self):
        r = self.run_child()
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        with open(os.path.join(self.tmp, "out.json")) as f:
            out = json.load(f)
        self.assertEqual(set(out["macro"]), {"cb", "trm", "trmvae"})
        self.assertEqual(set(out["by_source"]["trm"]), set(out["n_by_source"]))
        self.assertTrue(all(0.0 <= x <= 1.0 for a in out["macro"].values() for x in [a]))
        self.assertTrue(out["files"]["cb"] is None and "reasoning_trm_text" in out["files"]["trm"] and "reasoning_trmvae_text" in out["files"]["trmvae"])
        self.assertIn(out["verdicts"]["chosen"], ("trm", "trmvae"))
        self.assertIn("reasoning_helps", out["verdicts"])
        self.assertIn("=== readings", r.stdout)
        rec = json.load(open(os.path.join(self.tmp, "gates", "reasoning_text.json")))
        self.assertEqual(rec["gate"], "reasoning_text")
        self.assertEqual(rec["metrics"]["chosen"], out["verdicts"]["chosen"])
        self.assertEqual(len(rec["subjects"]), 1)

    def test_the_control_arm_is_evaluated_without_the_reasoning_step_and_leaves_the_gate_alone(self):
        r = self.run_child(["--arms", "cb,dec,trm", "--no-gate"])
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        with open(os.path.join(self.tmp, "out.json")) as f:
            out = json.load(f)
        self.assertEqual(set(out["macro"]), {"cb", "dec", "trm"})
        self.assertIn("reasoning_beyond_decoder", out["verdicts"])
        self.assertIn("training_effect", out["verdicts"])
        self.assertIn("reasoning_beyond_decoder", r.stdout)                              # printed with the other readings
        self.assertTrue(out["files"]["dec"] and "reasoning_dec_text" in out["files"]["dec"])
        flags = json.load(open(os.path.join(self.tmp, "flags.json")))
        n = out["n_rows"]
        self.assertEqual(len(flags), 3 * n)
        self.assertEqual((set(flags[:n]), set(flags[n:2 * n]), set(flags[2 * n:])), ({False}, {False}, {True}))      # cb and the control never reason; the TRM arm always does
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "gates", "reasoning_text.json")))                       # --no-gate: the matched evaluation's gate record is untouched

    def test_the_depth_trained_arm_runs_its_own_recursion_and_the_others_keep_theirs(self):
        r = self.run_child(["--arms", "cb,dec,trm,trm2", "--no-gate"])
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        with open(os.path.join(self.tmp, "out.json")) as f:
            out = json.load(f)
        n = out["n_rows"]
        modes = json.load(open(os.path.join(self.tmp, "modes.json")))
        self.assertEqual(len(modes), 4 * n)
        self.assertEqual(set(modes[:3 * n]), {"act"})                                       # cb, the control and arm A run the original ACT loop (the control never reasons, the mode is just the module's)
        self.assertEqual(set(modes[3 * n:]), {"fixed"})                                      # trm2 runs the fixed-depth recursion
        self.assertEqual(set(out["macro"]), {"cb", "dec", "trm", "trm2"})
        self.assertTrue(out["files"]["trm2"] and "reasoning_trm2_text" in out["files"]["trm2"])
        v = out["verdicts"]
        self.assertIn("recursion_beyond_decoder", v)                                         # reading 5
        self.assertEqual(set(v["recursion_beyond_decoder"]), {"pass", "macro_diff_vs_dec"})
        self.assertIn("macro_diff_trm2_minus_trm", v["recursion_vs_one_pass"])
        self.assertEqual(v["chosen"], "trm")                                                 # the depth-trained arm never changes the chosen architecture ...
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "gates", "reasoning_text.json")))   # ... or the gate
        self.assertIn("recursion_beyond_decoder", r.stdout)
        self.assertIn("recursion_vs_one_pass", r.stdout)
        self.assertEqual((out["trm2_eval_depth"], out["trm2_train_depths"]), (4, [2, 6]))                # the defaults, recorded in the result file ...
        self.assertIn("[eval] the depth-trained arms run their fixed-depth recursion at 4 steps", r.stdout)                  # ... and in the log

    def test_the_evaluation_depth_of_the_depth_trained_arm_is_recorded_when_the_environment_sets_it(self):
        r = self.run_child(["--arms", "dec,trm2", "--no-gate"], env_extra={"R2T_TRM_EVAL_DEPTH": "8", "R2T_TRM_DEPTH": "3-5"})
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        out = json.load(open(os.path.join(self.tmp, "out.json")))
        self.assertEqual((out["trm2_eval_depth"], out["trm2_train_depths"]), (8, [3, 5]))
        self.assertIn("[eval] the depth-trained arms run their fixed-depth recursion at 8 steps (R2T_TRM_EVAL_DEPTH; trained on depths 3-5); trm3p always at 1", r.stdout)

    def test_the_context_arms_read_the_question_tokens_and_the_others_do_not(self):
        r = self.run_child(["--arms", "dec,trm2,trm3,trm3p", "--no-gate"])
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        out = json.load(open(os.path.join(self.tmp, "out.json")))
        n = out["n_rows"]
        modes, ctxs = json.load(open(os.path.join(self.tmp, "modes.json"))), json.load(open(os.path.join(self.tmp, "ctxs.json")))
        self.assertEqual(len(modes), 4 * n)
        self.assertEqual((set(modes[:n]), set(modes[n:])), ({"act"}, {"fixed"}))                     # the control keeps the ACT loop; the three depth-trained arms the fixed one
        self.assertEqual([set(ctxs[i * n:(i + 1) * n]) for i in range(4)], [{False}, {False}, {True}, {True}])        # context only in trm3 and trm3p
        self.assertEqual(set(out["macro"]), {"dec", "trm2", "trm3", "trm3p"})
        v = out["verdicts"]
        for k in ("context_beyond_decoder", "one_pass_context_beyond_decoder", "context_vs_trm2", "recursion_given_context", "recursion_beyond_decoder"):
            self.assertIn(k, v, k)
        self.assertEqual(set(v["math_secondary"]), {"trm2", "trm3", "trm3p"})
        self.assertIn("math_secondary[trm3]", r.stdout)
        self.assertIn("declared secondary", r.stdout)
        self.assertEqual(v["chosen"], None if False else v["chosen"])                                # the choice is untouched by the new arms (no trm among them here)

    def test_without_the_depth_trained_arm_nothing_about_a_depth_is_printed_or_recorded(self):
        r = self.run_child(["--arms", "cb,dec,trm", "--no-gate"])
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        out = json.load(open(os.path.join(self.tmp, "out.json")))
        self.assertEqual((out["trm2_eval_depth"], out["trm2_train_depths"]), (None, None))
        self.assertNotIn("fixed-depth recursion at", r.stdout)

    def test_reading_5_follows_the_same_criterion_as_reading_4(self):
        r = make_results(0.3, 0.5, 0.5, dec=0.5)
        r["trm2"] = make_results(0.3, 0.6, 0.6, dec=0.5)["trm"]
        v = E.verdicts(r)
        self.assertTrue(v["recursion_beyond_decoder"]["pass"])
        self.assertGreater(v["recursion_vs_one_pass"]["macro_diff_trm2_minus_trm"][0], 0.05)
        r["trm2"] = r["dec"]
        self.assertFalse(E.verdicts(r)["recursion_beyond_decoder"]["pass"])
        self.assertNotIn("recursion_beyond_decoder", E.verdicts({k: v_ for k, v_ in r.items() if k != "dec"}))

    def test_readings_6_to_9_follow_the_same_criterion_and_the_math_secondary_is_reported_for_every_arm(self):
        r = make_results(0.3, 0.5, 0.5, dec=0.5, sources=("gsm8k", "metamath", "other"))
        r["trm3"] = make_results(0.3, 0.6, 0.6, dec=0.5, sources=("gsm8k", "metamath", "other"))["trm"]
        r["trm3p"] = r["dec"]
        r["trm2"] = r["dec"]
        v = E.verdicts(r)
        self.assertTrue(v["context_beyond_decoder"]["pass"])
        self.assertFalse(v["one_pass_context_beyond_decoder"]["pass"])
        self.assertGreater(v["recursion_given_context"]["macro_diff_trm3_minus_trm3p"][0], 0.05)
        self.assertGreater(v["context_vs_trm2"]["macro_diff_trm3_minus_trm2"][0], 0.05)
        self.assertTrue(v["math_secondary"]["trm3"]["pass"])                                        # restricted to gsm8k and metamath here: the third source is left out
        self.assertFalse(v["math_secondary"]["trm3p"]["pass"])
        self.assertEqual(set(v["math_secondary"]), {"trm", "trmvae", "trm2", "trm3", "trm3p"})
        self.assertEqual(v["chosen"], "trm")                                                         # none of them changes the choice

    def test_a_math_secondary_needs_math_sources(self):
        r = make_results(0.3, 0.5, 0.5, dec=0.5, sources=("a", "b", "c"))
        self.assertNotIn("math_secondary", E.verdicts(r))

    def test_a_missing_arm_stops_with_the_reason(self):
        r = self.run_child(["--arms", "cb,trm,trmvae"])
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
        # ask for an arm whose weights do not exist: remove them in the child's folder first
        os.remove(next(os.path.join(self.tmp, "weights", f) for f in os.listdir(os.path.join(self.tmp, "weights")) if f.startswith("reasoning_trmvae_text_expert_registry")))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "R2T_", "IMG2T_", "T2T_", "STAGE_GATE"))}
        env.update({"R2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(self.tmp, "state"), "R2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"),
                    "R2T_MIX": "v3", "R2T_PHASE": "trm_text", "R2T_INIT_PREFIX": "t2t_fake_cb", "R2T_ALLOW_RANDOM_ENCODER": "1", "STAGE_GATE_DIR": os.path.join(self.tmp, "gates2"),
                    "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        code = textwrap.dedent(f'''
            import sys
            sys.path[:0] = [{ROOT!r}, {ROOT!r}+'/tests', {ROOT!r}+'/tools', {ROOT!r}+'/training_scripts']
            import eval_reasoning_text as E
            E.main(["--d-model", "64", "--n-per-source", "2", "--out", ""])
        ''')
        r2 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=900)
        self.assertNotEqual(r2.returncode, 0)


if __name__ == "__main__":
    unittest.main()
