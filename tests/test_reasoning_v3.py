"""
Tests for R2T_MIX=v3 in reasoning_to_text.py (CHANGELOG_reasoning_to_text.md Round 10): the phase table (two matched text arms, ocr_reason, rl_text, image_reason, rl_image), the
architecture choice R2T_ARCH, the progress-file names it shares with v2, the per-phase RL weight prefixes, the matched-hyper-parameter guard, and a real CPU train() run of the
TRM arm through the v3 entry points. Same child-process harness as test_reasoning_v2.py (the module reads its environment at import).
    <environment with torch, pillow, pyarrow, datasets, sentencepiece> test_reasoning_v3.py -v
"""
import json
import os
import unittest

from test_reasoning_v2 import Child, ROOT, tearDownModule  # noqa: F401  (tearDownModule: the tripwire on the project's real state)

V3 = {"R2T_MIX": "v3"}


class TestPhaseTable(Child):
    def env(self, **over):
        over = {k: (v.replace("__TMP__", self.tmp) if isinstance(v, str) else v) for k, v in over.items()}
        return super().env(**over)

    def test_phases_arms_and_progress_names(self):
        r = self.run_child('''
            out = {"progress": os.path.basename(rt.PROGRESS_PATH), "prefix": rt.STAGE_PREFIX, "train_dir": rt.TRAIN_DIR, "arch": rt.ARCH, "tag": rt.MIX_TAG, "phases": {}}
            for p, c in rt.PHASES.items():
                out["phases"][p] = {"stages": list(c["stages"]), "vae": c["vae"], "pred": c["predecessor"], "replay": list(c["replay"]), "ready": c.get("ready", True),
                                    "needs_arch": c.get("needs_arch", False), "prefix": rt.phase_prefix(p), "progress": os.path.basename(rt.phase_progress_path(p)),
                                    "mods": sorted(rt.phase_modalities(p))}
            print("JSON:" + json.dumps(out))
        ''', R2T_PHASE="trm_text", **V3)
        d = self.json_of(r)
        ph = d["phases"]
        self.assertEqual(d["progress"], "reasoning_to_text_progress_trm_text_v2.json")           # v3 shares v2's files: an arm run under either name is the same run
        self.assertEqual((d["tag"], d["arch"], d["prefix"], d["train_dir"]), ("v2", None, "reasoning_trm_text", "v2:trm_text:train"))
        self.assertEqual(list(ph), ["trm_text", "trmvae_text", "dec_text", "trm2_text", "trm3_text", "trm3p_text", "cot_text", "ocr_reason", "rl_text", "image_reason", "rl_image"])
        # the two arms: same rows, no predecessor (both start from the text_to_text weights), the VAE only in B, the tune stage only in A
        self.assertEqual((ph["trm_text"]["pred"], ph["trmvae_text"]["pred"]), (None, None))
        self.assertEqual((ph["trm_text"]["vae"], ph["trmvae_text"]["vae"]), (False, "guided"))
        self.assertEqual(ph["trm_text"]["stages"], ["tune", "train"])
        self.assertEqual(ph["trmvae_text"]["stages"], ["train"])
        self.assertEqual(ph["trm_text"]["mods"], ["text"])
        self.assertEqual(ph["trmvae_text"]["mods"], ["text"])
        # without the architecture choice the later phases have no predecessor and say so
        self.assertTrue(ph["ocr_reason"]["needs_arch"])
        self.assertIsNone(ph["ocr_reason"]["pred"])
        self.assertEqual(ph["rl_text"]["mods"], ["ocr", "text"])                                # replays the OCR rows
        self.assertEqual((ph["rl_text"]["prefix"], ph["rl_image"]["prefix"]), ("reasoning_rl_text", "reasoning_rl_image"))   # two RL runs never share files
        self.assertFalse(ph["image_reason"]["ready"])
        self.assertFalse(ph["rl_image"]["ready"])
        self.assertTrue(all(c["progress"].endswith("_v2.json") for c in ph.values()))

    def test_arch_sets_the_predecessor_and_the_vae_of_the_later_phases(self):
        for arch, pred, vae in (("trm", "trm_text", False), ("trmvae", "trmvae_text", "guided")):
            r = self.run_child('''
                print("JSON:" + json.dumps({"ocr": [rt.PHASES["ocr_reason"]["predecessor"], rt.PHASES["ocr_reason"]["vae"]], "rl": [rt.PHASES["rl_text"]["predecessor"], rt.PHASES["rl_text"]["vae"]],
                                            "prefix": rt.phase_prefix(rt.PHASES["ocr_reason"]["predecessor"])}))
            ''', R2T_PHASE="ocr_reason", R2T_ARCH=arch, **V3)
            d = self.json_of(r)
            self.assertEqual(d["ocr"], [pred, vae])
            self.assertEqual(d["rl"], ["ocr_reason", vae])
            self.assertEqual(d["prefix"], f"reasoning_{pred}")

    def test_unknown_arch_and_mix_raise(self):
        r = self.run_child("print('x')", R2T_PHASE="ocr_reason", R2T_ARCH="vae", **V3)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("R2T_ARCH='vae'", r.stderr)
        r = self.run_child("print('x')", R2T_MIX="v4")
        self.assertIn("expected v2 or v3", r.stderr)

    def test_a_phase_that_needs_the_architecture_or_is_not_wired_is_refused_with_the_reason(self):
        r = self.run_child('''
            import argparse
            try:
                rt.run_stages(argparse.Namespace(wandb_key="_"), "cpu")
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="ocr_reason", **V3)
        self.assertIn("set R2T_ARCH=trm or R2T_ARCH=trmvae", self.json_of(r))
        r = self.run_child('''
            import argparse
            try:
                rt.run_stages(argparse.Namespace(wandb_key="_"), "cpu")
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="image_reason", R2T_ARCH="trm", **V3)
        self.assertIn("not wired yet", self.json_of(r))

    def test_ocr_reason_needs_the_aligned_ocr_run_and_its_gate(self):
        r = self.run_child('''
            import argparse
            try:
                rt.run_stages(argparse.Namespace(wandb_key="_"), "cpu")
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="ocr_reason", R2T_ARCH="trm", **V3)
        self.assertIn("set R2T_ALIGNED_PREFIX", self.json_of(r))
        # with the prefix set but no gate record and no weights: the warm start stops on the missing files before anything is trained
        r = self.run_child('''
            import torch
            os.makedirs(rt.WEIGHTS_DIR, exist_ok=True)
            class M: pass
            m = M(); m.combine = torch.nn.Linear(2, 2); m.router = torch.nn.Linear(2, 2); m.expert_registry = torch.nn.Linear(2, 2)
            try:
                rt._load_aligned(m, "cpu")
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="ocr_reason", R2T_ARCH="trm", R2T_ALIGNED_PREFIX="ocr3t", **V3)
        self.assertIn("no ocr3t_combine", self.json_of(r))

    def test_the_gate_stops_the_aligned_load_and_a_passed_record_for_these_files_lets_it_through(self):
        r = self.run_child('''
            import torch
            import stage_gates
            os.makedirs(rt.WEIGHTS_DIR, exist_ok=True)
            class M: pass
            m = M(); m.combine = torch.nn.Linear(2, 2); m.router = torch.nn.Linear(2, 2); m.expert_registry = torch.nn.Linear(2, 2)
            files = []
            for comp in ("combine", "router", "expert_registry"):
                f = os.path.join(rt.WEIGHTS_DIR, f"ocr3t_{comp}_best_epoch_0001_complete_valLoss1.0000.pt")
                torch.save(m.combine.state_dict() if comp == "combine" else m.router.state_dict(), f)
                files.append(f)
            out = {}
            rt._load_tolerant = lambda module, path, device: None          # only the gate is under test
            try:
                rt._load_aligned(m, "cpu")
            except stage_gates.GateError as e:
                out["no_record"] = "has no record" in str(e) and "eval_ocr_docvqa.sh" in str(e)
            stage_gates.write_record("ocr_stage", False, {"reads_pages": False}, {}, files)
            try:
                rt._load_aligned(m, "cpu")
            except stage_gates.GateError as e:
                out["failed"] = "FAILED" in str(e)
            stage_gates.write_record("ocr_stage", True, {}, {}, files)
            rt._load_aligned(m, "cpu")
            out["passed_loads"] = True
            print("JSON:" + json.dumps(out))
        ''', R2T_PHASE="ocr_reason", R2T_ARCH="trm", R2T_ALIGNED_PREFIX="ocr3t", STAGE_GATE_DIR="__TMP__/gates", **V3)
        self.assertEqual(self.json_of(r), {"no_record": True, "failed": True, "passed_loads": True})

    def test_the_guided_vae_phase_is_refused_until_it_is_built(self):
        r = self.run_child('''
            import argparse
            rt.GUIDED_VAE_IMPLEMENTED = False
            try:
                rt.run_stages(argparse.Namespace(wandb_key="_"), "cpu")
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="trmvae_text", **V3)
        self.assertIn("guided VAE", self.json_of(r))

    def test_v1_and_v2_are_unchanged(self):
        r = self.run_child('''
            print("JSON:" + json.dumps({"mix": rt.MIX, "tag": rt.MIX_TAG, "phases": list(rt.PHASES), "progress": os.path.basename(rt.PROGRESS_PATH), "rl": rt.IS_RL, "prefix": rt.STAGE_PREFIX}))
        ''', R2T_MIX="v2", R2T_PHASE="rl")
        d = self.json_of(r)
        self.assertEqual((d["mix"], d["tag"], d["phases"], d["progress"], d["rl"], d["prefix"]),
                         ("v2", "v2", ["trm_text", "trm_ocr", "vae_text", "vae_image", "rl"], "reasoning_to_text_progress_rl_v2.json", True, "reasoning_rl"))
        r = self.run_child('''
            print("JSON:" + json.dumps({"mix": rt.MIX, "tag": rt.MIX_TAG, "phases": list(rt.PHASES)}))
        ''', R2T_PHASE="trm_text")
        d = self.json_of(r)
        self.assertEqual((d["mix"], d["tag"], d["phases"]), (None, None, ["trm_text", "trm_ocr", "vae_text", "vae_image", "rl"]))


class TestArmA(Child):
    def test_the_trm_arm_trains_through_the_v3_entry_points_and_prints_its_fingerprint(self):
        r = self.run_child('''
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            small_model()
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=False)
            print("JSON:" + json.dumps(sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_trm_text_"))[:3]))
        ''', R2T_PHASE="trm_text", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0", **V3)
        files = self.json_of(r)
        self.assertTrue(files)
        self.assertRegex(r.stdout, r"\[train\] FINGERPRINT phase trm_text \| hyperparameters [0-9a-f]{12} \{.*\} \| epochs 1 \| train rows \d+ \(first 2000 inputs [0-9a-f]{12}\) \| val rows \d+")

    def test_the_options_of_the_handed_command_run(self):
        """reasoning_text_arms.sh exports the fixed selector, the worked-solution decoder targets, the scaled decoder rate and the 3-epoch override; the arm trains with them."""
        r = self.run_child('''
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            small_model()
            rt.HYPERPARAMS["epochs"] = 1
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=False)
            print("JSON:" + json.dumps({"epochs_override": rt._OVERRIDES_SEEN if hasattr(rt, "_OVERRIDES_SEEN") else None,
                                        "coef": rt.HYPERPARAMS["reward"]["trajectory_decoder_coef"], "dec": rt.HYPERPARAMS["decoder_lr_scale"], "selector": rt.SELECTOR}))
        ''', R2T_PHASE="trm_text", R2T_SELECTOR="fixed", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0",
            R2T_OVERRIDES=json.dumps({"epochs": 3, "reward.trajectory_decoder_coef": 0.5, "decoder_lr_scale": 0.1}), **V3)
        d = self.json_of(r)
        self.assertEqual((d["coef"], d["dec"], d["selector"]), (0.5, 0.1, "fixed"))
        self.assertRegex(r.stdout, r"\[train\] FINGERPRINT phase trm_text")

    def test_arm_b_trains_with_the_guided_vae_and_saves_it(self):
        r = self.run_child('''
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            small_model()
            from models.Experts import Reasoning as RM
            modes = []
            orig = RM.ReasoningVAE.forward
            def spy(self, h, prior_feat=None, kl_mode="std"):
                modes.append(kl_mode)
                return orig(self, h, prior_feat=prior_feat, kl_mode=kl_mode)
            RM.ReasoningVAE.forward = spy
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=rt.PHASE_CFG["vae"])
            import glob
            reg = sorted(glob.glob(os.path.join(rt.WEIGHTS_DIR, "reasoning_trmvae_text_expert_registry_latest_*.pt")))[-1]
            print("JSON:" + json.dumps({"vae": rt.PHASE_CFG["vae"], "has_vae": rt._checkpoint_has_vae(reg), "has_guided": rt._checkpoint_has_guided_vae(reg),
                                        "guided_calls": modes.count("guided"), "std_calls": modes.count("std"), "none_calls": modes.count("none")}))
        ''', R2T_PHASE="trmvae_text", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0", **V3)
        d = self.json_of(r)
        self.assertEqual(d["vae"], "guided")
        self.assertTrue(d["has_vae"] and d["has_guided"])                      # a later phase attaches the guided VAE from the checkpoint's keys
        self.assertGreater(d["guided_calls"], 0)                               # rows with a worked solution were pulled toward their segments
        self.assertGreater(d["std_calls"], 0)                                  # rows without one (and validation) use the standard KL, no guide
        self.assertIn("guided VAE (ReGuLaR-style", r.stdout)
        self.assertRegex(r.stdout, r"\[train\] FINGERPRINT phase trmvae_text")

    def test_an_arm_without_the_shared_tuned_hyperparameters_is_refused(self):
        r = self.run_child('''
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            rt.HYPERPARAMS["epochs"] = 1
            rt.ensure_dataset_ready()
            try:
                rt.load_best_hparams()
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="trm_text", **V3)
        msg = self.json_of(r)
        self.assertIn("run the tune stage of trm_text first", msg)
        self.assertIn("the text arms and the control must train with the same ones", msg)
        r = self.run_child('''
            print("JSON:" + json.dumps(rt.load_best_hparams()["batch_size"]))
        ''', R2T_PHASE="trm_text", R2T_ALLOW_DEFAULT_HP="1", **V3)
        self.assertGreater(self.json_of(r), 0)

    def test_an_arm_run_under_v2_is_the_same_run_as_under_v3(self):
        """arm A may be started with R2T_MIX=v2 (the command of the v2 mock) or v3: the progress file and the weights carry the same names, so the later v3 phases see it complete."""
        r = self.run_child('''
            os.makedirs(rt.STATE_DIR, exist_ok=True)
            with open(os.path.join(rt.STATE_DIR, "reasoning_to_text_progress_trm_text_v2.json"), "w") as f:
                json.dump({"completed": ["tune", "train"]}, f)
            print("JSON:" + json.dumps({"ocr_pred_done": rt.predecessor_complete("ocr_reason")}))
        ''', R2T_PHASE="ocr_reason", R2T_ARCH="trm", **V3)
        self.assertTrue(self.json_of(r)["ocr_pred_done"])


class TestControl(Child):
    """The decoder-only control arm (dec_text, Round 11): the arms' rows, start and hyper-parameters, no row through the reasoning module."""

    def test_the_control_is_the_arms_data_with_the_reasoning_module_off(self):
        r = self.run_child('''
            srcs = sorted(rt.PHASES["dec_text"]["sources"])
            out = {"dec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in rt.PHASES["dec_text"].items() if k in ("vae", "predecessor", "stages", "replay", "reasoning", "ready", "data_phase")},
                   "arm_reasoning": rt.PHASES["trm_text"]["reasoning"], "same_sources": rt.PHASES["dec_text"]["sources"] == rt.PHASES["trm_text"]["sources"],
                   "prefix": rt.phase_prefix("dec_text"), "progress": os.path.basename(rt.phase_progress_path("dec_text")), "mods": sorted(rt.phase_modalities("dec_text")),
                   "control": rt.is_control(), "needs_in_control": sorted({rt.row_needs_reasoning({"source": s}) for s in srcs})}
            rt.PHASE_CFG = rt.PHASES["trm_text"]
            out["needs_in_arm"] = sorted({rt.row_needs_reasoning({"source": s}) for s in srcs}); out["control_in_arm"] = rt.is_control()
            print("JSON:" + json.dumps(out))
        ''', R2T_PHASE="dec_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        self.assertEqual(d["dec"], {"vae": False, "predecessor": None, "stages": ["train"], "replay": [], "reasoning": False, "ready": True, "data_phase": "text"})
        self.assertTrue(d["arm_reasoning"] and d["same_sources"])
        self.assertEqual((d["prefix"], d["progress"], d["mods"]), ("reasoning_dec_text", "reasoning_to_text_progress_dec_text_v2.json", ["text"]))
        self.assertEqual((d["control"], d["needs_in_control"]), (True, [False]))            # the fixed selector sends every row through reasoning, except in the control
        self.assertEqual((d["control_in_arm"], d["needs_in_arm"]), (False, [True]))

    def run_phase(self, phase):
        return self.run_child('''
            import torch
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            small_model()
            calls = {"reasoning": 0, "imitation": 0, "decoder_traj": 0}
            def wrap(name, key):
                orig = getattr(rt, name)
                def spy(*a, **k):
                    calls[key] += 1
                    return orig(*a, **k)
                setattr(rt, name, spy)
            wrap("_apply_reasoning", "reasoning"); wrap("trajectory_imitation_loss", "imitation"); wrap("trajectory_decoder_loss", "decoder_traj")
            holder = {}
            orig_build = rt.build_model
            def build(*a, **k):
                m = orig_build(*a, **k)
                holder["m"] = m
                holder["reasoning"] = {n: p.detach().clone() for n, p in m.expert_registry.get_expert("reasoning").named_parameters()}
                holder["decoder"] = {n: p.detach().clone() for n, p in m.expert_registry.get_expert("text_output").named_parameters()}
                return m
            rt.build_model = build
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=False)
            m = holder["m"]
            same = lambda before, expert: all(torch.equal(before[n], p.detach()) for n, p in m.expert_registry.get_expert(expert).named_parameters())
            print("JSON:" + json.dumps({"calls": calls, "reasoning_unchanged": same(holder["reasoning"], "reasoning"), "decoder_unchanged": same(holder["decoder"], "text_output"),
                                        "files": sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_")), "prefix": rt.STAGE_PREFIX}))
        ''', R2T_PHASE=phase, R2T_SELECTOR="fixed", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0",
            R2T_OVERRIDES=json.dumps({"reward.trajectory_decoder_coef": 0.5, "reward.trajectory_decoder_prob": 1.0}), **V3)

    def test_the_control_trains_the_decoder_and_the_worked_solution_term_but_never_calls_or_trains_the_reasoning_module(self):
        r = self.run_phase("dec_text")
        d = self.json_of(r)
        self.assertEqual(d["calls"]["reasoning"], 0)                         # the reasoning expert is never called ...
        self.assertTrue(d["reasoning_unchanged"])                            # ... and so never trained (no gradient: its weights are bit for bit the initial ones)
        self.assertFalse(d["decoder_unchanged"])                             # the decoder is trained
        self.assertEqual(d["calls"]["imitation"], 0)                         # the imitation of the trajectory is the reasoning module's own loss
        self.assertGreater(d["calls"]["decoder_traj"], 0)                    # the decoder still learns to write the worked solutions: the control gets the same data signal as the arms
        self.assertEqual(d["prefix"], "reasoning_dec_text")
        self.assertTrue(any(f.startswith("reasoning_dec_text_expert_registry_") for f in d["files"]), d["files"])
        self.assertIn("REASONING OFF: the decoder-only control", r.stdout)
        self.assertRegex(r.stdout, r"\[train\] FINGERPRINT phase dec_text \| hyperparameters [0-9a-f]{12}")

    def test_an_arm_calls_and_trains_the_reasoning_module_and_imitates_the_trajectory(self):
        d = self.json_of(self.run_phase("trm_text"))                          # the contrast that gives the control its meaning
        self.assertGreater(d["calls"]["reasoning"], 0)
        self.assertFalse(d["reasoning_unchanged"])
        self.assertGreater(d["calls"]["imitation"], 0)
        self.assertGreater(d["calls"]["decoder_traj"], 0)


class TestRecursion(Child):
    """The depth-trained arm (trm2_text, Round 12): arm A's data and start, the TRM block run for a fixed number of steps drawn per row, deep supervision, its own weight prefix."""

    def test_the_phase_is_arm_a_with_the_recursion_switched_on_and_its_own_files(self):
        r = self.run_child('''
            a, b = rt.PHASES["trm_text"], rt.PHASES["trm2_text"]
            m = rt.build_model("cpu", 64, False, phase="trm2_text")
            e = m.expert_registry.get_expert("reasoning")
            m0 = rt.build_model("cpu", 64, False, phase="trm_text")
            e0 = m0.expert_registry.get_expert("reasoning")
            print("JSON:" + json.dumps({"same_sources": a["sources"] == b["sources"], "same_data": a["data_phase"] == b["data_phase"], "recursion": [a.get("recursion"), b.get("recursion")],
                                        "stages": list(b["stages"]), "vae": b["vae"], "pred": b["predecessor"], "prefix": rt.phase_prefix("trm2_text"),
                                        "progress": os.path.basename(rt.phase_progress_path("trm2_text")), "control": rt.is_control(), "needs": rt.row_needs_reasoning({"source": "gsm8k"}),
                                        "v2": [e.depth_mode, list(e.train_depth), e.eval_depth, e.max_steps], "arm_a": [e0.depth_mode, e0.max_steps], "consts": [list(rt.TRM_DEPTH), rt.TRM_EVAL_DEPTH, rt.DEEP_SUP_COEF]}))
        ''', R2T_PHASE="trm_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        self.assertTrue(d["same_sources"] and d["same_data"])
        self.assertEqual(d["recursion"], [None, "v2"])
        self.assertEqual((d["stages"], d["vae"], d["pred"]), (["train"], False, None))
        self.assertEqual((d["prefix"], d["progress"]), ("reasoning_trm2_text", "reasoning_to_text_progress_trm2_text_v2.json"))
        self.assertEqual((d["control"], d["needs"]), (False, True))
        self.assertEqual(d["v2"], ["fixed", [2, 6], 4, 6])                      # defaults: depths 2-6 in training, 4 in evaluation
        self.assertEqual(d["arm_a"], ["act", 4])                                # every other phase keeps the original loop and its budget
        self.assertEqual(d["consts"], [[2, 6], 4, 0.5])

    def test_the_settings_come_from_the_environment_and_bad_ones_are_refused(self):
        r = self.run_child('''
            print("JSON:" + json.dumps([list(rt.TRM_DEPTH), rt.TRM_EVAL_DEPTH, rt.DEEP_SUP_COEF]))
        ''', R2T_PHASE="trm2_text", R2T_TRM_DEPTH="3-5", R2T_TRM_EVAL_DEPTH="7", R2T_TRM_DEEP_SUP="0.25", **V3)
        self.assertEqual(self.json_of(r), [[3, 5], 7, 0.25])
        r = self.run_child("print('x')", R2T_PHASE="trm2_text", R2T_TRM_DEPTH="4", **V3)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])                       # a single integer is a fixed depth
        for bad in ({"R2T_TRM_DEPTH": "5-2"}, {"R2T_TRM_DEPTH": "a-b"}, {"R2T_TRM_EVAL_DEPTH": "0"}, {"R2T_TRM_DEEP_SUP": "-1"}):
            r = self.run_child("print('x')", R2T_PHASE="trm2_text", **bad, **V3)
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertIn("expected", r.stderr, bad)

    def run_phase(self, phase, **env):
        return self.run_child('''
            import torch
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            small_model()
            seen = {"depths": [], "ds": 0, "ds_lens": [], "ctx_in": [], "ctx_out": [], "ctx_len": []}
            orig_apply = rt._apply_reasoning
            def spy_apply(expert, state):
                seen["ctx_in"].append(hasattr(state, "context_tokens"))
                if hasattr(state, "context_tokens"):
                    seen["ctx_len"].append(int(state.context_tokens.size(1)))
                out = orig_apply(expert, state)
                seen["ctx_out"].append(hasattr(out, "context_tokens") or hasattr(out, "token_memory"))
                if expert.training:
                    seen["depths"].append(expert.last_depth)
                return out
            rt._apply_reasoning = spy_apply
            orig_ds = rt.deep_supervision_loss
            def spy_ds(text_expert, step_states, *a, **k):
                seen["ds"] += 1
                seen["ds_lens"].append(None if step_states is None else len(step_states))
                return orig_ds(text_expert, step_states, *a, **k)
            rt.deep_supervision_loss = spy_ds
            holder = {}
            orig_build = rt.build_model
            def build(*a, **k):
                m = orig_build(*a, **k)
                holder["m"] = m
                r_ = m.expert_registry.get_expert("reasoning")
                holder["trm"] = {n: p.detach().clone() for n, p in r_.trm.named_parameters()}
                holder["act"] = {n: p.detach().clone() for n, p in r_.act.named_parameters()}
                holder["ctx"] = {n: p.detach().clone() for n, p in r_.named_parameters() if n.startswith("ctx_")}
                return m
            rt.build_model = build
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=False)
            r_ = holder["m"].expert_registry.get_expert("reasoning")
            same = lambda before, mod: all(torch.equal(before[n], p.detach()) for n, p in mod.named_parameters())
            ctx_now = {n: p.detach() for n, p in r_.named_parameters() if n.startswith("ctx_")}
            saved = sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith(rt.STAGE_PREFIX + "_expert_registry_") and "_latest_" in f)
            def flat(o, out):
                if isinstance(o, dict):
                    for k_, v_ in o.items():
                        out.add(str(k_)); flat(v_, out)
                return out
            saved_keys = flat(torch.load(os.path.join(rt.WEIGHTS_DIR, saved[0]), map_location="cpu"), set()) if saved else set()
            print("JSON:" + json.dumps({"seen": seen, "trm_unchanged": same(holder["trm"], r_.trm), "act_unchanged": same(holder["act"], r_.act), "keep": r_.keep_step_states,
                                        "ctx_params": sorted(holder["ctx"]), "ctx_trained": bool(holder["ctx"]) and not all(torch.equal(holder["ctx"][n], ctx_now[n]) for n in holder["ctx"]),
                                        "saved_has_ctx": any("ctx_proj" in k_ for k_ in saved_keys), "context_enabled": r_.context_enabled,
                                        "files": sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_")), "prefix": rt.STAGE_PREFIX}))
        ''', R2T_PHASE=phase, R2T_SELECTOR="fixed", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0",
            R2T_OVERRIDES=json.dumps({"reward.trajectory_decoder_coef": 0.5, "reward.trajectory_decoder_prob": 1.0}), **env, **V3)

    def test_the_arm_trains_with_sampled_depths_and_deep_supervision_and_writes_only_its_own_files(self):
        r = self.run_phase("trm2_text")
        d = self.json_of(r)
        seen = d["seen"]
        self.assertGreater(len(seen["depths"]), 0)
        self.assertTrue(all(2 <= k <= 6 for k in seen["depths"]), seen["depths"])            # the depths of R2T_TRM_DEPTH, never outside
        self.assertGreater(len(set(seen["depths"])), 1, "the depth should vary from row to row")
        self.assertGreater(seen["ds"], 0)
        self.assertTrue(all(isinstance(n, int) and 2 <= n <= 6 for n in seen["ds_lens"]), seen["ds_lens"])   # one state kept per step run
        self.assertFalse(d["trm_unchanged"])                                                  # the block is trained ...
        self.assertTrue(d["act_unchanged"])                                                   # ... and the halting head is not in the path at all
        self.assertTrue(d["keep"])
        self.assertEqual(d["prefix"], "reasoning_trm2_text")
        self.assertTrue(any(f.startswith("reasoning_trm2_text_expert_registry_") for f in d["files"]), d["files"])
        self.assertFalse(any(f.startswith("reasoning_trm_text_") for f in d["files"]), d["files"])  # arm A's files are never written by this phase
        self.assertIn("RECURSION v2", r.stdout)
        self.assertIn("[reasoning] recursion v2", r.stdout)
        self.assertIn("deep supervision weight 0.5", r.stdout)

    def test_deep_supervision_can_be_switched_off(self):
        r = self.run_phase("trm2_text", R2T_TRM_DEEP_SUP="0")
        d = self.json_of(r)
        self.assertEqual(d["seen"]["ds"], 0)
        self.assertFalse(d["keep"])
        self.assertGreater(len(d["seen"]["depths"]), 0)                                      # the recursion itself is still on
        self.assertIn("deep supervision off", r.stdout)

    def test_arm_a_is_untouched_no_recursion_no_deep_supervision(self):
        r = self.run_phase("trm_text")
        d = self.json_of(r)
        self.assertEqual(d["seen"]["ds"], 0)
        self.assertTrue(all(k is None for k in d["seen"]["depths"]), d["seen"]["depths"])    # the ACT loop never sets a depth
        self.assertTrue(d["act_unchanged"] is False)                                          # in arm A the halting head IS trained
        self.assertNotIn("RECURSION v2", r.stdout)

    def test_the_two_arms_are_a_matched_comparison_same_hyperparameters_same_rows(self):
        import re
        fps = []
        for phase in ("trm_text", "trm2_text", "trm3_text", "trm3p_text"):
            r = self.run_phase(phase)
            m = re.search(r"FINGERPRINT phase \w+ \| hyperparameters ([0-9a-f]{12}) .* \| epochs (\d+) \| train rows (\d+) \(first 2000 inputs ([0-9a-f]{12})\) \| val rows (\d+)", r.stdout)
            self.assertIsNotNone(m, r.stdout[-1500:])
            fps.append(m.groups())
        self.assertEqual(fps[0], fps[1])


    def test_the_context_arms_are_the_same_rows_with_the_block_reading_the_question_tokens(self):
        r = self.run_child('''
            out = {}
            for ph in ("trm_text", "trm2_text", "trm3_text", "trm3p_text"):
                m = rt.build_model("cpu", 64, False, phase=ph)
                e = m.expert_registry.get_expert("reasoning")
                out[ph] = [e.depth_mode, e.context_enabled, e.require_context, list(e.train_depth) if e.train_depth else None, e.eval_depth, e.max_steps, sorted(k for k in e.state_dict() if k.startswith("ctx_"))]
            out["prefix"] = [rt.phase_prefix("trm3_text"), rt.phase_prefix("trm3p_text")]
            out["arms"] = {a: dict(c) for a, c in rt.ARM_SETTINGS.items()}
            print("JSON:" + json.dumps(out, default=list))
        ''', R2T_PHASE="trm_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        ctx_keys = ["ctx_norm.bias", "ctx_norm.weight", "ctx_proj.bias", "ctx_proj.weight", "ctx_type"]
        self.assertEqual(d["trm_text"], ["act", False, False, None, None, 4, []])
        self.assertEqual(d["trm2_text"], ["fixed", False, False, [2, 6], 4, 6, []])
        self.assertEqual(d["trm3_text"], ["fixed", True, True, [2, 6], 4, 6, ctx_keys])
        self.assertEqual(d["trm3p_text"], ["fixed", True, True, [1, 1], 1, 1, ctx_keys])
        self.assertEqual(d["prefix"], ["reasoning_trm3_text", "reasoning_trm3p_text"])
        self.assertEqual(set(d["arms"]), {"trm2", "trm3", "trm3p", "cot", "cot_rl"})

    def test_trm3_trains_with_the_question_tokens_as_context_and_the_decoder_never_sees_them(self):
        r = self.run_phase("trm3_text")
        d = self.json_of(r)
        seen = d["seen"]
        self.assertTrue(seen["ctx_in"] and all(seen["ctx_in"]), "every row of the arm reaches the block with the question's tokens")
        self.assertTrue(all(n >= 1 for n in seen["ctx_len"]))
        self.assertFalse(any(seen["ctx_out"]), "the refined state handed to the decoder must carry neither the context nor a token memory: the decoder stays the control's")
        self.assertTrue(d["context_enabled"])
        self.assertEqual(sorted(d["ctx_params"]), ["ctx_norm.bias", "ctx_norm.weight", "ctx_proj.bias", "ctx_proj.weight", "ctx_type"])
        self.assertTrue(d["ctx_trained"])                                                       # the context path is trained ...
        self.assertTrue(d["saved_has_ctx"])                                                     # ... and saved with the block
        self.assertGreater(seen["ds"], 0)                                                       # deep supervision as in trm2
        self.assertTrue(all(2 <= k <= 6 for k in seen["depths"]))
        self.assertIn("CONTEXT TOKENS", r.stdout)
        self.assertIn("the block ALSO reads the question's token-level features", r.stdout)
        self.assertFalse(any(f.startswith("reasoning_trm2_text_") or f.startswith("reasoning_trm_text_") for f in d["files"]), d["files"])

    def test_trm3p_runs_one_step_and_has_nothing_to_supervise_between_steps(self):
        r = self.run_phase("trm3p_text")
        d = self.json_of(r)
        self.assertTrue(d["seen"]["depths"] and all(k == 1 for k in d["seen"]["depths"]), d["seen"]["depths"])
        self.assertTrue(all(n == 1 for n in d["seen"]["ds_lens"]), d["seen"]["ds_lens"])      # one state kept, so the deep-supervision term is empty
        self.assertTrue(all(d["seen"]["ctx_in"]))
        self.assertIn("drawn uniformly from 1..1", r.stdout)
        self.assertIn("1 in validation", r.stdout)


class TestRlText(Child):
    def test_rl_text_builds_and_reads_only_the_text_sets(self):
        r = self.run_child('''
            env = fake_env()
            rt.ensure_v2_ready("rl_text")
            rows = R.load_phase_rows(env, "rl_text", "train")
            print("JSON:" + json.dumps({"done": R.folder_done(env, "rl_text"), "n": len(rows), "images": sum(1 for x in rows if x.get("image") is not None),
                                         "sources": sorted({x["source"] for x in rows})}))
        ''', R2T_PHASE="rl_text", R2T_ARCH="trm", **V3)
        d = self.json_of(r)
        self.assertTrue(d["done"])
        self.assertGreater(d["n"], 0)
        self.assertEqual(d["images"], 0)
        self.assertTrue(set(d["sources"]) <= {"deepscaler", "openr1", "eurus", "bigmath"})


    def test_rl_text_trains_on_text_and_replayed_ocr_rows_and_writes_its_own_files(self):
        """The text-only RL phase (the student model's): its weights are reasoning_rl_text_*, never the old reasoning_rl_* names, so the image RL phase cannot overwrite them."""
        r = self.run_child('''
            env = fake_env()
            rt.ensure_v2_ready("trm_text"); rt.ensure_v2_ready("ocr_reason")
            small_model()
            rt.HYPERPARAMS["rl"].update({"iters": 2, "batch_size": 2})
            holder = {}
            orig_build = rt.build_model
            def build(*a, **k):
                m = orig_build(*a, **k)
                holder["vae"] = m.expert_registry.get_expert("reasoning").vae
                return m
            rt.build_model = build
            rt.reasoning_rl("cpu")
            files = sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_rl"))
            print("JSON:" + json.dumps({"files": files[:3], "own": all(f.startswith("reasoning_rl_text_") or f.endswith(".json") for f in files), "n": len(files),
                                        "marker": os.path.isfile(os.path.join(rt.WEIGHTS_DIR, "reasoning_rl_text_text_escape.json")), "vae_after_build": holder["vae"] is not None}))
        ''', R2T_PHASE="rl_text", R2T_ARCH="trm", R2T_COLD_START="1", **V3)
        d = self.json_of(r)
        self.assertGreater(d["n"], 0)
        self.assertTrue(d["own"], d)
        self.assertTrue(all(f.startswith("reasoning_rl_text_") for f in d["files"]), d)
        self.assertRegex(r.stdout, r"\[reasoning\] mix v3")

    def test_the_trm_arm_gets_no_vae_in_the_rl_phase_and_the_guided_arm_keeps_its_own(self):
        # found reading reasoning_rl for its first run: it attached a randomly initialised VAE to any block without one, perturbing the pretrained TRM before RL began
        r = self.run_child('''
            env = fake_env()
            rt.ensure_v2_ready("trm_text"); rt.ensure_v2_ready("ocr_reason")
            small_model()
            rt.HYPERPARAMS["rl"].update({"iters": 1, "batch_size": 2})
            rt.reasoning_rl("cpu")
            m = rt.build_model("cpu", 64, False)
            print("JSON:" + json.dumps({"vae_cfg": rt.PHASE_CFG["vae"], "vae_in_model": m.expert_registry.get_expert("reasoning").vae is not None}))
        ''', R2T_PHASE="rl_text", R2T_ARCH="trm", R2T_COLD_START="1", **V3)
        d = self.json_of(r)
        self.assertEqual((d["vae_cfg"], d["vae_in_model"]), (False, False))

    def test_text_only_rl_can_start_from_the_text_arm_without_the_ocr_path(self):
        r = self.run_child('''
            print("JSON:" + json.dumps({"from": rt.RL_TEXT_FROM, "pred": rt.PHASES["rl_text"]["predecessor"], "replay": list(rt.PHASES["rl_text"]["replay"]),
                                        "mods": sorted(rt.phase_modalities("rl_text")), "ocr_reason_mods": sorted(rt.phase_modalities("ocr_reason")), "ocr_reason_pred": rt.PHASES["ocr_reason"]["predecessor"]}))
        ''', R2T_PHASE="rl_text", R2T_ARCH="trm", R2T_RL_TEXT_FROM="arm", **V3)
        d = self.json_of(r)
        self.assertEqual((d["from"], d["pred"], d["replay"], d["mods"]), ("arm", "trm_text", ["trm_text"], ["text"]))      # text rows only, no OCR encoder
        self.assertEqual((d["ocr_reason_pred"], d["ocr_reason_mods"]), ("trm_text", ["ocr", "text"]))                   # the OCR-reasoning phase is untouched
        r = self.run_child('''
            print("JSON:" + json.dumps({"from": rt.RL_TEXT_FROM, "pred": rt.PHASES["rl_text"]["predecessor"], "mods": sorted(rt.phase_modalities("rl_text"))}))
        ''', R2T_PHASE="rl_text", R2T_ARCH="trm", **V3)
        self.assertEqual(self.json_of(r), {"from": "ocr_reason", "pred": "ocr_reason", "mods": ["ocr", "text"]})              # the default is the chain of Round 10, unchanged

    def test_text_only_rl_from_the_arm_trains_without_any_ocr_data_and_writes_its_own_files(self):
        r = self.run_child('''
            env = fake_env()
            rt.ensure_v2_ready("trm_text"); rt.ensure_v2_ready("rl_text")         # no ocr_reason data is built at all
            small_model()
            rt.HYPERPARAMS["rl"].update({"iters": 2, "batch_size": 2})
            rows, n_own, n_replay = rt.phase_train_rows()
            rt.reasoning_rl("cpu")
            files = sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_rl"))
            print("JSON:" + json.dumps({"images": sum(1 for x in rows if x.get("image") is not None), "n_own": n_own, "n_replay": n_replay, "n": len(files),
                                        "own": all(f.startswith("reasoning_rl_text_") or f.endswith(".json") for f in files)}))
        ''', R2T_PHASE="rl_text", R2T_ARCH="trm", R2T_RL_TEXT_FROM="arm", R2T_COLD_START="1", **V3)
        d = self.json_of(r)
        self.assertEqual(d["images"], 0)
        self.assertGreater(d["n_replay"], 0)                                 # text replay from trm_text is still there
        self.assertGreater(d["n"], 0)
        self.assertTrue(d["own"], d)


if __name__ == "__main__":
    unittest.main()
