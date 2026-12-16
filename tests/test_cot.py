"""
The readable, steerable chain of thought (phase cot_text; Logs/REASONING_COT_DESIGN.md, CHANGELOG_reasoning_to_text.md Round 19): the block's guide path and step hook, the thought targets and
the per-step loss, the phase table and its gate, a real train() run on a tiny model, and cot_trace / eval_cot / smoke_cot on the weights it wrote. Child processes and fake data as in
test_reasoning_v3.py.
"""
import json
import os
import re
import unittest

import torch

from test_reasoning_v2 import Child, ROOT, tearDownModule  # noqa: F401  (tearDownModule: the tripwire on the project's real state)

from models.Experts.Reasoning import createReasoningExpert

V3 = {"R2T_MIX": "v3"}
SMALL = dict(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)


def block(depth=4, context=False, guide=True):
    torch.manual_seed(0)
    b = createReasoningExpert(num_steps=4, d_model=64)
    b.configure_recursion((depth, depth), depth)
    if context:
        b.configure_context(require=False)
    if guide:
        b.configure_guidance()
    b.eval()
    return b


def step_states(b, state, guides=None):
    b.keep_step_states = True
    if guides is not None:
        b.set_step_guides(guides)
    with torch.no_grad():
        _, out = b(state)
    return list(b.last_step_states), out


class TestBlock(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.state = torch.randn(1, 5, 64)
        self.guide = torch.randn(1, 3, 64)

    def test_the_guide_path_is_off_by_default_and_leaves_the_state_dict_of_other_arms_unchanged(self):
        plain = createReasoningExpert(num_steps=4, d_model=64)
        keys = set(plain.state_dict())
        self.assertFalse(any(k.startswith("guide") for k in keys))
        plain.configure_guidance()
        self.assertTrue({"guide_type", "guide_proj.weight", "guide_norm.weight"} <= set(plain.state_dict()))
        plain.disable_guidance()
        self.assertEqual(set(plain.state_dict()), keys)

    def test_the_guide_parameters_follow_the_blocks_device_and_dtype(self):
        b = createReasoningExpert(num_steps=4, d_model=64).to("meta")           # stands in for a GPU: a CPU parameter here is the defect that killed job 4938228
        b.configure_guidance()
        self.assertEqual({p.device.type for n, p in b.named_parameters() if n.startswith("guide")}, {"meta"})
        d = createReasoningExpert(num_steps=4, d_model=64).double()
        d.configure_guidance()
        self.assertEqual(d.guide_proj.weight.dtype, torch.float64)

    def test_a_guide_changes_its_step_and_the_later_ones_only_and_lasts_one_call(self):
        b = block()
        plain, out = step_states(b, self.state)
        guided, out_g = step_states(b, self.state, [None, self.guide, None, None])
        self.assertTrue(torch.allclose(plain[0], guided[0]))                       # step 1 is before the guide
        for k in (1, 2, 3):
            self.assertFalse(torch.allclose(plain[k], guided[k]), k)               # step 2 takes the guide, and what follows is computed from it
        again, out_again = step_states(b, self.state)
        self.assertTrue(torch.allclose(out_again, out), "a guide must not stay for the next call")

    def test_the_step_hook_sees_every_step_and_what_it_returns_is_what_follows(self):
        b = block()
        plain, out = step_states(b, self.state)
        seen = []
        b.set_step_hook(lambda k, h: (seen.append(k), h * 0 if k == 2 else h)[1])
        hooked, out_h = step_states(b, self.state)
        b.set_step_hook(None)
        self.assertEqual(seen, [1, 2, 3, 4])
        self.assertTrue(torch.allclose(plain[0], hooked[0]))
        self.assertEqual(float(hooked[1].abs().sum()), 0.0)
        self.assertFalse(torch.allclose(out, out_h))

    def test_guides_and_hooks_need_the_guide_path_and_the_fixed_loop(self):
        b = block(guide=False)
        with self.assertRaisesRegex(RuntimeError, "configure_guidance"):
            b.set_step_guides([self.guide])
        act = createReasoningExpert(num_steps=4, d_model=64)
        act.set_step_hook(lambda k, h: h)
        with self.assertRaisesRegex(NotImplementedError, "fixed-depth"):
            act(self.state)


class TestTargetsAndPhases(Child):
    def test_headlines_are_first_sentences_cut_at_boundaries_without_an_end_token(self):
        r = self.run_child('''
            sp = rt.SpmCodec(max_len=64).sp
            short_ids, short_done = rt.headline("Add the miles. Then divide by the speed.", 48, sp)
            long = "First " + " and ".join(["we add another long number to the running total"] * 30) + "."
            cut_ids, cut_done = rt.headline(long, 16, sp)
            row = {"trajectory": "He rides 200 miles on weekdays. He adds 200 at the weekend. That is 400 miles. At 25 mph it takes 16 hours.", "traj_answer": "16", "source": "gsm8k"}
            three = rt.thought_targets(row, 3, sp, 48)
            one = rt.thought_targets({"trajectory": "Only one sentence here.", "source": "gsm8k"}, 3, sp, 48)
            print("JSON:" + json.dumps({"short": [sp.decode_ids(short_ids), short_done], "cut": [len(cut_ids), cut_done], "three": [t[2] for t in three], "one": [t[2] for t in one],
                                        "none": rt.thought_targets({"source": "gsm8k"}, 3, sp, 48)}))
        ''', R2T_PHASE="cot_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        self.assertEqual(d["short"], ["Add the miles.", True])
        self.assertLessEqual(d["cut"][0], 14)
        self.assertFalse(d["cut"][1])                                                  # a cut headline carries no end token
        self.assertEqual(len(d["three"]), 3)
        self.assertEqual(len(set(d["three"])), 3)
        self.assertTrue(d["three"][0].startswith("He rides"))
        self.assertEqual(d["one"], ["Only one sentence here."] * 3)                     # nothing new to think: the last headline repeats
        self.assertEqual(d["none"], [])

    def test_thought_k_is_read_from_the_state_after_step_k_and_the_answer_step_is_never_guided(self):
        r = self.run_child("""
            import random, torch
            seen = []
            def fake(expert, state, tgt):
                seen.append((int(state[0, 0, 0]), tgt[0].tolist()))
                return torch.zeros(1, tgt.size(1), 16), None
            rt.teacher_forced_forward = fake
            states = [torch.full((1, 1, 4), float(k)) for k in (1, 2, 3, 4)]
            thoughts = [([5], True, "a"), ([6], False, "b"), ([7], True, "c")]
            rt.thought_loss(None, states, thoughts, states[-1], "cpu")
            errors = []
            for bad in (states[:3], None):
                try:
                    rt.thought_loss(None, bad, thoughts, states[-1], "cpu"); errors.append("accepted")
                except RuntimeError:
                    errors.append("refused")
            rt.guide_features = lambda model, text: text
            rng = random.Random(0)
            guides = [rt.training_guides(None, thoughts, rng) for _ in range(200)]
            some = [g for g in guides if g]
            print("JSON:" + json.dumps({"seen": seen, "bos": rt.BOS_ID, "eos": rt.EOS_ID, "errors": errors, "rows": len(some), "lengths": sorted({len(g) for g in some}),
                                        "last": sorted({str(g[-1]) for g in some}), "own": all(g[k] in (None, thoughts[k][2]) for g in some for k in range(3))}))
        """, R2T_PHASE="cot_text", R2T_COT_GUIDE_PROB="1.0", **V3)
        d = self.json_of(r)
        bos, eos = d["bos"], d["eos"]
        # step k writes thought k; the target of a cut headline ([6]) has no end-of-sentence token, and the decoder input is the target without its last id
        self.assertEqual(d["seen"], [[1, [bos, 5]], [2, [bos]], [3, [bos, 7]]])
        self.assertEqual(d["errors"], ["refused", "refused"])
        self.assertEqual((d["rows"], d["lengths"], d["last"]), (200, [4], ["None"]))
        self.assertTrue(d["own"], "a training guide is the step's own headline, never another's")

    def test_a_counter_guide_is_another_rows_headline_and_the_guided_step_is_trained_to_say_it(self):
        r = self.run_child("""
            import random, torch
            sp = rt.SpmCodec(max_len=64).sp
            rows = [{"trajectory": "Own step.", "source": "gsm8k"}, {"trajectory": "Another step.", "source": "gsm8k"}, {"source": "gsm8k"}]
            rng = random.Random(0)
            got = [rt.counter_guide(rows, rng, "Own step.", sp) for _ in range(50)]     # three rows: a few draws can come back empty, which is allowed
            drawn = sorted({g[2] for g in got if g})
            nothing = rt.counter_guide([rows[0], rows[2]], rng, "Own step.", sp)
            seen = []
            class Block:
                keep_step_states, last_step_states, guides = False, None, None
                def set_step_guides(self, g):
                    self.guides = g
            class Experts:
                def get_expert(self, name):
                    return block
            class Model:
                expert_registry = Experts()
            block = Block()
            def apply(b, state):
                b.last_step_states = ["after1", "after2", "after3", "after4"]
                return state
            def score(expert, h, target, memory, device, label_smoothing=0.0):
                seen.append([block.guides, h, target[2], block.keep_step_states])
                return torch.tensor(1.0)
            rt._apply_reasoning, rt.headline_loss, rt.guide_features = apply, score, (lambda model, text: "features of " + text)
            thoughts = [([1], True, "Own step.")] * 3
            for _ in range(40):
                rt.counter_guide_loss(Model(), None, "routed", thoughts, rows, rng, sp, "cpu")
            empty = rt.counter_guide_loss(Model(), None, "routed", thoughts, [rows[2]], rng, sp, "cpu")
            print("JSON:" + json.dumps({"drawn": drawn, "nothing": nothing, "seen": seen, "empty": empty}))
        """, R2T_PHASE="cot_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        self.assertEqual((d["drawn"], d["nothing"], d["empty"]), (["Another step."], None, None))     # never the row's own sentence; nothing to draw, no pass
        steps = set()
        for guides, state, target, kept in d["seen"]:
            k = len(guides)
            steps.add(k)
            self.assertEqual(guides, [None] * (k - 1) + ["features of Another step."])
            self.assertEqual((state, target, kept), (f"after{k}", "Another step.", True))             # the guided step is the one scored, on the injected sentence
        self.assertEqual(steps, {1, 2, 3})                                                              # thought steps only, never the answer step

    def test_every_encoder_stays_frozen_when_the_model_is_put_in_training_mode(self):
        r = self.run_child("""
            import torch
            from models.Encoders.OCREncoder import createOCREncoder
            from models.Encoders.TextEncoder import createTextEnc
            from models.Encoders.VisionEncoder import createVisionEncoder
            state = lambda mod: [any(x.training for x in mod.modules()), sum(p.requires_grad for p in mod.parameters())]
            out = {"model": {}, "kinds": {}}
            for selector in ("fixed", "learned"):
                rt.SELECTOR = selector
                m = rt.build_model("cpu", 64, False, phase="cot_text")
                m.train()                                                             # what every training loop does
                found = {n: state(mod) for n, mod in m.named_modules(remove_duplicate=False) if type(mod).__name__ in ("TextEncoder", "VisionEncoder", "OCREncoder")}
                text = m.encoder_registry.get_encoder("text")
                with torch.no_grad():
                    out["model"][selector] = {"found": found, "training": m.training, "same_output": bool(torch.equal(text("one two three"), text("one two three")))}
            for name, make in (("text", createTextEnc), ("vision", createVisionEncoder), ("ocr", createOCREncoder)):      # the wrapper the later phases use
                holder = torch.nn.ModuleDict({name: rt._frozen(make(dim=64), False, "cpu")})
                holder.train()
                out["kinds"][name] = state(holder[name].encoder)      # the wrapper itself follows the model; the encoder inside it must not
            print("JSON:" + json.dumps(out))
        """, R2T_PHASE="cot_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        for selector, got in d["model"].items():
            self.assertEqual((got["training"], got["same_output"]), (True, True), selector)
            kinds = {name.split(".")[2] for name in got["found"]}
            self.assertEqual(kinds, {"text", "vision"}, got["found"])                   # the unused vision encoder is in the text phases too
            self.assertEqual(set(map(tuple, got["found"].values())), {(False, 0)}, got["found"])
        self.assertEqual(d["kinds"], {"text": [False, 0], "vision": [False, 0], "ocr": [False, 0]})

    def test_the_step_guard_refuses_a_non_finite_update_and_stops_after_too_many_in_a_row(self):
        r = self.run_child("""
            import torch
            p, q = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2))      # q never gets a gradient
            guard = rt.StepGuard(limit=3)
            said = []
            for grad in ([1.0, 2.0, 3.0], [1.0, float("nan"), 0.0], [float("inf"), 0.0, 0.0], [0.0, 0.0, 0.0], [float("nan")] * 3, [float("nan")] * 3, [float("nan")] * 3):
                p.grad = torch.tensor(grad)
                try:
                    said.append(guard.ok([p, q], "here", report=False))
                except RuntimeError:
                    said.append("stopped")
            print("JSON:" + json.dumps({"said": said, "skipped": guard.skipped}))
        """, R2T_PHASE="cot_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        self.assertEqual(d["said"], [True, False, False, True, False, False, "stopped"])      # a good step resets the count
        self.assertEqual(d["skipped"], 5)

    def test_the_fit_test_trains_with_the_same_chain_of_thought_settings_as_the_arm(self):
        read = lambda name: open(os.path.join(ROOT, name)).read()
        smoke, arms = read("smoke_cot.sh"), read("reasoning_text_arms.sh")
        arm = arms[arms.index("    cot)"):]
        arm = arm[:arm.index(";;")]
        pairs = lambda text: dict(re.findall(r'(R2T_COT_[A-Z_]+)="\$\{\1:-([^}]*)\}"', text))
        in_arm, in_smoke = pairs(arm), pairs(smoke)
        self.assertIn("R2T_COT_COUNTER_PROB", in_arm)
        self.assertTrue(set(in_smoke) <= set(in_arm))
        self.assertEqual({k: in_arm[k] for k in in_smoke}, in_smoke)
        for k in ("R2T_COT_STEPS", "R2T_COT_THOUGHT_TOKENS", "R2T_COT_COUNTER_PROB"):
            self.assertIn(k, in_smoke)
        overrides = lambda text: re.findall(r"R2T_OVERRIDES='([^']*)'", text)
        self.assertEqual(overrides(smoke), overrides(arm))
        self.assertEqual(len(overrides(arm)), 1)

    def test_the_gate_readings_pass_a_readable_steerable_trace_and_fail_each_defect(self):
        r = self.run_child("""
            import eval_cot, eval_reasoning_text as E
            a = ["add the two apples", "then double the total", "so subtract the pears"]
            b = ["find the speed first", "next convert into hours", "finally round it down"]
            def row(plain, guided, answer_guided="9"):
                return {"targets": a, "other": b, "plain": {"thoughts": plain, "answer": "4"}, "own_guided": {"thoughts": plain, "answer": "4"},
                        "other_guided": {"thoughts": [guided] + plain[1:], "answer": answer_guided}, "nudged": None}
            good = {"cot": 0.50, "dec": 0.50}
            cases = {"good": ([row(a, b[0])] * 20, good),
                     "unrelated": ([row(b, b[0])] * 20, good),                        # thoughts about another problem
                     "repeats": ([row([a[0]] * 3, b[0])] * 20, good),                 # every step says the same
                     "less_accurate": ([row(a, b[0])] * 20, {"cot": 0.45, "dec": 0.50}),
                     "deaf": ([row(a, a[0])] * 20, good),                             # ignores the guide
                     "answer_unmoved": ([row(a, b[0], "4")] * 20, good)}
            print("JSON:" + json.dumps({k: eval_cot.readings(rows, acc, E.bootstrap_ci)[1] for k, (rows, acc) in cases.items()}))
        """, R2T_PHASE="cot_text", **V3)
        d = self.json_of(r)
        names = ["C1_about_this_problem", "C2_steps_differ", "C3_accuracy_kept", "C4_can_be_steered", "C5_steering_reaches_the_answer"]
        failed = {k: [n for n in names if not v[n]] for k, v in d.items()}
        self.assertEqual(failed["good"], [])
        self.assertIn("C1_about_this_problem", failed["unrelated"])
        self.assertIn("C2_steps_differ", failed["repeats"])
        self.assertEqual(failed["less_accurate"], ["C3_accuracy_kept"])
        self.assertEqual(failed["deaf"], ["C4_can_be_steered"])
        self.assertEqual(failed["answer_unmoved"], ["C5_steering_reaches_the_answer"])

    def test_the_phase_runs_the_fixed_loop_with_context_and_guides_and_later_phases_inherit_it(self):
        r = self.run_child('''
            c = rt.PHASES["cot_text"]
            m = rt.build_model("cpu", 64, False, phase="cot_text")
            e = m.expert_registry.get_expert("reasoning")
            rl = rt.r2t_data.reasoning_phases("v3", "cot", "arm")["rl_text"]
            old = rt.r2t_data.reasoning_phases("v3", "trm", "arm")["rl_text"]
            print("JSON:" + json.dumps({"phase": [c["recursion"], c["context"], c["readout"], c["predecessor"], c["vae"]], "prefix": rt.phase_prefix("cot_text"),
                                        "block": [e.depth_mode, list(e.train_depth), e.eval_depth, e.context_enabled, e.guidance_enabled],
                                        "rl": [rl["predecessor"], rl["recursion"], rl["context"], rl["readout"], list(rl["replay"])],
                                        "old_rl": [old["predecessor"], old["recursion"], old["readout"], list(old["replay"])]}))
        ''', R2T_PHASE="cot_text", R2T_SELECTOR="fixed", **V3)
        d = self.json_of(r)
        self.assertEqual(d["phase"], ["v2", "tokens", True, None, False])
        self.assertEqual(d["prefix"], "reasoning_cot_text")
        self.assertEqual(d["block"], ["fixed", [4, 4], 4, True, True])
        self.assertEqual(d["rl"], ["cot_text", "v2", "tokens", True, ["cot_text"]])
        self.assertEqual(d["old_rl"], ["trm_text", None, False, ["trm_text"]])          # the other architectures are unchanged

    def test_the_steps_come_from_the_environment_and_nonsense_is_refused(self):
        r = self.run_child('print("JSON:" + json.dumps([rt.COT_STEPS, list(rt.cot_depth()[0]), rt.COT_THOUGHT_TOKENS]))', R2T_PHASE="cot_text", R2T_COT_STEPS="3",
                           R2T_COT_THOUGHT_TOKENS="24", **V3)
        self.assertEqual(self.json_of(r), [3, [3, 3], 24])
        for bad in ({"R2T_COT_STEPS": "1"}, {"R2T_COT_GUIDE_PROB": "2"}, {"R2T_COT_THOUGHT_COEF": "-1"}, {"R2T_COT_THOUGHT_TOKENS": "x"}):
            r = self.run_child("print('x')", R2T_PHASE="cot_text", **bad, **V3)
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertIn("expected", r.stderr, bad)

    def test_a_phase_built_on_the_arm_requires_its_own_gate(self):
        r = self.run_child('''
            import torch
            rt.WEIGHTS_DIR and os.makedirs(rt.WEIGHTS_DIR, exist_ok=True)
            m = rt.build_model("cpu", 64, False, phase="cot_text")
            torch.save(m.expert_registry.state_dict(), os.path.join(rt.WEIGHTS_DIR, "reasoning_cot_text_expert_registry_best_epoch_0000_complete_valLoss1.0000.pt"))
            try:
                rt.build_model("cpu", 64, False, phase="rl_text")
                print("JSON:" + json.dumps("built"))
            except Exception as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_PHASE="rl_text", R2T_SELECTOR="fixed", R2T_ARCH="cot", R2T_RL_TEXT_FROM="arm", STAGE_GATE_DIR=os.path.join(self.tmp, "gates"), **V3)
        self.assertIn("cot_readout", self.json_of(r))


TRAIN = '''
import torch
env = fake_env(**%r)
small_model()
seen = {"guides": 0, "block_got_guides": 0, "depths": [], "thought_loss": 0, "traj": 0, "ds": 0}
orig_tg = rt.training_guides
def spy_tg(model, thoughts, rng):
    out = orig_tg(model, thoughts, rng)
    seen["guides"] += out is not None
    return out
rt.training_guides = spy_tg
orig_build = rt.build_model
def build(*a, **k):                                        # watch the block the run really uses (the class may be imported under another module name)
    m = orig_build(*a, **k)
    b = m.expert_registry.get_expert("reasoning")
    inner = b._forward_fixed
    def watched(*fa, **fk):
        seen["block_got_guides"] += b._step_guides is not None
        return inner(*fa, **fk)
    b._forward_fixed = watched
    return m
rt.build_model = build
orig_tl = rt.thought_loss
def spy_tl(*a, **k):
    seen["thought_loss"] += 1
    return orig_tl(*a, **k)
rt.thought_loss = spy_tl
seen.update(counter=0, counter_backward=0, guided_in_validation=0)
orig_cg = rt.counter_guide_loss
def spy_cg(*a, **k):
    out = orig_cg(*a, **k)
    if out is not None:
        seen["counter"] += 1
        out.register_hook(lambda g: seen.__setitem__("counter_backward", seen["counter_backward"] + 1))   # fires only if it is part of the loss
    return out
rt.counter_guide_loss = spy_cg
orig_vr = rt.validate_readout
def spy_vr(*a, **k):
    before = seen["block_got_guides"]
    out = orig_vr(*a, **k)
    seen["guided_in_validation"] += seen["block_got_guides"] - before
    return out
rt.validate_readout = spy_vr
seen.update(guard_calls=0, refused=0)
orig_ok = rt.StepGuard.ok
def spy_ok(self, params, where, report=True):          # the first update of the run is given a nan gradient
    params = list(params)
    seen["guard_calls"] += 1
    if seen["guard_calls"] == 1:
        next(p for p in params if p.grad is not None).grad.view(-1)[0] = float("nan")
    out = orig_ok(self, params, where, report)
    seen["refused"] += not out
    return out
rt.StepGuard.ok = spy_ok
orig_traj, orig_ds = rt.trajectory_decoder_loss, rt.deep_supervision_loss
rt.trajectory_decoder_loss = lambda *a, **k: (seen.__setitem__("traj", seen["traj"] + 1), orig_traj(*a, **k))[1]
rt.deep_supervision_loss = lambda *a, **k: (seen.__setitem__("ds", seen["ds"] + 1), orig_ds(*a, **k))[1]
rt.ensure_dataset_ready()
rt.train("cpu", vae_enabled=False)
files = sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_"))
def finite(x):
    if torch.is_tensor(x):
        return bool(torch.isfinite(x).all()) if x.is_floating_point() else True
    if isinstance(x, dict):
        return all(finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(finite(v) for v in x)
    return True
seen["finite_weights"] = all(finite(torch.load(os.path.join(rt.WEIGHTS_DIR, f), map_location="cpu", weights_only=False)) for f in files if f.endswith(".pt"))
print("JSON:" + json.dumps({"seen": seen, "files": files, "n_traj_rows": sum(bool(r.get("trajectory")) for r in rt.load_rows(rt.TRAIN_DIR))}))
''' % SMALL


class TestTrainTraceAndEvaluate(Child):
    ENV = dict(R2T_SELECTOR="fixed", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0", R2T_COT_GUIDE_PROB="1.0", R2T_COT_COUNTER_PROB="1.0")

    def train_arm(self):
        r = self.run_child(TRAIN, R2T_PHASE="cot_text", R2T_OVERRIDES=json.dumps({"reward.trajectory_decoder_coef": 0.5, "reward.trajectory_decoder_prob": 1.0}), **self.ENV, **V3)
        return r, self.json_of(r)

    def test_the_arm_trains_every_step_toward_its_thought_and_writes_only_its_own_files(self):
        r, d = self.train_arm()
        seen = d["seen"]
        self.assertGreater(d["n_traj_rows"], 0, "the fake data has no worked solutions: the test would be empty")
        self.assertGreater(seen["thought_loss"], 0)
        self.assertGreater(seen["guides"], 0)                                    # R2T_COT_GUIDE_PROB=1: rows are guided ...
        self.assertEqual(seen["counter"], seen["guides"], seen)                     # R2T_COT_COUNTER_PROB=1: every such row also gets the counter-guided pass ...
        self.assertEqual(seen["counter_backward"], seen["counter"], seen)           # ... and its loss is backpropagated
        # each guided row's forward received its guides, the counter pass and the steering reading of validation theirs; no other call (self-correction) did
        self.assertGreater(seen["guided_in_validation"], 0, seen)
        self.assertEqual(seen["block_got_guides"], seen["guides"] + seen["counter"] + seen["guided_in_validation"], seen)
        self.assertEqual((seen["traj"], seen["ds"]), (0, 0))                       # neither the whole-solution term (even when asked for) nor deep supervision on the answer
        self.assertIn("CHAIN OF THOUGHT", r.stdout)
        self.assertIn("thought_ce=", r.stdout)
        self.assertIn("readout rouge own=", r.stdout)
        self.assertIn("guide_followed=", r.stdout)
        self.assertEqual(seen["refused"], 1, seen)                                  # the poisoned update was refused ...
        self.assertTrue(seen["finite_weights"], "... and not applied: every saved tensor is finite")
        self.assertIn("SKIPPED the optimizer step", r.stdout)
        self.assertIn("[trace]", r.stdout)
        self.assertTrue(all(f.startswith("reasoning_cot_text_") for f in d["files"]), d["files"])
        self.assertTrue(any("_best_" in f for f in d["files"]))

    def test_trace_evaluation_gate_and_smoke_on_the_trained_weights(self):
        self.train_arm()
        r = self.run_child('''
            import shutil, glob, torch
            env = fake_env(**%r)
            small_model()
            for f in glob.glob(os.path.join(rt.WEIGHTS_DIR, "reasoning_cot_text_*")):      # the control `dec` of the accuracy reading: the same files under its name
                shutil.copy(f, f.replace("reasoning_cot_text_", "reasoning_dec_text_"))
            import cot_trace, eval_cot, smoke_cot
            m = cot_trace.load_cot_model("cpu", "best", 64)
            plain = cot_trace.trace(m, "What is two plus two?")
            guided = cot_trace.trace(m, "What is two plus two?", guides={1: "Add the numbers."}, nudges={2: "The total is four."})
            errors = []
            for bad in ({"guides": {4: "x"}}, {"nudges": {0: "x"}}):
                try:
                    cot_trace.trace(m, "q", **bad); errors.append("accepted")
                except ValueError as e:
                    errors.append("refused")
            # the nudge really moves the state toward the text: the decoder's loss for it falls
            block, expert = m.expert_registry.get_expert("reasoning"), m.expert_registry.get_expert("text_output")
            sp = rt.SpmCodec(max_len=32).sp
            ids = sp.encode_as_ids("The total is four.")
            h = torch.randn(1, 4, 64)
            tgt = torch.tensor([[rt.BOS_ID] + ids + [rt.EOS_ID]])
            ce = lambda z: float(torch.nn.functional.cross_entropy(rt.teacher_forced_forward(expert, z, tgt[:, :-1])[0].reshape(-1, 32000), tgt[:, 1:].reshape(-1)))
            with torch.no_grad():
                before = ce(h)
                after = ce(cot_trace.nudge_hook(rt, expert, {1: ids}, strength=0.1, iters=3)(1, h))
            out = os.path.join(rt.STATE_DIR, "eval_cot.json")
            eval_cot.run(eval_cot.parse_args(["--d-model", "64", "--device", "cpu", "--n-per-source", "3", "--readout-per-source", "2", "--out", out]))
            rec = json.load(open(os.path.join(os.environ["STAGE_GATE_DIR"], "cot_readout.json")))
            res = json.load(open(out))
            used = {"optimizer": 0, "koleo": 0, "counter": 0}
            def counting(name, key):
                real = getattr(rt, name)
                def spy(*a, **k):
                    used[key] += 1
                    return real(*a, **k)
                setattr(rt, name, spy)
            counting("_build_optimizer", "optimizer"); counting("koleo_loss", "koleo"); counting("counter_guide_loss", "counter")
            code = smoke_cot.run(smoke_cot.parse_args(["--d-model", "64", "--device", "cpu", "--fit-rows", "4", "--fit-steps", "2", "--fit-batch", "2"]))
            print("JSON:" + json.dumps({"used": used, "plain": plain, "guided": guided, "errors": errors, "nudge": [before, after], "record": [rec["passed"], sorted(rec["metrics"]), len(rec["subjects"])],
                                        "verdicts": res["verdicts"], "samples": len(res["samples"]), "smoke": code}))
        ''' % SMALL, R2T_PHASE="cot_text", STAGE_GATE_DIR=os.path.join(self.tmp, "gates"), **self.ENV, **V3)
        d = self.json_of(r)
        self.assertEqual((d["plain"]["steps"], len(d["plain"]["thoughts"]), d["plain"]["guided"]), (4, 3, []))
        self.assertEqual((d["guided"]["guided"], d["guided"]["nudged"]), ([1], [2]))
        self.assertEqual(d["errors"], ["refused", "refused"])                       # the answer step (4) and step 0 cannot be steered
        self.assertLess(d["nudge"][1], d["nudge"][0])
        self.assertFalse(d["record"][0])                                           # a model trained for a handful of steps must not pass the gate
        self.assertTrue({"c1_margin", "c2_distinct", "c3_difference", "c4_followed", "c5_causal", "nudge_followed"} <= set(d["record"][1]))
        self.assertEqual(d["record"][2], 1)                                        # the gate names the weights it judged
        self.assertEqual(set(d["verdicts"]), {"C1_about_this_problem", "C2_steps_differ", "C3_accuracy_kept", "C4_can_be_steered", "C5_steering_reaches_the_answer"})
        self.assertGreater(d["samples"], 0)
        out = r.stdout
        for line in ("[ok] the block runs a fixed loop", "[ok] every parameter is on the device", "[ok] gradients reach the guide path", "[ok] no frozen encoder", "fit results"):
            self.assertIn(line, out)
        self.assertEqual(d["smoke"], 1)                                             # two fit steps cannot learn thoughts: the smoke must say FAILED
        self.assertEqual((d["used"]["optimizer"], d["used"]["koleo"]), (1, 2))      # the arm's own optimizer; the anti-collapse term on each of the two fit steps
        self.assertGreaterEqual(d["used"]["counter"], 4)                            # counter-guides in the timed rows and the fit (probability 1 here)
        self.assertIn("FAILED:", out)


RL = dict(R2T_PHASE="rl_text", R2T_ARCH="cot", R2T_RL_TEXT_FROM="arm", R2T_SELECTOR="fixed")


class TestRlOnTheArm(Child):
    """Text-only RL on the trained arm, through the real entry points: the smoke test, reasoning_rl itself, then trace and evaluation on the weights RL wrote."""
    ENV = TestTrainTraceAndEvaluate.ENV

    def gates(self):
        return os.path.join(self.tmp, "gates")

    def train_arm(self):
        self.json_of(self.run_child(TRAIN, R2T_PHASE="cot_text", **self.ENV, **V3))

    def test_the_smoke_and_the_rl_stage_keep_the_readout_trained_and_the_result_can_be_traced_and_judged(self):
        self.train_arm()
        r = self.run_child('''
            import stage_gates, torch
            env = fake_env(**%r)
            rt.ensure_v2_ready("cot_text"); rt.ensure_v2_ready("rl_text")
            small_model()
            registry = rt.find_weights("reasoning_cot_text_expert_registry", "best")
            stage_gates.write_record("cot_readout", True, {}, {}, [registry])                 # as eval_cot.py would after a passing arm
            import smoke_rl_text as S
            code = S.main(["--device", "cpu", "--d-model", "64", "--iters", "2", "--batch", "2"])
            written_by_smoke = [f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_rl")]
            seen, calls = {}, []
            orig_build, orig_back = rt.build_model, rt.cot_readout_backward
            counter = {"calls": 0, "backward": 0}
            orig_cg = rt.counter_guide_loss
            def spy_cg(*a, **k):
                out = orig_cg(*a, **k)
                if out is not None:
                    counter["calls"] += 1
                    out.register_hook(lambda g: counter.__setitem__("backward", counter["backward"] + 1))
                return out
            rt.counter_guide_loss = spy_cg
            def build(*a, **k):
                m = orig_build(*a, **k)
                block = m.expert_registry.get_expert("reasoning")
                seen.update(model=m, guide=block.guide_proj.weight.detach().clone(), mode=block.depth_mode, steps=block.eval_depth)
                return m
            def back(*a, **k):
                calls.append(orig_back(*a, **k))
                return calls[-1]
            rt.build_model, rt.cot_readout_backward = build, back
            rt.HYPERPARAMS["rl"].update({"iters": 2, "batch_size": 2})
            rt.reasoning_rl("cpu")
            block = seen["model"].expert_registry.get_expert("reasoning")
            files = sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_rl"))
            print("JSON:" + json.dumps({"counter": counter, "code": code, "by_smoke": written_by_smoke, "calls": calls, "mode": seen["mode"], "steps": seen["steps"],
                                        "guide_trained": not torch.equal(seen["guide"], block.guide_proj.weight.detach()), "files": files}))
        ''' % SMALL, STAGE_GATE_DIR=self.gates(), R2T_COT_GUIDE_PROB="1.0", **RL, **V3)
        d = self.json_of(r)
        self.assertEqual((d["code"], d["by_smoke"]), (0, []), r.stdout[-3000:])
        self.assertIn("ALL CHECKS OK", r.stdout)
        for line in ("[ok] the block runs the form of the arm (the fixed loop of the chain of thought", "[ok] rows with worked solutions exist",
                     "[ok] the supervised answer + thought rows give a finite loss"):
            self.assertIn(line, r.stdout)
        self.assertEqual((d["mode"], d["steps"]), ("fixed", 4))
        self.assertEqual(len(d["calls"]), 2)                                     # one call per RL iteration ...
        self.assertTrue(all(c is not None and c > 0 for c in d["calls"]), d)
        self.assertTrue(d["guide_trained"], "the policy rows never use a guide: only the supervised rows can have moved the guide path")
        self.assertGreater(d["counter"]["calls"], 0, d)
        self.assertEqual(d["counter"]["backward"], d["counter"]["calls"], d)
        self.assertIn("RL with the chain of thought", r.stdout)
        self.assertTrue(d["files"] and all(f.startswith("reasoning_rl_text_") for f in d["files"]), d["files"])

        record = os.path.join(self.gates(), "cot_readout.json")
        before = open(record).read()
        r = self.run_child('''
            import glob, shutil
            env = fake_env(**%r)
            small_model()
            for f in glob.glob(os.path.join(rt.WEIGHTS_DIR, "reasoning_cot_text_*")):
                shutil.copy(f, f.replace("reasoning_cot_text_", "reasoning_dec_text_"))
            import cot_trace, eval_cot
            m = cot_trace.load_cot_model("cpu", "best", 64, after_rl=True)
            cot_trace.main(["--after-rl", "--d-model", "64", "--device", "cpu", "--question", "What is two plus two?", "--guide", "1=Add the numbers."])
            os.chdir(TMP)                                                  # the default output path is relative: keep it out of the project
            args = eval_cot.parse_args(["--after-rl", "--d-model", "64", "--device", "cpu", "--n-per-source", "2", "--readout-per-source", "2", "--no-nudge"])
            eval_cot.run(args)
            res = json.load(open(args.out))
            print("JSON:" + json.dumps({"out": args.out, "no_gate": args.no_gate, "arm": res["arm"], "weights": res["weights"]}))
        ''' % SMALL, R2T_PHASE="cot_text", STAGE_GATE_DIR=self.gates(), **self.ENV, **V3)
        d = self.json_of(r)
        self.assertEqual((d["out"], d["no_gate"], d["arm"]), ("Logs/results/eval_cot_after_rl.json", True, "cot_rl"))
        self.assertTrue(d["weights"].startswith("reasoning_rl_text_expert_registry_latest"), d)
        self.assertIn("--- steered", r.stdout)
        self.assertEqual(open(record).read(), before, "judging the RL weights must not rewrite the record RL starts from")

    def test_weights_of_a_block_without_steering_are_refused_by_the_loader_and_by_rl(self):
        self.train_arm()
        r = self.run_child('''
            import stage_gates, torch
            env = fake_env(**%r)
            rt.ensure_v2_ready("cot_text"); rt.ensure_v2_ready("rl_text")
            small_model()
            stage_gates.write_record("cot_readout", True, {}, {}, [rt.find_weights("reasoning_cot_text_expert_registry", "best")])
            old = rt.build_model("cpu", 64, False, phase="trm_text")                                # an RL run of the old one-step block left its files
            path = rt.weight_path("reasoning_rl_text_expert_registry", "latest", 5, 0, epoch_complete=False)
            old.expert_registry.store_weights(rt.WEIGHTS_DIR, os.path.basename(path))               # as the stage itself saves them
            for module, name in ((old.combine, "reasoning_rl_text_combine"), (old.router, "reasoning_rl_text_router")):
                module.store_weights(rt.WEIGHTS_DIR, os.path.basename(rt.weight_path(name, "latest", 5, 0, epoch_complete=False)))
            out = {"kinds": [rt._checkpoint_has_guidance(path), rt._checkpoint_has_guidance(rt.find_weights("reasoning_cot_text_expert_registry", "best"))]}
            rt.HYPERPARAMS["rl"].update({"iters": 1, "batch_size": 2})
            try:
                rt.reasoning_rl("cpu"); out["rl"] = "ran"
            except RuntimeError as e:
                out["rl"] = str(e)
            import eval_reasoning_text as E
            m = rt.build_model("cpu", 64, False, phase="cot_text")
            try:
                E.load_arm(rt, m, "cot_rl", "latest", "cpu", 64); out["load"] = "loaded"
            except SystemExit as e:
                out["load"] = str(e)
            out["kept"] = os.path.isfile(path)
            print("JSON:" + json.dumps(out))
        ''' % SMALL, STAGE_GATE_DIR=self.gates(), **RL, **V3)
        d = self.json_of(r)
        self.assertEqual(d["kinds"], [False, True])
        self.assertIn("other kind of block", d["rl"])
        self.assertIn("holds no steering weights", d["load"])
        self.assertTrue(d["kept"], "a refused checkpoint is never deleted")


if __name__ == "__main__":
    unittest.main()
