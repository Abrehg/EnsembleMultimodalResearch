"""
Tests for the offline decoder variants (see CHANGELOG_text_to_text.md and
CHANGELOG_collapse_fix_harness.md, Round 15):
  - T2T_DECODER_FFN_GATE / T2T_DECODER_LOGIT_CAP (models/Experts/TextOutput.py)
  - decoder_mode_mass_loss / T2T_MODE_MASS_COEF (text_to_text.py)

Needs the venv with the pinned datasets (the TextOutput import pulls the
tokenizer module, which imports datasets):
    ~/t2tenv/bin/python test_decoder_variants.py -v
"""
import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, os.path.join(ROOT, "models", "Encoders"))
sys.path.insert(0, os.path.join(ROOT, "models", "Experts"))
sys.path.insert(0, os.path.join(ROOT, "training_scripts"))

from models.Experts.TextOutput import TextOutputExpert  # noqa: E402
import text_to_text as t2t  # noqa: E402

V, D = 200, 32


def _expert(**kw):
    torch.manual_seed(0)
    return TextOutputExpert(vocab_size=V, d_model=D, nhead=4, dim_feedforward=4 * D,
                            max_recursive_steps=2, **kw).eval()


class TestDefaultsUnchanged(unittest.TestCase):

    def test_default_has_no_gate_param(self):
        e = _expert()
        self.assertFalse(hasattr(e, "ffn_gate"))
        self.assertIsNone(e.logit_cap)

    def test_default_keys_match_baseline(self):
        base = set(_expert().state_dict().keys())
        self.assertNotIn("ffn_gate", base)

    def test_env_off_factory_matches_default(self):
        from models.Experts import TextOutput as TO
        for k in ("T2T_DECODER_FFN_GATE", "T2T_DECODER_LOGIT_CAP"):
            os.environ.pop(k, None)
        e = TO.createTextOutputExpert(d_model=D, vocab_size=V, max_recursive_steps=2)
        self.assertFalse(e.ffn_gate_enabled)
        self.assertIsNone(e.logit_cap)


class TestFFNGate(unittest.TestCase):

    def test_gate_is_zero_init_scalar(self):
        e = _expert(ffn_gate=True)
        self.assertEqual(e.ffn_gate.shape, torch.Size([1]))
        self.assertEqual(e.ffn_gate.item(), 0.0)

    def test_gate_adds_only_its_own_key(self):
        base = set(_expert().state_dict().keys())
        gated = set(_expert(ffn_gate=True).state_dict().keys())
        self.assertEqual(gated - base, {"ffn_gate"})
        self.assertEqual(base - gated, set())

    def test_gate_zero_silences_ffn_branch(self):
        e = _expert(ffn_gate=True)
        captured = {}
        h = e.decoder_layer.linear2.register_forward_hook(
            lambda m, i, o: captured.__setitem__("out", o.detach().clone()))
        x = torch.randn(1, 3, D)
        mem = torch.randn(1, 5, D)
        e.decoder_layer(tgt=x, memory=mem)
        h.remove()
        # The gate hook is registered first, so linear2's output seen by a later
        # hook is already gated: zero at init.
        self.assertTrue(torch.all(captured["out"] == 0).item())

    def test_gate_receives_gradient(self):
        e = _expert(ffn_gate=True)
        with torch.no_grad():
            e.ffn_gate.fill_(0.5)  # nonzero, so the FFN branch carries signal
        x = torch.randn(1, 3, D)
        mem = torch.randn(1, 5, D)
        e.decoder_layer(tgt=x, memory=mem).sum().backward()
        self.assertIsNotNone(e.ffn_gate.grad)
        self.assertGreater(e.ffn_gate.grad.abs().item(), 0.0)


class TestLogitCap(unittest.TestCase):

    def test_logits_bounded_by_cap(self):
        e = _expert(logit_cap=5.0)
        h = torch.randn(64, D) * 100  # large hidden states
        logits = e.output_proj(h)
        # tanh saturates to exactly 1.0 in float32 for large inputs, so the
        # bound is inclusive (|logit| <= cap), not strict.
        self.assertLessEqual(logits.abs().max().item(), 5.0 + 1e-6)

    def test_small_logits_nearly_unchanged(self):
        base = _expert()
        capped = _expert(logit_cap=1000.0)
        capped.load_state_dict(base.state_dict())
        h = torch.randn(16, D) * 0.1
        self.assertTrue(torch.allclose(base.output_proj(h), capped.output_proj(h), atol=1e-3))

    def test_tied_embedding_untouched(self):
        e = _expert(logit_cap=5.0)
        self.assertIs(e.output_proj.weight, e.token_embedding.weight)


class TestModeMassLoss(unittest.TestCase):

    def test_spread_batch_gives_small_loss(self):
        torch.manual_seed(1)
        probs = F.softmax(torch.randn(16, V), dim=-1)  # diverse rows
        loss = t2t.decoder_mode_mass_loss(probs).item()
        self.assertLess(loss, 0.2)

    def test_collapsed_batch_gives_large_loss(self):
        row = torch.zeros(V)
        row[7] = 1.0
        probs = row.repeat(16, 1)  # every row identical, all mass on token 7
        loss = t2t.decoder_mode_mass_loss(probs).item()
        self.assertGreater(loss, 10.0)  # -log(eps) = 13.8 at p_mode = 1

    def test_gradient_nonzero_at_full_collapse(self):
        # The point of this term: unlike the distance-based repulsion, it keeps a
        # gradient when every row is identical.
        logits = torch.zeros(16, V)
        logits[:, 7] = 3.0
        logits = logits.clone().requires_grad_(True)
        t2t.decoder_mode_mass_loss(F.softmax(logits, dim=-1)).backward()
        self.assertGreater(logits.grad.norm().item(), 1e-3)

    def test_distance_repulsion_has_no_gradient_at_coincidence(self):
        # The motivating problem, reproduced directly: the existing repulsion is
        # zero-gradient when all rows are identical (Round 14, point 4).
        logits = torch.zeros(16, V)
        logits[:, 7] = 3.0
        logits = logits.clone().requires_grad_(True)
        probs = F.softmax(logits, dim=-1)
        buf = [probs[0].detach(), probs[1].detach()]
        loss = t2t.decoder_diversity_loss(probs[2], buf)
        loss.backward()
        g = logits.grad.norm().item()
        self.assertLess(g, 1e-6)

    def test_mode_is_detached(self):
        logits = torch.randn(8, V, requires_grad=True)
        probs = F.softmax(logits, dim=-1)
        loss = t2t.decoder_mode_mass_loss(probs)
        loss.backward()  # must not raise; the argmax itself is not differentiated
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_coefficient_defaults_off(self):
        self.assertEqual(t2t.HYPERPARAMS["reward"]["mode_mass_coef"], 0.0)


class TestDecoderLRGroups(unittest.TestCase):

    def _model(self):
        import torch.nn as nn

        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.combine = nn.Linear(D, D)
                self.frozen = nn.Linear(D, D)
                self.frozen.requires_grad_(False)
                self.expert = _expert()

        torch.manual_seed(0)
        m = Toy()
        return m, m.expert

    def test_every_trainable_param_in_exactly_one_group(self):
        m, expert = self._model()
        groups = t2t.decoder_lr_param_groups(m, expert, 1e-3, 0.1)
        ids = [id(p) for g in groups for p in g["params"]]
        trainable = [id(p) for p in m.parameters() if p.requires_grad]
        self.assertEqual(sorted(ids), sorted(trainable))
        self.assertEqual(len(ids), len(set(ids)))

    def test_decoder_gets_scaled_lr_rest_gets_base(self):
        m, expert = self._model()
        groups = t2t.decoder_lr_param_groups(m, expert, 1e-3, 0.1)
        decoder_ids = {id(p) for p in expert.parameters()}
        for g in groups:
            if all(id(p) in decoder_ids for p in g["params"]):
                self.assertAlmostEqual(g["lr"], 1e-4)
            else:
                self.assertAlmostEqual(g["lr"], 1e-3)

    def test_scale_one_gives_equal_lrs(self):
        m, expert = self._model()
        groups = t2t.decoder_lr_param_groups(m, expert, 1e-3, 1.0)
        self.assertTrue(all(abs(g["lr"] - 1e-3) < 1e-12 for g in groups))

    def test_frozen_params_excluded(self):
        m, expert = self._model()
        groups = t2t.decoder_lr_param_groups(m, expert, 1e-3, 0.5)
        frozen = {id(p) for p in m.frozen.parameters()}
        self.assertFalse(any(id(p) in frozen for g in groups for p in g["params"]))


class TestStateUseGap(unittest.TestCase):
    """state_use_gap: first-token CE with the row's own state vs another row's state."""

    @classmethod
    def setUpClass(cls):
        cls.codec = t2t.SpmCodec(max_len=16)
        cls.rows = [{"target": t} for t in ["True", "False", "Paris", "John Lennon", "entailment", "Chicago"]]

    def _expert_with_states(self, ignore_state=False):
        torch.manual_seed(0)
        e = TextOutputExpert(vocab_size=32000, d_model=32, nhead=4, dim_feedforward=64,
                             max_recursive_steps=2).eval()
        if ignore_state:
            with torch.no_grad():  # cross-attention output is exactly zero, so the state cannot matter
                e.decoder_layer.multihead_attn.out_proj.weight.zero_()
                e.decoder_layer.multihead_attn.out_proj.bias.zero_()
        torch.manual_seed(1)
        states = [torch.randn(1, 5, 32) for _ in self.rows]
        return e, states

    def test_gap_is_zero_when_decoder_ignores_state(self):
        e, states = self._expert_with_states(ignore_state=True)
        r = t2t.state_use_gap(e, states, self.rows, self.codec, "cpu")
        self.assertAlmostEqual(r["gap"], 0.0, places=5)
        self.assertEqual(r["argmax_agree"], 1.0)

    def test_gap_nonzero_when_decoder_uses_state(self):
        e, states = self._expert_with_states(ignore_state=False)
        r = t2t.state_use_gap(e, states, self.rows, self.codec, "cpu")
        self.assertGreater(abs(r["ce_shuf"] - r["ce_true"]), 1e-4)

    def test_identical_states_give_zero_gap_even_if_decoder_uses_state(self):
        e, states = self._expert_with_states(ignore_state=False)
        same = [states[0].clone() for _ in states]
        r = t2t.state_use_gap(e, same, self.rows, self.codec, "cpu")
        self.assertAlmostEqual(r["gap"], 0.0, places=5)
        self.assertEqual(r["argmax_agree"], 1.0)

    def test_fewer_than_two_rows_is_nan(self):
        e, states = self._expert_with_states()
        r = t2t.state_use_gap(e, states[:1], self.rows[:1], self.codec, "cpu")
        self.assertTrue(r["gap"] != r["gap"])  # NaN
        self.assertEqual(r["n"], 1)

    def test_reports_row_count(self):
        e, states = self._expert_with_states()
        r = t2t.state_use_gap(e, states, self.rows, self.codec, "cpu")
        self.assertEqual(r["n"], len(self.rows))


class TestEmbInit(unittest.TestCase):

    def test_default_unchanged_std_one(self):
        e = TextOutputExpert(vocab_size=2000, d_model=64, nhead=4, dim_feedforward=128, max_recursive_steps=1)
        self.assertAlmostEqual(e.token_embedding.weight[1:].std().item(), 1.0, delta=0.05)

    def test_scaled_std_and_pad_row(self):
        e = TextOutputExpert(vocab_size=2000, d_model=64, nhead=4, dim_feedforward=128, max_recursive_steps=1,
                             emb_init_scaled=True)
        self.assertAlmostEqual(e.token_embedding.weight[1:].std().item(), 64 ** -0.5, delta=0.01)
        self.assertEqual(e.token_embedding.weight[0].abs().sum().item(), 0.0)
        self.assertIs(e.output_proj.weight, e.token_embedding.weight)

    def test_scaled_lowers_initial_logits(self):
        stds = {}
        for flag in (False, True):
            torch.manual_seed(0)
            e = TextOutputExpert(vocab_size=2000, d_model=256, nhead=4, dim_feedforward=512,
                                 max_recursive_steps=1, emb_init_scaled=flag).eval()
            with torch.no_grad():
                lg, _ = t2t.teacher_forced_forward(e, torch.randn(1, 4, 256), torch.tensor([[2, 5, 6]]))
            stds[flag] = lg.std().item()
        self.assertLess(stds[True], stds[False] / 5)


class TestXattnScale(unittest.TestCase):

    def _out(self, scale):
        torch.manual_seed(0)
        e = TextOutputExpert(vocab_size=500, d_model=32, nhead=4, dim_feedforward=64,
                             max_recursive_steps=1, xattn_scale=scale).eval()
        x, mem = torch.randn(1, 3, 32), torch.randn(1, 5, 32)
        with torch.no_grad():
            return e.decoder_layer.multihead_attn(x, mem, mem, need_weights=False)[0]

    def test_scale_multiplies_output(self):
        self.assertTrue(torch.allclose(self._out(4.0), 4.0 * self._out(None), atol=1e-5))

    def test_default_has_no_hook(self):
        e = TextOutputExpert(vocab_size=500, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1)
        self.assertEqual(len(e.decoder_layer.multihead_attn._forward_hooks), 0)

    def test_state_dict_keys_unchanged(self):
        a = set(TextOutputExpert(vocab_size=500, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1).state_dict())
        b = set(TextOutputExpert(vocab_size=500, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1,
                                 xattn_scale=4.0).state_dict())
        self.assertEqual(a, b)

    def test_full_forward_runs(self):
        torch.manual_seed(0)
        e = TextOutputExpert(vocab_size=500, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=2,
                             xattn_scale=4.0).eval()
        with torch.no_grad():
            lg, _ = t2t.teacher_forced_forward(e, torch.randn(1, 5, 32), torch.tensor([[2, 5]]))
        self.assertTrue(torch.isfinite(lg).all())


class TestFirstTokenAccuracy(unittest.TestCase):

    def test_accuracy_majority_and_margin(self):
        codec = t2t.SpmCodec(max_len=16)
        targets = ["True", "True", "False", "entailment"]
        gold = [int(codec.encode_target(x, "cpu")[0, 1]) for x in targets]
        preds = [gold[0], gold[2], gold[2], gold[3]]          # 3 of 4 right: rows 0, 2, 3
        calls = {"i": 0}

        def stub(expert, state, tgt_in):
            logits = torch.zeros(1, 1, 32000)
            logits[0, 0, preds[calls["i"]]] = 10.0
            calls["i"] += 1
            return logits, None
        orig = t2t.teacher_forced_forward
        t2t.teacher_forced_forward = stub
        try:
            r = t2t.first_token_accuracy(None, [None] * 4, [{"target": x} for x in targets], codec, "cpu")
        finally:
            t2t.teacher_forced_forward = orig
        self.assertEqual(r["acc"], 0.75)
        self.assertEqual(r["majority"], 0.5)                  # "True" appears twice of four
        self.assertEqual(r["margin"], 0.25)
        self.assertEqual(r["n"], 4)

    def test_empty_is_nan(self):
        r = t2t.first_token_accuracy(None, [], [], t2t.SpmCodec(max_len=16), "cpu")
        self.assertTrue(r["acc"] != r["acc"])
        self.assertEqual(r["n"], 0)


class TestWatchdog(unittest.TestCase):

    def test_warns_after_window_of_low_unique(self):
        w = t2t.CollapseWatchdog(window=3, unique_floor=0.03)
        self.assertEqual(w.update(300, 0.005, {}), [])
        self.assertEqual(w.update(600, 0.005, {}), [])
        msgs = w.update(900, 0.005, {})
        self.assertEqual(len(msgs), 1)
        self.assertIn("COLLAPSE SUSPECTED", msgs[0])

    def test_recovery_resets_the_streak(self):
        w = t2t.CollapseWatchdog(window=3, unique_floor=0.03)
        w.update(300, 0.005, {}); w.update(600, 0.005, {})
        w.update(900, 0.20, {})                      # diverse output again
        self.assertEqual(w.update(1200, 0.005, {}), [])
        self.assertEqual(w.low_unique, 1)

    def test_logi_streak_is_reported(self):
        w = t2t.CollapseWatchdog(window=2)
        good = {"logi_glue": {"margin": 0.06}}
        self.assertEqual(w.update(300, 0.5, good), [])
        msgs = w.update(600, 0.5, good)
        self.assertTrue(any("logi_glue" in m for m in msgs))

    def test_nan_margin_does_not_count(self):
        w = t2t.CollapseWatchdog(window=1)
        self.assertEqual(w.update(300, 0.5, {"logi_glue": {"margin": float("nan")}}), [])

    def test_never_raises_or_stops(self):
        w = t2t.CollapseWatchdog(window=1)
        self.assertIsInstance(w.update(300, 0.0, None), list)


class TestPerSourceReport(unittest.TestCase):

    def test_groups_rows_by_source(self):
        codec = t2t.SpmCodec(max_len=16)
        rows = ([{"source": "logi_glue", "input": "a", "target": "True"} for _ in range(4)]
                + [{"source": "nq_open", "input": "b", "target": "Paris"} for _ in range(3)])
        o_enc, o_ff, o_gap = t2t.encode_to_state, t2t.first_token_accuracy, t2t.state_use_gap
        t2t.encode_to_state = lambda model, text: torch.zeros(1, 2, 4)
        t2t.first_token_accuracy = lambda expert, states, rws, codec, device: {
            "acc": 0.5, "majority": 0.4, "margin": 0.1, "n": len(rws)}
        t2t.state_use_gap = lambda expert, states, rws, codec, device: {"gap": 0.25}
        try:
            out = t2t.per_source_report(None, None, rows, codec, "cpu", seed=0, n_per_source=60)
        finally:
            t2t.encode_to_state, t2t.first_token_accuracy, t2t.state_use_gap = o_enc, o_ff, o_gap
        self.assertEqual(sorted(out), ["logi_glue", "nq_open"])
        self.assertEqual(out["logi_glue"]["n"], 4)
        self.assertEqual(out["nq_open"]["n"], 3)
        self.assertEqual(out["logi_glue"]["gap"], 0.25)

    def test_caps_rows_per_source(self):
        codec = t2t.SpmCodec(max_len=16)
        rows = [{"source": "logi_glue", "input": "a", "target": "True"} for _ in range(50)]
        o_enc, o_ff, o_gap = t2t.encode_to_state, t2t.first_token_accuracy, t2t.state_use_gap
        t2t.encode_to_state = lambda model, text: torch.zeros(1, 2, 4)
        t2t.first_token_accuracy = lambda expert, states, rws, codec, device: {
            "acc": 0.0, "majority": 0.0, "margin": 0.0, "n": len(rws)}
        t2t.state_use_gap = lambda expert, states, rws, codec, device: {"gap": 0.0}
        try:
            out = t2t.per_source_report(None, None, rows, codec, "cpu", seed=0, n_per_source=10)
        finally:
            t2t.encode_to_state, t2t.first_token_accuracy, t2t.state_use_gap = o_enc, o_ff, o_gap
        self.assertEqual(out["logi_glue"]["n"], 10)


class TestCausalDecoder(unittest.TestCase):
    """The decoder must not let a position see later tokens (CHANGELOG_TextOutput.md Round 4)."""

    @staticmethod
    def _expert(steps, causal):
        torch.manual_seed(0)
        return TextOutputExpert(vocab_size=2000, d_model=64, nhead=4, dim_feedforward=128,
                                max_recursive_steps=steps, causal=causal).eval()

    def test_later_tokens_do_not_change_earlier_logits(self):
        for steps in (1, 2, 6):
            e = self._expert(steps, True)
            st = torch.randn(1, 5, 64)
            a = torch.tensor([[2, 100, 200, 300]])
            c = torch.tensor([[2, 555, 900, 1500]])
            with torch.no_grad():
                la, _ = t2t.teacher_forced_forward(e, st, a)
                lc, _ = t2t.teacher_forced_forward(e, st, c)
            self.assertLess((la[0, 0] - lc[0, 0]).abs().max().item(), 1e-4, f"steps={steps}")

    def test_prefix_consistency(self):
        for steps in (2, 6):
            e = self._expert(steps, True)
            st = torch.randn(1, 5, 64)
            seq = torch.tensor([[2, 100, 200, 300, 400]])
            with torch.no_grad():
                full, _ = t2t.teacher_forced_forward(e, st, seq)
                for t in range(seq.size(1)):
                    pre, _ = t2t.teacher_forced_forward(e, st, seq[:, :t + 1])
                    self.assertLess((full[0, t] - pre[0, -1]).abs().max().item(), 1e-4, f"steps={steps} t={t}")

    def test_old_path_still_leaks(self):
        # Documents the bug: with causal=False and 2+ steps, position 0 depends on the second token.
        e = self._expert(2, False)
        st = torch.randn(1, 5, 64)
        with torch.no_grad():
            la, _ = t2t.teacher_forced_forward(e, st, torch.tensor([[2, 100, 200, 300]]))
            lc, _ = t2t.teacher_forced_forward(e, st, torch.tensor([[2, 555, 200, 300]]))
        self.assertGreater((la[0, 0] - lc[0, 0]).abs().max().item(), 1.0)

    def test_state_dict_keys_identical(self):
        a = set(self._expert(3, True).state_dict())
        b = set(self._expert(3, False).state_dict())
        self.assertEqual(a, b)

    def test_old_weights_load_into_causal_expert(self):
        old = self._expert(3, False)
        new = self._expert(3, True)
        new.load_state_dict(old.state_dict())

    def test_ponder_cost_shape_and_range(self):
        e = self._expert(4, True)
        with torch.no_grad():
            _, pc = t2t.teacher_forced_forward(e, torch.randn(2, 5, 64), torch.tensor([[2, 5, 6], [2, 7, 8]]))
        self.assertEqual(tuple(pc.shape), (2,))
        self.assertTrue(((pc >= 1) & (pc <= 4)).all().item())

    def test_gradients_flow_through_causal_path(self):
        e = self._expert(3, True).train()
        lg, pc = t2t.teacher_forced_forward(e, torch.randn(1, 5, 64), torch.tensor([[2, 5, 6]]))
        lg.sum().backward()
        self.assertGreater(e.bar.query_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(e.act.halt_proj.weight.grad.abs().sum().item(), 0.0)

    def test_generation_runs_and_is_finite(self):
        e = self._expert(3, True)
        with torch.no_grad():
            out = e.forward(torch.randn(1, 5, 64), max_length=6, top_k=1)
        self.assertIsNotNone(out)

    def test_factory_default_is_causal_and_env_opt_out(self):
        from models.Experts import TextOutput as TO
        os.environ.pop("T2T_DECODER_CAUSAL", None)
        self.assertTrue(TO.createTextOutputExpert(d_model=32, vocab_size=200, max_recursive_steps=2).causal)
        os.environ["T2T_DECODER_CAUSAL"] = "0"
        try:
            self.assertFalse(TO.createTextOutputExpert(d_model=32, vocab_size=200, max_recursive_steps=2).causal)
        finally:
            os.environ.pop("T2T_DECODER_CAUSAL", None)

    def test_factory_env_controls(self):
        from models.Experts import TextOutput as TO
        os.environ.update({"T2T_DECODER_DROPOUT": "0.3", "T2T_DECODER_ACT_EPS": "0.05",
                           "T2T_DECODER_RECURSIVE_STEPS": "3"})
        try:
            e = TO.createTextOutputExpert(d_model=32, vocab_size=200, max_recursive_steps=6)
            self.assertEqual(e.max_recursive_steps, 3)
            self.assertAlmostEqual(e.act.epsilon, 0.05)
            self.assertAlmostEqual(e.decoder_layer.dropout.p, 0.3)
        finally:
            for k in ("T2T_DECODER_DROPOUT", "T2T_DECODER_ACT_EPS", "T2T_DECODER_RECURSIVE_STEPS"):
                os.environ.pop(k, None)


class TestOverrides(unittest.TestCase):

    def setUp(self):
        import copy
        self.H = copy.deepcopy(t2t.HYPERPARAMS)

    def test_reward_and_global_keys(self):
        t2t.apply_overrides({"reward.ponder_cost_coef": 0.0, "global.max_target_len": 16}, target=self.H)
        self.assertEqual(self.H["reward"]["ponder_cost_coef"], 0.0)
        self.assertEqual(self.H["global"]["max_target_len"], 16)

    def test_does_not_touch_live_config(self):
        before = t2t.HYPERPARAMS["reward"]["ponder_cost_coef"]
        t2t.apply_overrides({"reward.ponder_cost_coef": 0.123}, target=self.H)
        self.assertEqual(t2t.HYPERPARAMS["reward"]["ponder_cost_coef"], before)

    def test_hp_keys_are_returned_not_applied(self):
        out = t2t.apply_overrides({"hp.learning_rate": 3e-4, "hp.batch_size": 8}, target=self.H)
        self.assertEqual(out, {"learning_rate": 3e-4, "batch_size": 8})
        self.assertEqual(self.H["defaults"]["learning_rate"], t2t.HYPERPARAMS["defaults"]["learning_rate"])

    def test_top_level_scalar(self):
        t2t.apply_overrides({"epochs_stage1": 3}, target=self.H)
        self.assertEqual(self.H["epochs_stage1"], 3)

    def test_unknown_keys_raise(self):
        for bad in ({"reward.not_a_real_coef": 1.0}, {"nope.x": 1}, {"hp.not_a_real_hp": 1}, {"reward": {"x": 1}.get("y", 1)}):
            with self.assertRaises((KeyError, ValueError)):
                t2t.apply_overrides(bad, target=self.H)

    def test_int_to_float_and_list_to_tuple(self):
        t2t.apply_overrides({"reward.entropy_coef": 1, "reward.blank_penalty_ids": [0, 3]}, target=self.H)
        self.assertIsInstance(self.H["reward"]["entropy_coef"], float)
        self.assertEqual(self.H["reward"]["blank_penalty_ids"], (0, 3))

    def test_type_mismatches_raise(self):
        with self.assertRaises(ValueError):
            t2t.apply_overrides({"global.d_model": 10.5}, target=self.H)
        with self.assertRaises(ValueError):
            t2t.apply_overrides({"reward.entropy_coef": "high"}, target=self.H)

    def test_json_string_and_empty(self):
        self.assertEqual(t2t.apply_overrides("", target=self.H), {})
        self.assertEqual(t2t.apply_overrides('{"hp.weight_decay": 0.02}', target=self.H), {"weight_decay": 0.02})

    def test_none_valued_cap_accepts_a_number(self):
        t2t.apply_overrides({"data.trivia_qa_cap": 500}, target=self.H)
        self.assertEqual(self.H["data"]["trivia_qa_cap"], 500)

    def test_environment_reaches_load_best_hparams(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'models'); sys.path.insert(0, 'training_scripts'); import text_to_text as t; "
                "hp = t.load_best_hparams(); print(hp['learning_rate'], t.HYPERPARAMS['reward']['entropy_coef'])")
        env = dict(os.environ, T2T_OVERRIDES='{"hp.learning_rate": 0.0003, "reward.entropy_coef": 0.05}')
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip().split()[-2:], ["0.0003", "0.05"])


class TestPriorCE(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.codec = t2t.SpmCodec(max_len=16)

    def _first(self, text):
        return int(self.codec.encode_target(text, "cpu")[0, 1])

    def test_unigram_ce_matches_hand_calculation(self):
        import math
        train = [{"target": "True"}] * 6 + [{"target": "False"}] * 4
        ce = t2t.unigram_prior_ce(train, [{"target": "True"}], self.codec, alpha=0.1, vocab=32000)
        expected = -math.log((6 + 0.1) / (10 + 0.1 * 32000))
        self.assertAlmostEqual(ce, expected, places=6)

    def test_default_alpha_is_chosen_without_validation_labels(self):
        # Concentrated answers: the leave-one-out choice should be a small alpha, giving a much tighter baseline than alpha=0.1.
        train = [{"target": "True"}] * 300 + [{"target": "False"}] * 300
        ev = [{"target": "True"}, {"target": "False"}]
        auto = t2t.unigram_prior_ce(train, ev, self.codec)
        loose = t2t.unigram_prior_ce(train, ev, self.codec, alpha=0.1)
        self.assertLess(auto, loose)
        self.assertLess(auto, 0.8)           # two equally common answers: about ln 2 = 0.69

    def test_choice_ignores_the_eval_rows(self):
        train = [{"target": "True"}] * 50 + [{"target": "False"}] * 50
        a = t2t.unigram_prior_ce(train, [{"target": "True"}], self.codec)
        b = t2t.unigram_prior_ce(train, [{"target": "True"}, {"target": "neutral"}], self.codec)
        # same alpha both times (chosen from train only), so the first row costs the same in both averages
        import math
        c1 = a
        c2 = 2 * b - t2t.unigram_prior_ce(train, [{"target": "neutral"}], self.codec)
        self.assertAlmostEqual(c1, c2, places=6)

    def test_unseen_answer_costs_more_than_a_common_one(self):
        train = [{"target": "True"}] * 8 + [{"target": "False"}] * 2
        common = t2t.unigram_prior_ce(train, [{"target": "True"}], self.codec)
        rare = t2t.unigram_prior_ce(train, [{"target": "neutral"}], self.codec)
        self.assertGreater(rare, common)

    def test_better_prior_gives_lower_ce_on_matching_data(self):
        eval_rows = [{"target": "True"}] * 7 + [{"target": "False"}] * 3
        matched = t2t.unigram_prior_ce(eval_rows, eval_rows, self.codec)
        flat = t2t.unigram_prior_ce([{"target": "True"}] * 5 + [{"target": "False"}] * 5, eval_rows, self.codec)
        self.assertLess(matched, flat)

    def test_first_token_accuracy_reports_ce(self):
        targets = ["True", "False"]
        gold = [self._first(x) for x in targets]
        calls = {"i": 0}

        def stub(expert, state, tgt_in):
            logits = torch.zeros(1, 1, 32000)
            logits[0, 0, gold[calls["i"]]] = 10.0           # confident and right on both rows
            calls["i"] += 1
            return logits, None
        orig = t2t.teacher_forced_forward
        t2t.teacher_forced_forward = stub
        try:
            r = t2t.first_token_accuracy(None, [None, None], [{"target": x} for x in targets], self.codec, "cpu")
        finally:
            t2t.teacher_forced_forward = orig
        import math
        self.assertAlmostEqual(r["ce"], math.log(1 + 31999 * math.exp(-10.0)), places=3)
        self.assertEqual(r["acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
