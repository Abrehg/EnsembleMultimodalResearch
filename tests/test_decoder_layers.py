"""
Tests for the decoder additions in models/Experts/TextOutput.py (CHANGELOG_TextOutput.md, Round 5):
  - T2T_DECODER_LAYERS      bolted-on layers behind ReZero scales (identity at init, checkpoint-compatible)
  - T2T_DECODER_TOKEN_MEMORY gated cross-attention to the encoder's token memory (state.token_memory)
  - T2T_DECODER_KV_CACHE     cached generation (same outputs as the full recomputation, O(T) instead of O(T^2) saved tensors)
Small CPU models; if CUDA is present the equivalence tests also run there:
    ~/t2tenv/bin/python test_decoder_layers.py -v
"""
import copy
import itertools
import math
import os
import sys
import tempfile
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))

from models.Experts.TextOutput import (BOS_ID, EOS_ID, ExtraDecoderLayer, GatedTokenMemory,  # noqa: E402
                                       TextOutputExpert, cached_decoder_layer_step)

V, D, H, FF = 200, 32, 4, 64
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make(seed=0, device="cpu", **kw):
    torch.manual_seed(seed)
    args = dict(vocab_size=V, d_model=D, nhead=H, dim_feedforward=FF, dropout=0.1, max_recursive_steps=1, emb_init_scaled=True)
    args.update(kw)
    return TextOutputExpert(**args).to(device).eval()


def randomize(expert, seed=1, scale_value=0.7):
    """Give every gate / scale a non-zero value so the bolted-on parts are really exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in expert.named_parameters():
            if name.endswith("scale") or name.endswith("gate") or "ffn_gate" in name:
                p.fill_(scale_value + 0.1 * torch.rand(1, generator=g).item())
    return expert


def state_of(B=2, K=5, seed=3, device="cpu", token_len=None):
    g = torch.Generator().manual_seed(seed)
    st = torch.randn(B, K, D, generator=g).to(device)
    if token_len:
        st.token_memory = torch.randn(B, token_len, D, generator=g).to(device)
    return st


def tgt_tokens(B=2, T=9, seed=4, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(4, V, (B, T), generator=g).to(device)


def teacher_forced_logits(expert, state, tokens, memory_vectors=None):
    T = tokens.size(1)
    emb = expert.token_embedding(tokens) * math.sqrt(expert.d_model) + expert._sincos_pos_embed(T, tokens.device)
    h, ponder = expert._recursive_decode(emb, state, memory_vectors, expert._causal_mask(T, tokens.device))
    return expert.output_proj(h), ponder


def incremental_logits(expert, state, tokens, memory_vectors=None):
    """Feed the same tokens one by one through the cached path."""
    B, T = tokens.shape
    caches = [[None] * expert.num_layers for _ in range(expert.max_recursive_steps)]
    pos = expert._sincos_pos_embed(T, tokens.device)
    outs, ponders = [], []
    for t in range(T):
        x = expert.token_embedding(tokens[:, t:t + 1]) * math.sqrt(expert.d_model) + pos[:, t:t + 1, :]
        w, p = expert._decode_position_cached(x, state, memory_vectors, caches)
        outs.append(expert.output_proj(w))
        ponders.append(p)
    return torch.cat(outs, dim=1), torch.stack(ponders, dim=1).mean(dim=1)


class TestDefaultsUnchanged(unittest.TestCase):
    def test_one_layer_has_no_new_state_dict_keys(self):
        keys = make().state_dict().keys()
        self.assertFalse([k for k in keys if k.startswith(("extra_decoder_layers", "token_memory_attn"))])

    def test_extra_keys_appear_only_when_asked(self):
        keys = set(make(num_layers=3, token_memory=True).state_dict().keys())
        self.assertTrue(any(k.startswith("extra_decoder_layers.1.layer.self_attn") for k in keys))
        self.assertIn("extra_decoder_layers.0.scale", keys)
        self.assertIn("token_memory_attn.gate", keys)

    def test_invalid_layer_count(self):
        with self.assertRaises(ValueError):
            make(num_layers=0)


class TestBoltedOnLayers(unittest.TestCase):
    def load_into_deeper(self, shallow, **kw):
        deep = make(seed=99, **kw)
        res = deep.load_state_dict(shallow.state_dict(), strict=False)
        self.assertEqual(res.unexpected_keys, [])
        self.assertTrue(res.missing_keys)
        self.assertTrue(all(k.startswith(("extra_decoder_layers.", "token_memory_attn.")) for k in res.missing_keys), res.missing_keys)
        return deep

    def test_identity_at_init_so_a_trained_checkpoint_keeps_its_function(self):
        for R, gate in itertools.product((1, 2, 3), (False, True)):
            with self.subTest(recursive_steps=R, ffn_gate=gate):
                one = randomize(make(max_recursive_steps=R, ffn_gate=gate), scale_value=0.0)
                with torch.no_grad():
                    one.ffn_gate.fill_(0.5) if gate else None
                deep = self.load_into_deeper(one, max_recursive_steps=R, ffn_gate=gate, num_layers=4)
                st, tk = state_of(), tgt_tokens()
                with torch.no_grad():
                    a, pa = teacher_forced_logits(one, st, tk)
                    b, pb = teacher_forced_logits(deep, st, tk)
                self.assertTrue(torch.equal(a, b), (a - b).abs().max())
                self.assertTrue(torch.equal(pa, pb))

    def test_token_memory_is_identity_at_init(self):
        one = make(max_recursive_steps=2)
        deep = self.load_into_deeper(one, max_recursive_steps=2, token_memory=True)
        st = state_of(token_len=11)
        tk = tgt_tokens()
        with torch.no_grad():
            a, _ = teacher_forced_logits(one, state_of(), tk)
            b, _ = teacher_forced_logits(deep, st, tk)
        self.assertTrue(torch.equal(a, b))

    def test_scales_open_up_and_change_the_function(self):
        one = make()
        deep = randomize(self.load_into_deeper(one, num_layers=3))
        st, tk = state_of(), tgt_tokens()
        with torch.no_grad():
            a, _ = teacher_forced_logits(one, st, tk)
            b, _ = teacher_forced_logits(deep, st, tk)
        self.assertFalse(torch.allclose(a, b, atol=1e-3))

    def test_rezero_gradients(self):
        """At scale 0 the scale itself learns first (nonzero gradient); the inner weights follow once it has moved."""
        deep = make(num_layers=2).train()
        st, tk = state_of(), tgt_tokens()
        logits, _ = teacher_forced_logits(deep, st, tk)
        logits.sum().backward()
        extra = deep.extra_decoder_layers[0]
        self.assertGreater(extra.scale.grad.abs().item(), 0)
        self.assertEqual(extra.layer.linear1.weight.grad.abs().max().item(), 0)
        deep.zero_grad()
        with torch.no_grad():
            extra.scale.fill_(0.3)
        logits, _ = teacher_forced_logits(deep, st, tk)
        logits.sum().backward()
        self.assertGreater(extra.layer.linear1.weight.grad.abs().max().item(), 0)

    def test_collapse_fix_switches_reach_every_layer(self):
        deep = make(num_layers=3, ffn_gate=True, xattn_scale=4.0)
        names = [n for n, _ in deep.named_parameters()]
        self.assertIn("ffn_gate", names)                                   # layer 0, unchanged name
        self.assertIn("extra_decoder_layers.0.ffn_gate", names)
        self.assertIn("extra_decoder_layers.1.ffn_gate", names)
        # the FFN gate really multiplies the extra layer's feed-forward output
        layer = deep.extra_decoder_layers[0]
        x, mem = torch.randn(1, 4, D), torch.randn(1, 5, D)
        with torch.no_grad():
            layer.scale.fill_(1.0)
            layer.ffn_gate.fill_(0.0)
            off = layer(x, mem, None)
            layer.ffn_gate.fill_(1.0)
            on = layer(x, mem, None)
        self.assertFalse(torch.allclose(off, on))
        # the cross-attention gain hook is attached to the extra layer's inner attention too
        self.assertEqual(len(layer.layer.multihead_attn._forward_hooks), 1)
        plain = make(num_layers=2)
        self.assertEqual(len(plain.extra_decoder_layers[0].layer.multihead_attn._forward_hooks), 0)
        self.assertEqual(len(plain.extra_decoder_layers[0].layer.linear2._forward_hooks), 0)

    def test_deepcopy_rebinds_the_hooks_to_the_copy(self):
        a = make(num_layers=2, ffn_gate=True, xattn_scale=2.0)
        with torch.no_grad():
            a.extra_decoder_layers[0].scale.fill_(1.0)
        b = copy.deepcopy(a)
        st, tk = state_of(), tgt_tokens()
        with torch.no_grad():
            before, _ = teacher_forced_logits(a, st, tk)
            b.extra_decoder_layers[0].ffn_gate.fill_(5.0)
            after_a, _ = teacher_forced_logits(a, st, tk)
            out_b, _ = teacher_forced_logits(b, st, tk)
        self.assertTrue(torch.equal(before, after_a))        # changing the copy's gate does not touch the original
        self.assertFalse(torch.allclose(before, out_b))

    def test_causal_no_leak_with_extra_layers_and_token_memory(self):
        """Position t's logits must not change when later target tokens change (the Round 4 target leak)."""
        deep = randomize(make(num_layers=3, token_memory=True, max_recursive_steps=2))
        st = state_of(token_len=8)
        tk = tgt_tokens(T=10)
        tk2 = tk.clone()
        tk2[:, 6:] = (tk2[:, 6:] + 17) % (V - 4) + 4
        with torch.no_grad():
            a, _ = teacher_forced_logits(deep, st, tk)
            b, _ = teacher_forced_logits(deep, st, tk2)
        self.assertTrue(torch.allclose(a[:, :6], b[:, :6], atol=1e-6))
        self.assertFalse(torch.allclose(a[:, 6:], b[:, 6:], atol=1e-4))

    def test_checkpoint_of_the_shallow_decoder_loads_through_the_tolerant_path(self):
        one = make()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "text_output.pt")
            one.store_weights(d, "text_output.pt")
            deep = make(seed=5, num_layers=3)
            with self.assertRaises(RuntimeError) as cm:
                deep.load_weights(path)                                  # strict: refuses, as for any schema change
            self.assertIn("Missing key(s)", str(cm.exception))           # the message text _is_schema_mismatch keys on
            deep.load_weights(path, strict=False)                        # what text_to_text._load_weights_tolerant then does
        st, tk = state_of(), tgt_tokens()
        with torch.no_grad():
            self.assertTrue(torch.equal(teacher_forced_logits(one, st, tk)[0], teacher_forced_logits(deep, st, tk)[0]))


class TestTokenMemory(unittest.TestCase):
    def test_state_attribute_is_used_and_a_plain_state_is_not_affected(self):
        deep = randomize(make(token_memory=True))
        tk = tgt_tokens()
        plain = state_of()
        with_mem = state_of(token_len=6)
        with torch.no_grad():
            a, _ = teacher_forced_logits(deep, plain, tk)
            b, _ = teacher_forced_logits(deep, with_mem, tk)
            c, _ = teacher_forced_logits(deep, with_mem, tk)
        self.assertFalse(torch.allclose(a, b, atol=1e-4))
        self.assertTrue(torch.equal(b, c))

    def test_flag_off_ignores_the_attribute(self):
        off = make()
        tk = tgt_tokens()
        with torch.no_grad():
            a, _ = teacher_forced_logits(off, state_of(), tk)
            b, _ = teacher_forced_logits(off, state_of(token_len=6), tk)
        self.assertTrue(torch.equal(a, b))

    def test_gradient_reaches_the_gate_and_the_memory(self):
        deep = make(token_memory=True).train()
        st = state_of(token_len=6)
        st.token_memory.requires_grad_(True)
        logits, _ = teacher_forced_logits(deep, st, tgt_tokens())
        logits.sum().backward()
        self.assertGreater(deep.token_memory_attn.gate.grad.abs().item(), 0)
        with torch.no_grad():
            deep.token_memory_attn.gate.fill_(0.5)
        deep.zero_grad()
        st.token_memory.grad = None
        logits, _ = teacher_forced_logits(deep, st, tgt_tokens())
        logits.sum().backward()
        self.assertGreater(st.token_memory.grad.abs().max().item(), 0)


class TestTokenMemoryGateInit(unittest.TestCase):
    """T2T_TOKEN_MEMORY_GATE_INIT (CHANGELOG_text_to_text.md, Round 34): a starting value for the gate; default 0 = unchanged."""

    def test_default_gate_is_zero_and_the_block_is_the_identity(self):
        self.assertEqual(GatedTokenMemory(D, H).gate.item(), 0.0)
        base, deep = make(), make(token_memory=True)
        self.assertEqual(deep.token_memory_attn.gate.item(), 0.0)
        deep.load_state_dict(base.state_dict(), strict=False)
        tk, st = tgt_tokens(), state_of(token_len=6)
        with torch.no_grad():
            a, _ = teacher_forced_logits(base, state_of(), tk)
            b, _ = teacher_forced_logits(deep, st, tk)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_a_start_value_is_used_and_changes_the_function(self):
        deep = make(token_memory=True, token_memory_gate_init=0.1)
        self.assertAlmostEqual(deep.token_memory_attn.gate.item(), 0.1, places=6)
        base = make()
        deep.load_state_dict(base.state_dict(), strict=False)             # a checkpoint without the block: the gate keeps its start value
        self.assertAlmostEqual(deep.token_memory_attn.gate.item(), 0.1, places=6)
        tk, st = tgt_tokens(), state_of(token_len=6)
        with torch.no_grad():
            a, _ = teacher_forced_logits(base, state_of(), tk)
            b, _ = teacher_forced_logits(deep, st, tk)
        self.assertFalse(torch.allclose(a, b, atol=1e-4))

    def test_the_attention_weights_learn_from_the_first_step_only_with_a_non_zero_gate(self):
        for gate_init, learns in ((0.0, False), (0.1, True)):
            deep = make(token_memory=True, token_memory_gate_init=gate_init).train()
            logits, _ = teacher_forced_logits(deep, state_of(token_len=6), tgt_tokens())
            logits.sum().backward()
            attn_grad = deep.token_memory_attn.cross_attn.in_proj_weight.grad
            self.assertEqual(bool(attn_grad is not None and attn_grad.abs().max().item() > 0), learns, gate_init)
            self.assertGreater(deep.token_memory_attn.gate.grad.abs().item(), 0)       # the gate itself always gets a gradient

    def test_a_checkpoint_that_has_the_block_keeps_its_own_gate(self):
        trained = make(token_memory=True, token_memory_gate_init=0.0)
        with torch.no_grad():
            trained.token_memory_attn.gate.fill_(0.37)
        fresh = make(token_memory=True, token_memory_gate_init=0.1)
        fresh.load_state_dict(trained.state_dict())
        self.assertAlmostEqual(fresh.token_memory_attn.gate.item(), 0.37, places=6)

    def test_the_environment_variable_reaches_the_expert(self):
        from models.Experts.TextOutput import createTextOutputExpert
        keep = {k: os.environ.get(k) for k in ("T2T_DECODER_TOKEN_MEMORY", "T2T_TOKEN_MEMORY_GATE_INIT")}
        try:
            os.environ["T2T_DECODER_TOKEN_MEMORY"] = "1"
            os.environ.pop("T2T_TOKEN_MEMORY_GATE_INIT", None)
            self.assertEqual(createTextOutputExpert(vocab_size=V, d_model=D).token_memory_attn.gate.item(), 0.0)
            os.environ["T2T_TOKEN_MEMORY_GATE_INIT"] = "0.25"
            self.assertAlmostEqual(createTextOutputExpert(vocab_size=V, d_model=D).token_memory_attn.gate.item(), 0.25, places=6)
            os.environ["T2T_TOKEN_MEMORY_GATE_INIT"] = "abc"
            with self.assertRaises(ValueError):
                createTextOutputExpert(vocab_size=V, d_model=D)
        finally:
            for k, v in keep.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class TestKVCache(unittest.TestCase):
    def check_equivalence(self, device, **kw):
        token_len = 7 if kw.get("token_memory") else None
        with_lookback = kw.pop("with_lookback", False)
        expert = randomize(make(device=device, **kw))
        st = state_of(device=device, token_len=token_len)
        mv = torch.randn(2, 3, D, device=device) if with_lookback else None
        tk = tgt_tokens(device=device)
        with torch.no_grad():
            full, pf = teacher_forced_logits(expert, st, tk, mv)
            inc, pi = incremental_logits(expert, st, tk, mv)
        self.assertTrue(torch.allclose(full, inc, atol=2e-4, rtol=1e-4), (full - inc).abs().max().item())
        self.assertTrue(torch.allclose(pf, pi, atol=1e-6), (pf, pi))

    def test_incremental_matches_the_full_pass(self):
        grid = itertools.product((1, 2, 3), (1, 3), (False, True), (False, True))
        for device in DEVICES:
            for R, N, tm, gate in grid:
                with self.subTest(device=device, recursive_steps=R, layers=N, token_memory=tm, ffn_gate=gate):
                    self.check_equivalence(device, max_recursive_steps=R, num_layers=N, token_memory=tm, ffn_gate=gate)

    def test_with_memory_lookback_and_xattn_gain(self):
        for device in DEVICES:
            kw = dict(max_recursive_steps=2, num_layers=2, xattn_scale=3.0, with_lookback=True)
            self.check_equivalence(device, **kw)

    def test_a_single_layer_step_equals_the_last_row_of_the_full_layer(self):
        layer = make().decoder_layer.eval()
        x, mem = torch.randn(2, 6, D), torch.randn(2, 4, D)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(6)
        with torch.no_grad():
            full = layer(tgt=x, memory=mem, tgt_mask=mask)
            kv = None
            rows = []
            for t in range(6):
                y, kv = cached_decoder_layer_step(layer, x[:, t:t + 1], mem, kv)
                rows.append(y)
        self.assertTrue(torch.allclose(full, torch.cat(rows, dim=1), atol=1e-5))

    def test_generation_matches_with_and_without_the_cache(self):
        for device in DEVICES:
            for R, N, tm in [(1, 1, False), (2, 3, True), (3, 2, False)]:
                with self.subTest(device=device, recursive_steps=R, layers=N, token_memory=tm):
                    ref = randomize(make(device=device, max_recursive_steps=R, num_layers=N, token_memory=tm))
                    fast = copy.deepcopy(ref)
                    fast.use_kv_cache = True
                    for seed in range(3):
                        st = state_of(device=device, seed=10 + seed, token_len=6 if tm else None)
                        torch.manual_seed(seed)
                        t1, s1, lp1 = ref(st, max_length=14, top_k=0, return_logprob=True)
                        torch.manual_seed(seed)
                        t2, s2, lp2 = fast(st, max_length=14, top_k=0, return_logprob=True)
                        self.assertEqual(t1, t2)
                        self.assertTrue(torch.allclose(lp1, lp2, atol=1e-3), (lp1, lp2))
                        self.assertTrue(torch.allclose(s1, s2, atol=1e-3))
                        self.assertTrue(torch.allclose(ref.last_ponder_cost, fast.last_ponder_cost, atol=1e-5))
                        self.assertTrue(torch.allclose(ref.last_geometric_confidence, fast.last_geometric_confidence, atol=1e-4))

    def test_auto_mode_switches_on_above_the_threshold(self):
        from models.Experts import TextOutput as TO
        old = os.environ.get("T2T_DECODER_KV_CACHE")
        try:
            for value, expect in (("auto", None), ("1", True), ("0", False), ("true", True)):
                os.environ["T2T_DECODER_KV_CACHE"] = value
                e = TO.createTextOutputExpert(max_seq_len=10, vocab_size=V, d_model=D, max_recursive_steps=1)
                self.assertIs(e.use_kv_cache, expect, value)
            os.environ.pop("T2T_DECODER_KV_CACHE")
            e = TO.createTextOutputExpert(max_seq_len=10, vocab_size=V, d_model=D, max_recursive_steps=1).eval()
        finally:
            if old is not None:
                os.environ["T2T_DECODER_KV_CACHE"] = old
        self.assertIsNone(e.use_kv_cache)                            # the default
        used = []
        orig = e._decode_position_cached
        e._decode_position_cached = lambda *a, **k: (used.append(1), orig(*a, **k))[1]
        with torch.no_grad():
            e(state_of(B=1), max_length=TO.KV_CACHE_AUTO_ABOVE, top_k=1)
            self.assertEqual(used, [])                               # 48 tokens: still the full recomputation
            e(state_of(B=1), max_length=TO.KV_CACHE_AUTO_ABOVE + 1, top_k=1)
        self.assertGreater(len(used), 0)                             # 49 tokens: cached

    def test_non_causal_decoder_ignores_the_cache_flag(self):
        e = make(causal=False, kv_cache=True)
        text, _ = e(state_of(), max_length=4, top_k=1)
        self.assertEqual(len(text), 2)

    def test_stops_at_eos_like_the_full_path(self):
        def force_eos_at_step(expert, stop_step):
            """Make the 5th generated token EOS in whichever path runs (the head is called once per generated token)."""
            calls, orig = [0], expert.output_proj.forward

            def patched(x):
                calls[0] += 1
                out = orig(x)
                if calls[0] == stop_step:
                    out = out.clone()
                    out[..., EOS_ID] = 1e4
                return out
            expert.output_proj.forward = patched

        ref = make(num_layers=2)
        fast = copy.deepcopy(ref)
        fast.use_kv_cache = True
        force_eos_at_step(ref, 5)
        force_eos_at_step(fast, 5)
        st = state_of()
        a, sa = ref(st, max_length=20, top_k=1)
        b, sb = fast(st, max_length=20, top_k=1)
        self.assertEqual(a, b)
        self.assertTrue(torch.allclose(sa, sb, atol=1e-3))
        self.assertEqual(len(ref.tokenizer.sp.encode_as_ids(a[0])) < 20, True)

    def test_saved_tensors_grow_linearly_with_the_cache_and_quadratically_without(self):
        def saved_bytes(expert, st, length):
            total = [0]

            def pack(t):
                total[0] += t.numel() * t.element_size()
                return t

            steps = [0]
            orig = expert.output_proj.forward

            def count(x):
                steps[0] += 1
                return orig(x).index_fill(-1, torch.tensor([EOS_ID]), -1e9)      # never sample EOS: every run takes `length` steps

            expert.output_proj.forward = count
            torch.manual_seed(0)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                expert.train()
                expert(st, max_length=length, top_k=0, return_logprob=True)
            expert.output_proj.forward = orig
            return total[0], steps[0]

        ref = make(max_recursive_steps=1, num_layers=2)
        fast = copy.deepcopy(ref)
        fast.use_kv_cache = True
        st = state_of(B=1)
        # Four times the length: the full recomputation saves about 16x as much for backward (quadratic), the cache about 4x
        # (linear). Measured on this model: 8.1 -> 134.8 MB without the cache, 4.2 -> 20.6 MB with it.
        (r1, n1), (r2, n2) = saved_bytes(ref, st, 32), saved_bytes(ref, st, 128)
        (f1, m1), (f2, m2) = saved_bytes(fast, st, 32), saved_bytes(fast, st, 128)
        self.assertEqual((n1, n2, m1, m2), (32, 128, 32, 128))
        self.assertGreater(r2 / r1, 10.0)
        self.assertLess(f2 / f1, 6.5)
        self.assertLess(f2 * 4, r2)


if __name__ == "__main__":
    unittest.main()
