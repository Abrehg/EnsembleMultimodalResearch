"""Tests of the fixed-depth recursion of the reasoning module ("recursion v2", Logs/CHANGELOG_reasoning_to_text.md Round 12): the module's two modes, and that the original ACT loop is
exactly what it was (checked against the independent replay of analyze_reasoning_module.unroll, which was written from the original loop and passed on the real weights)."""
import random
import sys
import os
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import analyze_reasoning_module as A  # noqa: E402
from models.Experts.Reasoning import ReasoningExpert, ReasoningVAE  # noqa: E402


def make(d=32, steps=4, seed=0):
    torch.manual_seed(seed)
    return ReasoningExpert(d_model=d, nhead=4, dim_feedforward=64, dropout=0.1, max_steps=steps)


class TestDefaultModeUnchanged(unittest.TestCase):
    def test_a_new_expert_is_in_act_mode_and_equals_the_independent_replay_of_the_original_loop(self):
        for seed in range(4):
            e = make(seed=seed).eval()
            self.assertEqual((e.depth_mode, e.train_depth, e.eval_depth), ("act", None, None))
            state = torch.randn(2, 6, 32)
            with torch.no_grad():
                real = e(state)[1]
                replay = A.unroll(e, state)["out"]
            self.assertTrue(torch.allclose(real, replay, atol=1e-5, rtol=1e-5))

    def test_disabling_recursion_gives_the_original_behaviour_and_budget_back(self):
        e = make(steps=4).eval()
        state = torch.randn(1, 5, 32)
        with torch.no_grad():
            before = e(state)[1].clone()
        e.configure_recursion((2, 6), 3)
        self.assertEqual(e.max_steps, 6)
        e.disable_recursion()
        self.assertEqual((e.depth_mode, e.max_steps, e.train_depth, e.eval_depth), ("act", 4, None, None))
        with torch.no_grad():
            self.assertTrue(torch.equal(before, e(state)[1]))

    def test_configuring_twice_remembers_the_original_budget(self):
        e = make(steps=4)
        e.configure_recursion((1, 3), 2)
        e.configure_recursion((2, 6), 4)
        e.disable_recursion()
        self.assertEqual(e.max_steps, 4)


class TestFixedDepth(unittest.TestCase):
    def test_evaluation_runs_exactly_the_evaluation_depth_and_returns_the_last_state(self):
        e = make().eval()
        e.configure_recursion((2, 6), 3)
        state = torch.randn(2, 6, 32)
        with torch.no_grad():
            out = e(state)
            fx = A.unroll(e, state, steps=3, act="fixed")
        self.assertIsNone(out[0])
        self.assertTrue(torch.allclose(out[1], fx["out"], atol=1e-5, rtol=1e-5))
        self.assertEqual(e.last_depth, 3)
        self.assertTrue(torch.equal(e.last_ponder_cost, torch.full((2,), 3.0)))

    def test_the_evaluation_depth_may_exceed_the_trained_depths(self):
        e = make().eval()
        e.configure_recursion((2, 4), 8)
        with torch.no_grad():
            e(torch.randn(1, 5, 32))
        self.assertEqual(e.last_depth, 8)

    def test_training_draws_every_depth_of_the_range_and_nothing_outside_it(self):
        random.seed(0)
        e = make().train()
        e.configure_recursion((2, 5), 4)
        seen = set()
        with torch.no_grad():
            for _ in range(60):
                e(torch.randn(1, 4, 32))
                seen.add(e.last_depth)
        self.assertEqual(seen, {2, 3, 4, 5})

    def test_a_single_depth_range_is_a_fixed_depth(self):
        e = make().train()
        e.configure_recursion((3, 3), 3)
        with torch.no_grad():
            for _ in range(5):
                e(torch.randn(1, 4, 32))
                self.assertEqual(e.last_depth, 3)

    def test_the_steps_do_not_depend_on_how_many_follow(self):
        # the state after step k is the same whether the module goes on to k + 2 or stops: no halting, no weighting
        e = make().eval()
        state = torch.randn(1, 6, 32)
        with torch.no_grad():
            short = A.unroll(e, state, steps=2, act="fixed")["hs"]
            long = A.unroll(e, state, steps=5, act="fixed")["hs"]
        self.assertTrue(torch.allclose(short[1], long[1], atol=1e-6))

    def test_the_step_states_are_kept_only_when_asked_and_the_last_is_the_output(self):
        e = make().eval()
        e.configure_recursion((2, 6), 4)
        state = torch.randn(1, 6, 32)
        with torch.no_grad():
            e(state)
            self.assertIsNone(e.last_step_states)
            e.keep_step_states = True
            out = e(state)[1]
        self.assertEqual(len(e.last_step_states), 4)
        self.assertTrue(torch.equal(e.last_step_states[-1], out))
        self.assertFalse(torch.allclose(e.last_step_states[0], e.last_step_states[1]))

    def test_the_ponder_term_and_the_kl_term_stay_usable_by_the_loss_and_carry_no_gradient(self):
        e = make().train()
        e.configure_recursion((2, 3), 2)
        out = e(torch.randn(1, 4, 32, requires_grad=True))[1]
        self.assertFalse(e.last_ponder_cost_raw.requires_grad)
        self.assertEqual(float(e.last_kl_loss_raw), 0.0)
        self.assertEqual(e.max_steps, 3)
        self.assertTrue(out.requires_grad)

    def test_the_halting_head_is_not_in_the_path_and_the_block_gets_its_gradient_through_every_step(self):
        e = make().train()
        e.configure_recursion((3, 3), 3)
        e.keep_step_states = True
        e(torch.randn(1, 4, 32))[1].sum().backward()
        self.assertTrue(all(p.grad is None for p in e.act.parameters()))
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in e.trm.parameters()))
        self.assertTrue(all(p.grad is not None for p in e.bar.parameters()))

    def test_the_gradient_reaches_the_state_through_a_deep_supervised_intermediate_step(self):
        e = make().train()
        e.configure_recursion((3, 3), 3)
        e.keep_step_states = True
        state = torch.randn(1, 4, 32, requires_grad=True)
        e(state)
        (e.last_step_states[0] * torch.randn(1, 4, 32)).sum().backward()                      # the state after step 1 alone (a weighted sum: the plain sum of a LayerNorm output has zero gradient)
        self.assertIsNotNone(state.grad)
        self.assertTrue(float(state.grad.abs().sum()) > 0)

    def test_batches_run_one_depth_for_all_rows(self):
        e = make().eval()
        e.configure_recursion((2, 6), 3)
        with torch.no_grad():
            out = e(torch.randn(4, 5, 32))[1]
        self.assertEqual(tuple(out.shape), (4, 5, 32))
        self.assertEqual(tuple(e.last_ponder_cost.shape), (4,))

    def test_the_vae_variants_keep_their_own_loop(self):
        e = make().eval()
        e.set_vae(ReasoningVAE(32))
        e.configure_recursion((2, 3), 2)
        with self.assertRaises(NotImplementedError):
            e(torch.randn(1, 4, 32))

    def test_bad_settings_are_refused(self):
        e = make()
        for bad in ((0, 3), (4, 2)):
            with self.assertRaises(ValueError):
                e.configure_recursion(bad, 2)
        with self.assertRaises(ValueError):
            e.configure_recursion((2, 3), 0)

    def test_the_weights_of_both_modes_have_the_same_keys(self):
        # a checkpoint of one mode loads into the other (strictly): the mode is configuration, not parameters
        a, b = make(), make(seed=1)
        b.configure_recursion((2, 6), 4)
        self.assertEqual(sorted(a.state_dict()), sorted(b.state_dict()))
        b.load_state_dict(a.state_dict())


class TestContext(unittest.TestCase):
    """The context input of the block (Round 15): extra tokens it cross-attends to at every step, next to the pooled state."""

    def fixed(self, depth=3, seed=0, context=True, require=False):
        e = make(seed=seed).eval()
        e.configure_recursion((2, 6), depth)
        if context:
            e.configure_context(require=require)
        return e

    def test_off_by_default_and_the_state_dict_is_the_original_one(self):
        e = make()
        self.assertFalse(e.context_enabled)
        self.assertFalse(any(k.startswith("ctx_") for k in e.state_dict()))
        e.configure_recursion((2, 4), 3)
        self.assertEqual(sorted(e.state_dict()), sorted(make().state_dict()))

    def test_configure_registers_three_parameters_and_disable_removes_them(self):
        base_keys = sorted(make().state_dict())
        e = self.fixed()
        extra = sorted(set(e.state_dict()) - set(base_keys))
        self.assertEqual(extra, ["ctx_norm.bias", "ctx_norm.weight", "ctx_proj.bias", "ctx_proj.weight", "ctx_type"])
        e.disable_context()
        self.assertEqual(sorted(e.state_dict()), base_keys)
        self.assertFalse(e.context_enabled)

    def test_the_context_changes_the_result_and_different_contexts_give_different_results(self):
        e = self.fixed()
        state = torch.randn(1, 5, 32)
        c1, c2 = torch.randn(1, 7, 32), torch.randn(1, 7, 32)
        with torch.no_grad():
            none = e(state)[1]
            a, b = e(state, context=c1)[1], e(state, context=c2)[1]
        self.assertFalse(torch.allclose(a, none))
        self.assertFalse(torch.allclose(a, b))

    def test_the_context_may_have_any_length_and_the_batch_is_kept(self):
        e = self.fixed()
        with torch.no_grad():
            for m in (1, 4, 33):
                out = e(torch.randn(2, 5, 32), context=torch.randn(2, m, 32))[1]
                self.assertEqual(tuple(out.shape), (2, 5, 32))

    def test_the_argument_wins_over_the_attribute_of_the_routed_state(self):
        e = self.fixed()
        state = torch.randn(1, 5, 32)
        attached, given = torch.randn(1, 6, 32), torch.randn(1, 6, 32)
        state.context_tokens = attached
        with torch.no_grad():
            from_attr = e(state)[1]
            from_arg = e(state, context=given)[1]
            plain = torch.randn(1, 5, 32)
            self.assertTrue(torch.allclose(from_attr, e(state, context=attached)[1]))
        self.assertFalse(torch.allclose(from_attr, from_arg))

    def test_without_context_an_enabled_block_runs_on_the_state_alone_unless_it_is_required(self):
        state = torch.randn(1, 5, 32)
        plain = self.fixed(context=False)
        optional = self.fixed(context=True)
        optional.load_state_dict(plain.state_dict(), strict=False)
        with torch.no_grad():
            self.assertTrue(torch.allclose(plain(state)[1], optional(state)[1], atol=1e-6))
        required = self.fixed(require=True)
        with self.assertRaises(RuntimeError):
            required(state)
        with torch.no_grad():
            required(state, context=torch.randn(1, 3, 32))                                    # with context it runs

    def test_the_context_is_part_of_the_fixed_depth_recursion_only(self):
        e = make().eval()
        e.configure_context()
        with self.assertRaises(NotImplementedError):
            e(torch.randn(1, 5, 32))

    def test_the_replay_of_the_analysis_matches_the_forward_with_context(self):
        e = self.fixed(depth=4)
        state = torch.randn(2, 6, 32)
        state.context_tokens = torch.randn(2, 9, 32)
        with torch.no_grad():
            real = e(state)[1]
            replay = A.unroll(e, state, steps=4, act="fixed")["out"]
        self.assertTrue(torch.allclose(real, replay, atol=1e-5, rtol=1e-5))

    def test_gradient_reaches_the_context_and_its_parameters(self):
        e = self.fixed(depth=3)
        e.train()
        state = torch.randn(1, 5, 32)
        ctx = torch.randn(1, 6, 32, requires_grad=True)
        w = torch.randn(1, 5, 32)                                                             # the block ends in a LayerNorm: the plain sum of its output has exactly zero gradient
        (e(state, context=ctx)[1] * w).sum().backward()
        self.assertTrue(float(ctx.grad.abs().sum()) > 0)
        for name in ("ctx_norm", "ctx_proj"):
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in getattr(e, name).parameters()), name)
        self.assertIsNotNone(e.ctx_type.grad)

    def test_a_checkpoint_with_context_does_not_load_silently_into_a_block_without_it(self):
        a = self.fixed()
        b = make(seed=1).eval()
        with self.assertRaises(RuntimeError):
            b.load_state_dict(a.state_dict())                                                  # strict: the context parameters are unexpected keys
        b.configure_context()
        b.load_state_dict(a.state_dict())

    def test_the_context_parameters_are_created_where_the_block_already_is(self):
        # job 4938228 (2026-11-28): configure_context ran after model.to(cuda), made CPU parameters, and broadcast_parameters died on all six ranks ("Tensors must be CUDA and dense").
        # The `meta` device stands in for a GPU on a machine that has none: parameters made on the wrong device would be on the CPU here.
        e = make().to("meta")
        e.configure_recursion((2, 4), 3)
        e.configure_context()
        devices = {n: p.device.type for n, p in e.named_parameters()}
        self.assertEqual({d for n, d in devices.items() if n.startswith("ctx_")}, {"meta"}, devices)
        self.assertEqual({d for d in devices.values()}, {"meta"})                                  # the whole block is on one device
        d64 = make().double()
        d64.configure_context()
        self.assertEqual({p.dtype for p in d64.parameters()}, {torch.float64})                     # and in one dtype

    def test_a_block_with_context_survives_being_moved_and_keeps_every_parameter_together(self):
        e = self.fixed()
        e.to(torch.float64)
        self.assertEqual({p.dtype for p in e.parameters()}, {torch.float64})
        with torch.no_grad():
            out = e(torch.randn(1, 5, 32, dtype=torch.float64), context=torch.randn(1, 4, 32, dtype=torch.float64))[1]
        self.assertEqual(out.dtype, torch.float64)

    def test_the_context_gets_its_own_position_in_the_memory_after_the_state_and_before_the_buffer(self):
        e = self.fixed(depth=2)
        e.keep_step_states = True
        state = torch.randn(1, 5, 32)
        captured = []
        orig = e.trm.forward
        e.trm.forward = lambda h, memory: (captured.append(memory.size(1)), orig(h, memory))[1]
        with torch.no_grad():
            e(state, context=torch.randn(1, 7, 32))
        self.assertEqual(captured, [5 + 7, 5 + 7 + 1])                                          # state + context, then + one buffer entry after the first step


if __name__ == "__main__":
    unittest.main()
