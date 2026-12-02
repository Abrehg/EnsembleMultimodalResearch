"""Capability tests of the reasoning block on its own (tools/block_toy_tasks.py, Logs/CHANGELOG_reasoning_to_text.md Round 15): that it uses its context tokens, that its recursion buys
exactly the computation it should, and that depth extrapolates to harder instances without retraining. They run the real block (models/Experts/Reasoning.py) on a CPU; a change that
breaks the block's context path or its fixed-depth recursion fails here long before a 15-hour training run would show it."""
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import block_toy_tasks as T  # noqa: E402


class TestTask(unittest.TestCase):
    def test_the_generator_follows_the_pointers(self):
        task = T.PointerTask(n=5, hops=3)
        state, ctx, ans, f, start = task.batch(40, torch.Generator().manual_seed(3), return_f=True)
        self.assertEqual((tuple(state.shape), tuple(ctx.shape), tuple(ans.shape)), ((40, 1, task.d), (40, 5, task.d), (40, 3)))
        for b in range(40):
            cur = int(start[b])
            for k in range(3):
                cur = int(f[b, cur])
                self.assertEqual(int(ans[b, k]), cur)
            self.assertTrue(torch.allclose(state[b, 0], task.e_src[int(start[b])]))
            for i in range(5):
                self.assertTrue(torch.allclose(ctx[b, i], task.e_src[i] + task.e_dst[int(f[b, i])]))

    def test_without_the_context_the_best_guess_is_the_start_node_itself(self):
        # the state names the start node; f^2(start) = start with probability 1/6 + 5/6 * 1/6 = 0.306 for a random function on 6 nodes, and no other fixed guess does better
        task = T.PointerTask(n=6, hops=2)
        _, _, ans, f, start = task.batch(4000, torch.Generator().manual_seed(999_999), return_f=True)
        self.assertAlmostEqual(float((ans[:, -1] == start).float().mean()), 0.306, delta=0.03)
        for guess in range(6):
            self.assertLess(float((ans[:, -1] == guess).float().mean()), 0.25)


class TestBlock(unittest.TestCase):
    def test_the_block_uses_the_context_to_follow_pointers_and_is_at_the_baseline_without_it(self):
        task = T.PointerTask(n=6, hops=2)
        with_ctx = T.train_and_test(task, depth=2, context=True, steps=600)[2]
        without = T.train_and_test(task, depth=2, context=False, steps=600)[2]
        self.assertGreater(with_ctx, 0.95, with_ctx)
        self.assertLess(without, 0.38, without)                                     # the best a guess without the context can do is 0.31 (the start node)

    def test_recursion_buys_computation_and_extrapolates_to_harder_instances_without_retraining(self):
        # trained on 4-hop problems with 2 steps (two layers per step: two lookups per step), asked 6-hop problems with 3 steps and with the trained 2
        r = T.extrapolation(n=12, steps=2000, tests=((4, 2), (6, 3), (6, 2)), seed=1)
        self.assertGreater(r[(4, 2)], 0.95, r)
        self.assertGreater(r[(6, 3)], 0.95, r)                                      # more steps, harder instance, same weights: solved
        self.assertLess(r[(6, 2)], 0.75, r)                                         # the trained number of steps cannot do 6 hops: it does 4 (the answers agree on about half the instances)
        self.assertGreater(r[(6, 3)] - r[(6, 2)], 0.25)


if __name__ == "__main__":
    unittest.main()
