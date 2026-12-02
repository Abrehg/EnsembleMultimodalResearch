"""Capability tests of the reasoning block on its own, with no text, no decoder and no pipeline (Logs/CHANGELOG_reasoning_to_text.md Round 15).

The question these answer is not "does the block help the text decoder" (the matched evaluations say not so far) but "can the block, as built, use its two inputs and its recursion at
all?", on tasks small enough to run on a CPU in a minute and designed so that the answer needs both:

  pointer chasing (a stand-in for planning / multi-step lookup). The CONTEXT tokens are a random successor function on N nodes, one token per node, token i = embedding of (i, f(i)).
  The pooled STATE is one token naming a start node. The answer is f applied `hops` times to the start. Without the context the answer is undetermined (chance); with it, every hop is
  one lookup the block can do per layer, so a block that runs enough recursive steps can follow `hops` pointers and one that runs too few cannot.

Per-step supervision (`deep`): the state after step k is also read out against f^k(start), TRM's deep supervision on a task where the intermediate answers are known.

    python tools/block_toy_tasks.py            # prints a table (about 5 minutes on a CPU); the numbers are in Logs/RUNS_CATALOG.md

`extrapolation()` trains on 4-hop problems at depth 2 and asks 6- and 8-hop problems with 3 and 4 steps: more computation for a harder instance, with no retraining.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.Experts.Reasoning import ReasoningExpert  # noqa: E402


class PointerTask:
    """Random successor functions on `n` nodes (not permutations: a function can revisit nodes, so a wrong number of hops is not the right answer by symmetry)."""

    def __init__(self, n=6, hops=3, d=64, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.n, self.hops, self.d = n, hops, d
        self.e_src = torch.randn(n, d, generator=g) / d ** 0.5 * 4          # fixed random codes: the block has to learn the lookup, not the vocabulary
        self.e_dst = torch.randn(n, d, generator=g) / d ** 0.5 * 4

    def batch(self, B, gen, return_f=False):
        f = torch.randint(0, self.n, (B, self.n), generator=gen)             # f[b, i] = successor of i
        start = torch.randint(0, self.n, (B,), generator=gen)
        ctx = self.e_src[None] + self.e_dst[f]                                  # token i = code(i) + code(f(i))      [B, n, d]
        state = self.e_src[start][:, None, :]                                   # the start node, in the same code as a context token's source part   [B, 1, d]
        answers, cur = [], start
        for _ in range(self.hops):
            cur = f.gather(1, cur[:, None]).squeeze(1)
            answers.append(cur)
        if return_f:
            return state, ctx, torch.stack(answers, dim=1), f, start
        return state, ctx, torch.stack(answers, dim=1)                          # answers [B, hops]: f^1(start) .. f^hops(start)


def build(depth, context=True, d=64, seed=0):
    torch.manual_seed(seed)
    block = ReasoningExpert(d_model=d, nhead=4, dim_feedforward=2 * d, dropout=0.0, max_steps=depth)
    block.configure_recursion((depth, depth), depth)
    if context:
        block.configure_context()
    block.keep_step_states = True
    return block


def train_and_test(task, depth, context=True, deep=False, steps=1500, lr=2e-3, batch=128, seed=0, eval_depths=None):
    block = build(depth, context, task.d, seed)
    read = nn.Linear(task.d, task.n)
    opt = torch.optim.Adam(list(block.parameters()) + list(read.parameters()), lr=lr)
    gen = torch.Generator().manual_seed(1000 + seed)
    block.train()
    for step in range(steps):
        state, ctx, ans = task.batch(batch, gen)
        _, out = block(state, context=ctx if context else None)
        loss = F.cross_entropy(read(out[:, 0]), ans[:, -1])
        if deep:
            for k, h in enumerate(block.last_step_states[:-1], 1):               # the state after step k is read out against the k-th answer (the first `hops` steps)
                if k <= task.hops:
                    loss = loss + F.cross_entropy(read(h[:, 0]), ans[:, k - 1]) / depth
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(block.parameters()) + list(read.parameters()), 1.0)
        opt.step()
    block.eval()
    result = {}
    gen = torch.Generator().manual_seed(999_999)
    state, ctx, ans = task.batch(2000, gen)
    with torch.no_grad():
        for K in (eval_depths or [depth]):
            block.configure_recursion((depth, depth), K)
            _, out = block(state, context=ctx if context else None)
            result[K] = float((read(out[:, 0]).argmax(-1) == ans[:, -1]).float().mean())
    return result


def extrapolation(train_hops=4, train_depth=2, tests=((4, 2), (6, 3), (8, 4), (6, 2), (8, 2)), deep=False, steps=1500, n=6, seed=0):
    """Train on `train_hops`-hop problems with `train_depth` steps, then ask harder ones (more hops) with MORE steps and, as the control, with the trained number: does depth buy
    computation on harder instances of the same kind without retraining? Returns {(hops, steps): accuracy}."""
    task = PointerTask(n=n, hops=train_hops, seed=seed)
    block = build(train_depth, True, task.d, seed)
    read = nn.Linear(task.d, task.n)
    opt = torch.optim.Adam(list(block.parameters()) + list(read.parameters()), lr=2e-3)
    gen = torch.Generator().manual_seed(1000 + seed)
    block.train()
    for _ in range(steps):
        state, ctx, ans = task.batch(128, gen)
        _, out = block(state, context=ctx)
        loss = F.cross_entropy(read(out[:, 0]), ans[:, -1])
        if deep:
            for k, h in enumerate(block.last_step_states[:-1], 1):
                loss = loss + F.cross_entropy(read(h[:, 0]), ans[:, min(2 * k, train_hops) - 1]) / train_depth       # two lookups per step: the state after step k holds f^(2k)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(block.parameters()) + list(read.parameters()), 1.0)
        opt.step()
    block.eval()
    out = {}
    for hops, depth in tests:
        t = PointerTask(n=n, hops=hops, seed=seed)                                    # the same codes, harder instances
        state, ctx, ans = t.batch(2000, torch.Generator().manual_seed(999_999))
        block.configure_recursion((train_depth, train_depth), depth)
        with torch.no_grad():
            out[(hops, depth)] = float((read(block(state, context=ctx)[1][:, 0]).argmax(-1) == ans[:, -1]).float().mean())
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--n", type=int, default=6)
    a = p.parse_args(argv)
    rows = []
    t0 = time.time()
    for hops in (2, 4):
        task = PointerTask(n=a.n, hops=hops)
        chance = 1.0 / a.n
        for depth in (1, 2, 3, 4):
            for context in (True, False):
                for deep in ((False, True) if context else (False,)):
                    acc = train_and_test(task, depth, context, deep, steps=a.steps)[depth]
                    rows.append((hops, depth, context, deep, acc))
                    print(f"hops {hops} | depth {depth} | context {'yes' if context else 'no ':3s} | deep supervision {'yes' if deep else 'no ':3s} | accuracy {acc:.3f} (chance {chance:.3f}) | {time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    main()
