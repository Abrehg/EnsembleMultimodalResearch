# The reasoning block (`ReasoningExpert`): how to use it outside the text pipeline

Written 2026-11-28 (Round 15 of `CHANGELOG_reasoning_to_text.md`). Source: `models/Experts/Reasoning.py`. Every name below is in that file; `tools/block_toy_tasks.py` is a complete working example and `test_trm_recursion.py` / `test_block_toy_tasks.py` pin the behaviour.

## What it is

A small recurrent reasoning block: a two-layer transformer decoder (`TRMBlock`: self-attention, cross-attention to a memory, feed-forward, twice) that is applied **repeatedly with the same weights**. At every step the block refines a **state** (a few tokens) by cross-attending to a **memory** made of the original state, optional **context tokens**, and a buffer of summaries of its own earlier steps; a small attention over the residuals of earlier steps (`BlockAttentionResidual`) is applied after each step. It needs no text, no tokenizer and no decoder: it maps `[B, K, D]` to `[B, K, D]`.

Two layers per step means two lookups per step: a task that needs `h` sequential lookups needs about `h / 2` steps (measured, below).

## The interface

```python
import torch
from models.Experts.Reasoning import ReasoningExpert

block = ReasoningExpert(d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, max_steps=4)
block.configure_recursion(train_depth=(2, 6), eval_depth=4)   # fixed-depth recursion (recommended; see "Modes")
block.configure_context()                                      # optional: the block also reads context tokens

state   = torch.randn(8, 1, 64)     # [B, K, D]: the question / goal / current plan, as one or a few tokens
tokens  = torch.randn(8, 20, 64)    # [B, M, D]: what to reason over: graph edges, grid cells, a page, a problem statement
_, new_state = block(state, context=tokens)                    # returns (None, [B, K, D]); read the answer out of new_state
```

* `forward(state, memory_vectors=None, context=None)` returns `(None, new_state)`; the first element is kept for the pipeline's expert contract.
* `state` `[B, K, D]`: what is refined. Any `K` (one token is enough). `D` is `d_model`; the block normalises its context, so tokens may come from any encoder as long as they have width `D`.
* `context` `[B, M, D]` (or `state.context_tokens`, which a pipeline can attach; the argument wins): extra tokens the block cross-attends to at **every** step. Any `M`. Without it an enabled block runs on the state alone (`configure_context(require=True)` makes that an error: use it in training runs).
* `memory_vectors` `[B, M, D]`: the original external-memory look-back (a second cross-attention after the block, each step); unrelated to `context`, unused by the pipeline's arms.
* Read the answer out yourself: the block returns a refined state, not a prediction. `tools/block_toy_tasks.py` reads `new_state[:, 0]` through a linear layer; the text pipeline reads it with the decoder.

## Modes

| | default (ACT) | fixed depth (`configure_recursion`) |
|---|---|---|
| steps | decided per row by a halting head, at most `max_steps` | exactly K: drawn uniformly from `train_depth = (lo, hi)` on every call in training mode, `eval_depth` in eval mode |
| output | weighted average of the steps' states | the state after the last step |
| context | not supported | supported (`configure_context`) |
| use | the first arms (`trm`, `trmvae`) | the depth-trained arms (`trm2`, `trm3`, `trm3p`) and anything new |

**Use the fixed mode.** In the first arm the halting head collapsed to one step (mean 1.22 of 4; `RUNS_CATALOG.md` section 48): the recursion was never used. The fixed mode cannot do that.

* **Depth at inference is yours to choose**: `block.eval_depth = 8` (it may exceed the trained range). The batch shares one depth per call.
* **Deep supervision**: set `block.keep_step_states = True` and read `block.last_step_states` (a list of the state after every step) after a call; read out and supervise the ones whose answer you know (`tools/block_toy_tasks.py`, `deep=True`; the text pipeline's version is `reasoning_to_text.deep_supervision_loss`). It is what makes every depth readable by the decoder (`RUNS_CATALOG.md` section 52).
* `block.last_depth` is the number of steps the last call ran.
* `block.disable_recursion()` / `block.disable_context()` return to the plain block and its original state dict.

## Guides and the step hook (2026-12-07; fixed depth only)

Two ways to act on a particular step from outside:

```python
block.configure_recursion((4, 4), 4)
block.configure_guidance()                       # adds guide_norm, guide_proj, guide_type; call before loading a checkpoint that has them
block.set_step_guides([g1, None, g3, None])      # for the NEXT call only: entry k steers step k+1 with token features [B, M, D]
block.set_step_hook(lambda k, h: h)              # after step k = 1..K; what it returns is the state that follows; None removes it
```

A guide joins the cross-attention memory of its step only; its effect reaches later steps through the state. It steers nothing until the block has been **trained** with guides (the `cot` arm does). The hook needs no training: `cot_trace.nudge_hook` uses it to move a state toward a text by its gradient. Both raise in the ACT mode.

## Reading and steering the chain of thought (arm `cot`)

```python
import cot_trace                                  # R2T_MIX=v3 R2T_PHASE=cot_text, as cot_trace.sh sets them
model = cot_trace.load_cot_model("cuda")          # after_rl=True for the weights after text-only RL
cot_trace.trace(model, "question", guides={1: "text"}, nudges={2: "text"})
# -> {"steps": 4, "thoughts": [step 1, 2, 3], "answer": ..., "guided": [1], "nudged": [2]}
```

What the readout may be claimed to show, and the readings that test it: `REASONING_COT_DESIGN.md`.

## Checkpoints

A block with guidance has five more (`guide_norm.*`, `guide_proj.*`, `guide_type`). `block.state_dict()` of a block with context has five extra entries (`ctx_norm.*`, `ctx_proj.*`, `ctx_type`); a checkpoint with them does not load into a block without them (strict loading raises) and the reverse. Call `configure_context()` **before** loading. The depth settings are configuration, not parameters: the same weights run at any depth.

## What it can do, measured (CPU, tiny blocks; `tools/block_toy_tasks.py`, `RUNS_CATALOG.md` section 55)

Pointer chasing, a stand-in for planning: the context is a random successor function (one token per node), the state names a start node, the answer is the node reached after `h` hops.

| question | result |
|---|---|
| does it use the context? | 2 hops, depth 2: **1.000** with context; **0.314** without (the best guess without it, the start node itself, is 0.306) |
| does depth buy computation? | 4 hops: depth 1 **0.828**, depth 2 **1.000** (two lookups per step) |
| does depth extrapolate to harder instances with the same weights? | trained on 4 hops at depth 2 (12 nodes): 6 hops with 3 steps **1.000**, 8 hops with 4 steps **1.000**, 12 hops with 6 steps **1.000**; with the trained 2 steps: 6 hops 0.547, 8 hops 0.667 (the block does exactly 4 hops: the answers agree on about half the instances) |

So the mechanics work: the context path carries the information, the recursion scales computation, and more steps solve harder instances of the same kind with no retraining. The same block did **not** raise the reward of the text pipeline (`RUNS_CATALOG.md` sections 46, 52, 54): there the limit is what the block is given (a pooled state in which digits are largely gone, hence the context arms `trm3`/`trm3p`) and the decoder that reads it.

## Using it for something new: the recipe

1. Encode the problem into tokens `[B, M, D]` (context) and the question or goal into a few tokens `[B, K, D]` (state), with any encoder; same width `D` as the block.
2. `block.configure_recursion((lo, hi), eval_depth)`, `block.configure_context(require=True)`; choose `hi` at least as large as the number of sequential steps the hardest training instance needs divided by two.
3. Train with a readout head on `new_state` and, when intermediate answers are known (partial plans, k-step reachability), add their losses on `block.last_step_states` (deep supervision).
4. At test time raise `block.eval_depth` for harder instances, and check on a held-out harder set that accuracy rises with it (the `extrapolation()` function in `tools/block_toy_tasks.py` is the template).

## Caveats

* The block ends in a LayerNorm (post-norm decoder layers): its output has norm about `sqrt(D)`, whatever the input scale; read it out through a layer, not by comparing it with the input.
* Cross-attention cost per step is `O(K * (K + M + steps so far))`; a context of thousands of tokens is expensive.
* One depth per call: rows of a batch cannot halt separately in the fixed mode.
* The pipeline attaches the context tokens (`state.context_tokens`) in `reasoning_to_text.encode_to_state` for the arms that need them; a new application must attach its own or pass `context=`.
