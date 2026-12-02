# Changelog: models/Logic.py

Part of the same investigation as `CHANGELOG_EncCombine.md` (see that file
for the full context on why this collapse investigation started and how
it's been diagnosed). This file holds `RoutingLogic`, the last stage of
`text_to_text.py`'s `encode_to_state` pipeline before the decoder sees
`state`.

## Round 1 — `RoutingLogic.state_rezero`

**Evidence**: once `EncCombine.py`'s `HybridLinearEncoder` was confirmed
fully inert (exact identity function at init, see
`CHANGELOG_EncCombine.md` Round 3) and `AdaptiveAttentionPooling`'s own
partial degradation was isolated (Round 4), a `diagnose_state_collapse.py`
trace gave the first-ever honest read on this module:
`state_encoder`'s own output collapsed the within/across-source gap from
a still-meaningful 0.0516 (post-pooling) down to 0.0003 — by far the
largest single remaining drop anywhere in the pipeline.

**Why this wasn't surprising in hindsight**: `state_encoder` is
`nn.TransformerEncoder(nn.TransformerEncoderLayer(...), num_layers=2)` —
the exact same kind of standard pre-LN, self-attention + FFN,
residual-connection transformer stack that `EncCombine.py`'s own
full-attention anchor layers turned out to collapse under (see
`CHANGELOG_EncCombine.md` Round 3), despite looking architecturally
unremarkable. Trained under the same original collapse dynamics, there
was no particular reason to expect this one to have escaped it.

**Change**: added
`self.state_rezero = nn.Parameter(torch.zeros(1))` and changed
`forward`'s `state = self.state_encoder(state)` to
`state = state + self.state_rezero * (self.state_encoder(state) - state)`.
`nn.TransformerEncoder` is a built-in, opaque multi-layer module with no
per-sublayer hook the way `LinearAttentionBlock` has its own internal
gate, so this wraps its *entire* contribution as one unit (gates the whole
2-layer stack's net effect relative to its own input) rather than gating
each of its 2 internal layers separately.

**Verified**: locally — `state` confirmed exactly unchanged at init
(`torch.allclose` true, max abs diff 0.0); gradient flows through
`state_rezero`.

**Confirmed on the real checkpoint**: the next real-GPU trace
(`diagnose_state_collapse_slurm-4795025.out`) showed stage 4
(`router_state`) bit-for-bit identical to stage 3 (`pooled_combined`) —
`0.2892/0.2391/0.0501` both — confirming `state_encoder` now contributes
nothing extra, and that whatever gap survives pooling now survives all
the way to `state` unchanged.

## A checkpoint-safety note (not a change to this file's logic)

Adding `state_rezero` is a new parameter, which breaks `strict=True`
loading of the real `t2t_stage1_router_*.pt` checkpoints (18-31 real
epochs of training). This is handled on the `text_to_text.py` side (see
`CHANGELOG_text_to_text.md`'s `_is_schema_mismatch`/
`_load_weights_tolerant` entry) — `RoutingLogic.load_weights`'s existing
`strict` parameter is what that fallback mechanism uses; nothing in this
file itself needed to change for that to work. Confirmed on a real run
(`slurm-4795025`): the schema-mismatch retry fired correctly for the
router checkpoint specifically (`"Missing key(s) in state_dict:
state_rezero"`), fell back to `strict=False`, and did not delete the file.

## Status as of this writing

Verified locally and confirmed on the real production checkpoint via
`diagnose_state_collapse.py`. Not yet verified on a real training run
(whether `state_rezero` stays well-behaved as it's trained, rather than
reopening into a bad regime the way `EncCombine.py`'s gates did) — that's
part of what `text_to_text.py`'s new `gate_scale_summary` diagnostic
(`CHANGELOG_text_to_text.md`) is tracking going forward.

## Round 2 -- `FixedSequenceRouter`: the educational agent as the same model with only the router swapped (2026-10-18)

**Why**: the educational agent always reasons first and then answers, so its expert choice need not be learned. The first version of this (a separate `EducationalAgentModel` plus its own registry class, Round 1 of `CHANGELOG_FixedSequence.md`) was replaced at the user's request: the agent is the same `OverallModel.MultimodalModel` (same encoders, combine, registry, experts and loop), and the only component that differs is the router in this file.
**Rule** (as specified): the expert at position k of the sequence has the constant embedding `k * ones(route_dim)`; the router's vector at step Ctr (0, 1, 2 within one response) is `Ctr * ones(route_dim)`; the registry takes the nearest embedding by Euclidean distance (cosine is undefined for the all-zeros vector). The sequence is `("reasoning", "text_output", "eos")`: reasoning zeros, text ones, and eos twos, so the loop that `MultimodalModel.forward` already has ends the response at step 2 instead of needing a special case.
**Changes** (`models/Logic.py`; defaults unchanged):
- `RoutingLogic.refine_state(state)`: the state half of the router (2-layer transformer behind the ReZero scalar), factored out of `forward` with identical results (test against the committed version).
- `FixedSequenceRouter(RoutingLogic)` and `createFixedSequenceRouter(dim, order)`: same modules and weight names as `RoutingLogic` (a learned router's checkpoint loads into it, strictly). `forward(x, turn=0)`: at turn 0 `x` is the combined latents and the state is computed exactly as the learned router does; at later turns `x` is the state the previous expert returned and passes through unchanged, so the reasoning expert's work reaches the text expert. Called with only `x` (as the training scripts do) it is turn 0. The learned routing head is unused. Class flags `takes_turn` and `carries_state` tell the model how to call it.
- `configure_registry(registry)`: sets the registry's `compare_fn` to the negative Euclidean distance, writes the constant embeddings (experts outside the sequence, such as `local_mem`, get `1e6 * ones` so they are never selected), makes them non-trainable, and registers itself in `registry.after_load` so the constants come back after any `load_weights` (a learned registry's checkpoint would overwrite them). The router keeps the registry as a plain attribute, not a submodule, so its parameters are not listed twice.
- `euclidean_score`, `DEFAULT_SEQUENCE`, `FAR_EMBEDDING`.
**Verified**: `test_fixed_sequence.py` (25 tests): weights and state dict identical to the learned router; turn 0 equals the learned router's state with a zero vector; later turns pass the state through with `Ctr * ones`; the refactored `RoutingLogic` equals the committed version bit for bit; constants for reasoning, text, eos and the far expert; each step selects its expert for batch sizes 1 and 3; the far expert is never selected; no gradient reaches the embeddings; a learned registry's checkpoint loads and the constants come back; the real loop with spy experts runs reasoning, text_output, eos in that order with the text expert receiving the reasoning expert's output; the learned model's loop still calls its router the old way; removing an expert keeps the constants; weights round trip.
**Not verified**: a trained agent (nothing is trained for it yet).
