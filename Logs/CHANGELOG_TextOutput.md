# Changelog: models/Experts/TextOutput.py

Covers the decoder's architecture variants added for the offline collapse tests.
The default architecture is unchanged, and no existing checkpoint's state-dict
keys change. Other modules' changes are in their own changelogs
(`CHANGELOG_text_to_text.md`, `CHANGELOG_collapse_fix_harness.md`).

## Round 1 -- two offline-test variants, both OFF by default

**Why**: the collapse investigation's next step (see `CHANGELOG_collapse_fix_harness.md`
Round 14). The decoder's output logits run to tens of nats of confident error, and
the FFN branch's output norm (about 1450) dominates the residual stream (14 to 36).
Two directions were proposed to test this offline before any cluster run:
1. a zero-init ReZero gate on the decoder FFN, the mechanism that fixed the
   encoder's inert gates;
2. a soft cap on output logits, `c * tanh(logits / c)`.

**Change** (`TextOutputExpert`, `createTextOutputExpert`):
- `createTextOutputExpert` reads `T2T_DECODER_FFN_GATE` (`"1"` enables) and
  `T2T_DECODER_LOGIT_CAP` (a float enables the cap). Unset means the default
  architecture, exactly as before.
- `TextOutputExpert.__init__` takes `ffn_gate: bool = False` and
  `logit_cap: Optional[float] = None`.
- FFN gate: a scalar `ffn_gate` parameter, zero-init, applied as a forward hook on
  `decoder_layer.linear2`, so the FFN branch contributes nothing at init and the
  network learns how much to let through. The gate is a new state-dict key only
  when enabled; loading a default checkpoint into a gated expert needs the
  tolerant loader (already in place: `_load_weights_tolerant`).
- Logit cap: a forward hook on `output_proj` returning `cap * tanh(output / cap)`.
  The hook attaches to the module, so every call site is covered, including the
  free-run generation path in `forward()`. The tied embedding is unchanged.
- Both use hooks rather than wrapper modules, so state-dict keys do not change.
  Hook order matters: the cap hook is registered at construction, before the pos0
  diagnostic hooks, so `pos0_diagnostics`' `text_out` sees the capped logits.

**Verified** (`test_decoder_variants.py`, venv with pinned datasets): 16/16 OK.
- defaults: no gate parameter, state-dict keys match the baseline, and the env-off
  factory equals the default;
- gate: zero-init scalar; adds only the `ffn_gate` key; zero gate silences the FFN
  branch; gradient reaches the gate;
- cap: logits bounded by the cap (inclusive, since tanh saturates to exactly 1.0
  in float32); near-identity for small logits; tied embedding untouched.

**Not verified**: whether either variant changes the collapse. That is what the
local arms test (see `CHANGELOG_collapse_fix_harness.md`, Round 15).

## Round 2 -- scaled embedding init (T2T_DECODER_EMB_INIT=scaled, default off)

**Why**: CE was 35 to 110 nats in every decoder arm, against 10.4 for a uniform guess, from step 50 on. `nn.Embedding` starts at N(0, 1).
The output layer is tied to it, and the decoder's final states have norm about sqrt(d). At d_model 1024 with random states, initial
logits had std 24 and max |logit| 500, and CE on random targets was 465. With N(0, d^-0.5): logit std 0.99, CE 23.

**Change**: `emb_init_scaled` (constructor flag), set by `T2T_DECODER_EMB_INIT=scaled` in `createTextOutputExpert`; default unchanged.
Re-initializes the tied embedding to N(0, d^-0.5) and zeroes the PAD row. State-dict keys unchanged.

**Verified**: `test_decoder_variants.py` 28 of 28 OK (default std 1.0; scaled std d^-0.5, PAD row zero, still tied; initial logits 5x smaller or more).
A 2-step CPU harness smoke with the flag on: val loss 19.5 at step 2 (earlier arms were about 51 at step 100), `[STATE-USE]` prints.
**Not verified**: whether it changes the collapse. That is the new arm.

## Round 3 -- cross-attention output scale (T2T_DECODER_XATTN_SCALE, default off)

**Why**: in the embedding-init arm (Round 24 of the harness changelog) cross-attention output still varied at step 1500 (`xattn` 0.27) but the state's
contribution was 0.008 at `ffn_in` and 0.0007 at `norm3`. The decoder layer is post-norm (`x = norm2(x + xattn(x))`), so a small cross-attention
output next to a large constant self-attention residual would be normalized away. This tests that hypothesis: multiply the cross-attention output by a constant.

**Change**: `xattn_scale` constructor argument, set from `T2T_DECODER_XATTN_SCALE` in `createTextOutputExpert`; a forward hook on `decoder_layer.multihead_attn`
returns `output[0] * scale`. No new parameters; state-dict keys unchanged. Default unchanged.

**Verified**: `test_decoder_variants.py` 32 of 32 OK (scale multiplies the output, default has no hook, keys unchanged, full forward finite).
A 2-step CPU harness smoke with `EMB_INIT=scaled`, `XATTN_SCALE=4`, `FFN_GATE=1` together runs and prints `[STATE-USE]`.
**Not verified**: whether it changes input dependence. That is the new arms.

## Round 4 -- causal ACT / BAR: the decoder no longer sees the answer it predicts (default on)

**Why**: every decoder experiment since Round 15 of the harness changelog showed low teacher-forced loss, a state-use gap that died, and garbage free-run output. A direct causality test found the cause.
With `max_recursive_steps >= 2` (production: 6) the decoder was not causal:
- `BlockAttentionResidual.forward` used `h.mean(dim=1)` as its query and the residuals of all positions as keys and values, then added one vector to every position.
- `ACTModule.forward` computed the halting probability from `h.mean(dim=1)`, and `_recursive_decode` used it as a weight on every position.
On a random-init expert, changing only the second target token (under teacher forcing, the gold first answer token) changed the position-0 logits by 13.7 (13.6 at 6 steps) and the worst prefix mismatch
(full forward vs prefix-only forward, which is exactly what generation computes) was 16 to 18 logits; with 1 step both were 0. So the training and `validate()` loss saw the answer, the decoder had no need for the state,
and generation, where later positions do not exist, got an untrained function. The same module is called by `image_to_text.py`, `ocr_to_text.py` and `reasoning_to_text.py`.

**Change**:
- `ACTModule.forward(h, per_position=False)`: `per_position=True` returns `[B, S]` from each position's own hidden state.
- `BlockAttentionResidual.forward(h, residual_stack, causal=False)`: `causal=True` uses a per-position query and attends only to that position's own residuals from earlier recursion steps (`[B*S, K, D]`).
- `TextOutputExpert._recursive_decode_causal` (new): halting state (`accumulated`, `remainder`, `halted`, `ponder`) is per position; `ponder_cost` is returned as `[B]` (mean over positions of steps taken), so the callers'
  `ponder_cost.mean() / max_recursive_steps` is unchanged in shape and range.
- Constructor `causal=True` (default) and `act_epsilon`; `createTextOutputExpert` reads `T2T_DECODER_CAUSAL` (`0` restores the leaky path, for comparison only), `T2T_DECODER_DROPOUT`, `T2T_DECODER_ACT_EPS`,
  `T2T_DECODER_RECURSIVE_STEPS`. No new parameters: state-dict keys are identical and old files load (but a decoder trained with the leak is not a meaningful starting point).

**Verified** (`test_decoder_variants.py`, 61 of 61 OK; `TestCausalDecoder` has 9 tests): later tokens do not change earlier logits at 1, 2 and 6 steps (below 1e-4); prefix consistency at every position for 2 and 6 steps
(about 1e-5 measured); the old path still leaks (documents the bug); keys identical and old weights load; `ponder_cost` shape `[B]` and within 1 to max steps; gradients reach `bar.query_proj` and `act.halt_proj`; generation runs; factory env controls.

**Not verified**: speed and memory of the per-position BAR at full size; whether the decoder now learns to use the state (the gate run and stage 0 test that).
**Consequences**: all earlier decoder results and the old stage-1 checkpoints are invalid for decoder conclusions; `val_loss` before and after this change is not comparable.

## Round 5 -- bolted-on layers, token-memory attention and a KV cache (all opt-in; the default decoder is bit-identical)

**Why**: the planned direction is that the reasoning module does the iterating and this decoder becomes a language head that verbalizes: short answers for math, long ones for prose (asqa targets: median 90 tokens, p90 157, p99 246). That asks three things of it: capacity that can grow without discarding the stage-1 result, a way to read exact input tokens (numbers, names) that the pooled state of at most 128 cells may blur, and generation that stays affordable at 256 tokens.
**Changes** (`models/Experts/TextOutput.py`; read by `createTextOutputExpert`):
- `T2T_DECODER_LAYERS=n` (default 1). Layer 0 is the existing `decoder_layer` (same name, same weights, same hooks). Layers 2..n are `ExtraDecoderLayer`s in `extra_decoder_layers`: a standard post-norm `nn.TransformerDecoderLayer` (16.8 M parameters each) behind a ReZero scale, `y = x + scale * (layer(x) - x)`, with `scale` starting at 0. At initialization the stack is therefore exactly the 1-layer decoder: a trained checkpoint loads into it (missing keys only, through the existing `strict=False` retry in `_load_weights_tolerant`) and gives the same outputs bit for bit, and the new layers are learned from there. With 1 layer the empty `ModuleList` adds no state_dict keys.
- `T2T_DECODER_TOKEN_MEMORY=1` (default 0). `GatedTokenMemory` (4.2 M): cross-attention from every decoder position to the encoder's token-level output, `h + gate * (norm(h + attn) - h)` with `gate` starting at 0 (again the identity at initialization). The memory is read from `state.token_memory`, which `text_to_text.encode_to_state` attaches when the same variable is set (Round 23 there), so no function signature changed. It is the input text's own encoding, never the target, so it opens no leak.
- `T2T_DECODER_KV_CACHE=auto|1|0` (default `auto`). Generation feeds only the newest token and reuses the earlier positions' keys and values (`cached_decoder_layer_step`, `_decode_position_cached`); `auto` turns it on above `KV_CACHE_AUTO_ABOVE = 48` requested tokens, so stage-1 evaluations (32 tokens) keep the full recomputation they always had and stage 2's long outputs get the cache. Causal decoder only (the old pooled ACT/BAR cannot be cached and keeps the old path). With more than one recursion step every step still runs for every position (a later position attends this position's state at every step, so those states must exist even after its own ACT has halted); halting weights are applied exactly as before, so only the early-exit saving is given up, and there is none for the current 1-step winner.
- `models/OverallModel.py`: `MultimodalModel(max_output_len=256)` replaces the hard-coded `max_seq_len=20`, which cut every answer of the assembled model at 20 tokens (training never used it: it passes `max_length` itself).

**How the collapse fixes carry over to layers 2..n** (the question "are they just bolted on, and do the fixes apply?"):
| element | on the added layers |
|---|---|
| causal per-position ACT / BAR (Round 4) | inherited: they wrap the whole layer stack inside the recursion loop, and the extra layers use the same causal mask; tested for no leak with 3 layers, 2 recursion steps and token memory |
| FFN ReZero gate (Round 1, `T2T_DECODER_FFN_GATE=1`, in the stage-0 winner) | each extra layer gets its own zero-initialised `ffn_gate` on its feed-forward output (the layer-0 gate keeps its name `ffn_gate`) |
| cross-attention gain (Round 3, `T2T_DECODER_XATTN_SCALE`) | the same constant gain is attached to each extra layer's cross-attention |
| scaled embedding init, logit cap (Rounds 1, 2) | act on the embedding and the output only; unchanged |
| dropout, ACT epsilon | the same values are passed to the new layers |
| decoder learning-rate scale, gradient clip | the decoder's parameter group is `expert.parameters()`, so the new parameters are in it; the clip is global |
| ReZero in `combine` and the router | encoder side; unchanged |
| new: the layer-level ReZero scale | the added layers start as identity rather than as random layers |
The two zero-initialised gates in an added layer (scale and FFN gate) do not stall learning: at zero the scale receives gradient and the inner weights do not, and once the scale has moved they do (test `test_rezero_gradients`); Adam's step size does not depend on the gradient's magnitude, so the small gradients at the start do not slow the inner weights down (reasoning, not measured here). Hooks on the extra layers are bound methods, not lambdas, so a deep copy of the model rebinds them to the copy (test `test_deepcopy_rebinds_the_hooks_to_the_copy`; the layer-0 hooks are the old lambdas, unchanged).

**Verified** (`test_decoder_layers.py`, 22 tests, plus the 67 of `test_decoder_variants.py`):
- Defaults unchanged (a one-off script, not a committed test, because it needs a copy of the old file): for the stage-0 winner's configuration and for plain defaults, the new `TextOutput.py` and a copy of the previous one have identical state_dict keys, and bit-identical teacher-forced logits, ponder cost, greedy text and updated state when given the same weights.
- Identity at initialization for 1, 2 and 3 recursion steps with and without the FFN gate; token memory likewise.
- The added layers do change the function once their scales are opened; gradients reach the scales, the token-memory gate and the memory itself.
- The cache gives the same results as the full pass: logits within 2e-4 over a grid of 1, 2, 3 recursion steps x 1 and 3 layers x token memory on/off x FFN gate on/off (and with the memory lookback and the cross-attention gain), identical ponder cost, and generation (text, log-probability, updated state, ponder cost, geometric confidence) equal with and without the cache, including the EOS stop. The tests also run on CUDA when it is present.
- Measured at the real width (d = 1024, 32,000-token vocabulary, CPU, random weights, EOS suppressed so every run takes the full length):
| 1 layer | 64 tokens | 128 | 256 |
|---|---|---|---|
| generation time, full / cached | 0.6 / 0.4 s | 1.3 / 0.8 s | 3.1 / 1.5 s |
| activations saved for backward in one REINFORCE rollout, full / cached | 0.32 / 0.07 GB | 1.21 / 0.18 GB | (about 4.8, extrapolated) / 0.50 GB |
| 4 layers | 64 tokens | 128 | 256 |
| generation time, full / cached | 1.4 / 0.7 s | 3.2 / 1.5 s | 7.9 / 3.1 s |
| activations saved for backward, full / cached | 1.21 / 0.24 GB | 4.64 / 0.62 GB | (about 18.5, extrapolated) / 1.78 GB |
The full path grows quadratically in the length and the cache linearly, so at 256 tokens a 4-layer rollout would need about 18 GB per row without the cache. (The extrapolations assume the quadratic growth seen between 32 and 128 tokens.)
- A real 1024-wide model built through `build_model` with 3 layers and token memory: 101.0 M parameters in the decoder (63.2 M + 2 x 16.8 M + 4.2 M), finite loss, gradients at both kinds of gate and into `combine.encoder`.
- A 4-step CPU run of the real training harness (`collapse_fix_harness.py`) with `T2T_DECODER_LAYERS=2`, `T2T_DECODER_TOKEN_MEMORY=1`, `T2T_DECODER_KV_CACHE=1` and a 384-word logi_glue cap completes: training steps, free-run evaluation, per-source report and state-use gap all run.
**Not verified**: any effect on accuracy (the layers, the token memory and the cache change nothing until trained; whether they help is for the stage-2 experiments to answer); CUDA speed and the cache on the cluster's torch 2.0.1 (the cache uses `F.scaled_dot_product_attention`, which exists from 2.0; run `python test_decoder_layers.py` once on a GPU node); the cache with the old non-causal path (not supported, falls back).
**Usage**: `T2T_DECODER_LAYERS=4 T2T_DECODER_TOKEN_MEMORY=1` in the environment of a stage-2 run (with `T2T_STAGE2_TAG`, `CHANGELOG_text_to_text.md` Round 23, so variants do not share weights).
