# Changelog: text_to_text.py

The main training script for the collapse investigation (see
`CHANGELOG_EncCombine.md` for the architectural side of this). Two prior
real-scale fixes (P1.1/P1.2: decoupling anti-collapse coefficient ramps
from `total_steps`, raising `scheduled_sampling_prob`; P2.2: a batch-local
supervised-contrastive term on `decoder_diversity_loss`) both failed to
move `unique_pred_fraction` off its 0.003-0.005 floor before this file's
entries below begin. This file is where every diagnostic that eventually
localized the collapse lives, and where the two concrete fixes it led to
(the `EncCombine.py`/`Logic.py` architecture changes, and this file's own
`encoder_koleo_loss`) get exercised during real training.

## Phase 0 — cheap diagnostics (before any architecture change)

Added three things, all aimed at answering "is this an upstream
(encoder/combine) collapse, or a downstream (decoder ignores a healthy
state) one" before guessing at another fix:

1. **Logged `koleo_loss`'s value** for the first time in the
   `global_step % 50` print/wandb block inside `train_stage` (and mirrored
   in `collapse_fix_harness.py`) — it had been `backward()`'d every
   optimizer step but never actually logged, so "is state itself
   collapsing" was previously unanswerable without an ad-hoc probe.
2. **Added a cross-source `state` similarity diagnostic** inside
   `evaluate_rewards`: pools each sampled row's `state`
   (`state.mean(dim=1).squeeze(0)`), groups by source, and reports mean
   within-source vs. across-source cosine similarity. Refactored the
   computation out into a standalone `_pairwise_state_similarity(pooled,
   sources)` helper so `diagnose_state_collapse.py` could reuse the exact
   same logic later instead of a second hand-copied version drifting from
   it. `evaluate_rewards`'s return signature changed from 3 values to 4
   (`rewards, unique_pred_fraction, precision_recall, state_similarity`)
   — updated both call sites in `train_stage` (the periodic eval-step
   block and the end-of-epoch block) and `collapse_fix_harness.py`'s call
   site.
3. **Fixed `gate_health`'s dropout-mode confound**: it used to run
   whatever mode the caller left the model in, which at its real call site
   (right after `evaluate_rewards`, which itself restores `train()` before
   returning) meant gate stats were measured with dropout *on*, while the
   actual collapsed generations this diagnostic exists to explain come
   from `evaluate_rewards`'s own `model.eval()` pass. Now explicitly forces
   `eval()` before reading gate stats and restores the caller's original
   mode afterward.

**Verified**: the new `state_similarity` logic unit-tested in isolation
(collapsed/clustered/single-row/single-source synthetic cases) before
trusting it on a real run.

**Result** (`slurm-4789538`/`slurm-4789549`/`slurm-4789547`, short
diagnostic harness runs): `state_sim_within` ~= `state_sim_across` ~= 1.0
at every checkpoint — conclusive confirmation of upstream state-collapse,
motivating the architecture investigation in `CHANGELOG_EncCombine.md`.

## Checkpoint-safety fix (`_is_schema_mismatch` / `_load_weights_tolerant`)

**Why**: the architecture fixes in `CHANGELOG_EncCombine.md`/
`CHANGELOG_Logic.md` all add new parameters to `combine`/`router`. Before
this fix, `_warm_start` (inside `build_model`) and
`_load_weights_with_fallback` (used by `train_stage`'s mid-run resume
path) both treated *any* `load_state_dict` failure as file corruption and
deleted the offending checkpoint — which would have silently destroyed
the real `t2t_stage1_combine/router_*.pt` checkpoints (18-31 real epochs
of training) the very first time either function tried to warm-start from
them under the new architecture.

**Change**: added `_is_schema_mismatch(e)` — checks whether a
`RuntimeError` is `load_state_dict`'s own "Missing key(s)"/"Unexpected
key(s)" message (an architecture change) rather than genuine corruption —
and `_load_weights_tolerant(module, path, device)`, which tries a strict
load first and, only on a genuine schema mismatch, retries with
`strict=False` (keeping every matching weight, leaving new parameters at
their fresh-init value) instead of deleting the file. Both
`_load_weights_with_fallback` and `_warm_start` now route through this
helper.

**Verified**: locally, by building a real `EncodingCombination`/
`RoutingLogic`, stripping the new keys from a saved state_dict to simulate
an "old" checkpoint, and confirming `strict=True` raises the expected
message, `_is_schema_mismatch` catches it, and `strict=False` succeeds
without raising.

**Confirmed on real runs**: every subsequent `diagnose_state_collapse.sh`
run against the real `t2t_stage1` checkpoints logged the expected
`"...'s schema doesn't match the current architecture (...); retrying
with strict=False..."` message and successfully warm-started — the
checkpoints were never deleted across any of the architecture-change
rounds in `CHANGELOG_EncCombine.md`/`CHANGELOG_Logic.md`.

## Phase 2 diagnostics support — `encode_to_state(..., return_encoder_memory=False)`

Added alongside the existing `return_gate_logits` option: when
`return_encoder_memory=True`, calls `model.combine(encodings,
return_memory=True)` (see `CHANGELOG_EncCombine.md` Round 5) and also
returns `combine.encoder`'s own pre-pooling output. Used by
`diagnose_state_collapse.py`'s multi-stage trace and, later, by this
file's own `encoder_koleo_loss` term (see below). Default `False` on both
flags keeps every existing call site's plain-tensor return untouched.

## `gate_scale_summary(model)` — tracking the ReZero gates during training

**Why**: a real harness run (`slurm-4795036`) with the full architecture
fix in place showed something genuinely new: `state_sim_within/across`
and `unique_pred_fraction` recovered to real, healthy values early in
training (first time ever, in this whole investigation) but then
*repeatedly relapsed* into collapse over the following ~7000 steps,
despite every anti-collapse coefficient fully ramped. Leading hypothesis
going in: the ReZero gates added in `CHANGELOG_EncCombine.md`/
`CHANGELOG_Logic.md` reopened back into the same collapse-inducing
contribution they were built to silence at init.

**Change**: added `gate_scale_summary(model)` — reads the current
absolute value of every ReZero gate (`LinearAttentionBlock.residual_scale`
x8, `HybridLinearEncoderLayer.ffn_residual_scale` x10,
`HybridLinearEncoderLayer.attn_residual_scale` x2,
`AdaptiveAttentionPooling.ffn_residual_scale` x1, `RoutingLogic.
state_rezero` x1), grouped by role (`linear_attn_mean`, `linear_ffn_mean`,
`full_attn_mean`, `full_ffn_mean`, `pool_ffn`, `router_state`) rather than
all 22 individually. Wired into the same `global_step % 50` print/wandb
block as `koleo`, mirrored in `collapse_fix_harness.py`.

**Verified**: locally, against real `EncodingCombination`/`RoutingLogic`
instances — all-zero at init, correctly reflects each group's mean once
gate values are manually set to simulate "opened" gates.

**Result** (`slurm-4800583`, a 3000-step run with denser 150-step eval):
**ruled out the leading hypothesis.** At the first real collapse episode
(step 900), every gate was still under 0.07 — nowhere near "reopened."
Gate values did jump somewhat around the worst episode (step ~2100:
`gate_full_attn` 0.02->0.04, `gate_pool_ffn` 0.01->0.037) but then
flattened and stayed flat for the rest of the run while the collapse
itself persisted at similar severity. The same small gate magnitude
corresponded to healthy state early in training and collapsed state later
— meaning gate *magnitude* doesn't track collapse severity. Real
conclusion: the underlying, still-trainable layer weights behind a small
gate can themselves drift toward a collapse-inducing direction, since
nothing was directly regularizing them — every existing anti-collapse
term acts on `state`, several layers downstream of `combine.encoder`'s
own output. This directly motivated `encoder_koleo_loss` below.

## `encoder_koleo_loss` (via `HYPERPARAMS["reward"]["encoder_koleo_coef"]`)

**Change**: in `train_stage`'s batch-boundary block (and mirrored in
`collapse_fix_harness.py`), each row's `encode_to_state(model, r["input"],
return_encoder_memory=True)` call now also yields `combine.encoder`'s own
pre-pooling output, pooled the same way as `state`
(`.mean(dim=1).squeeze(0)`). Reuses the existing `koleo_loss` function
directly (it's already generic over any batch of embeddings) rather than
writing a new loss — just a new call site, `koleo_loss(torch.stack(
pooled_memories, dim=0))`, with its own coefficient
(`encoder_koleo_coef`, started at `1.0`, matching `koleo_coef`'s own value
since there's no tuning data yet to justify a different weight) added
into `batch_term_loss` alongside the existing `koleo`/`contrastive` terms.
Also added to the periodic print/wandb log.

This is the direct fix for the gate-logging finding above: a diversity
pressure that acts *directly* on `combine.encoder`'s own output, not
several layers downstream of it, so the underlying layer weights have an
undiluted incentive to stay diverse as training proceeds — something
nothing in this file did before.

**Verified**: locally — confirmed `koleo_loss` (reused, not reimplemented)
gives the expected healthy-negative value on genuinely diverse synthetic
"memory" vectors and the expected large-positive value on near-identical
ones, matching the exact mechanism `EncCombine.py`'s `return_memory` was
built to expose.

**Result** (`slurm-4829152`, the first real run with `encoder_koleo_coef`
active): real, measurable success, with a caveat. `encoder_koleo` itself
ran elevated (0.5-1.8, not healthy but not fully collapsed) for the first
~4000 steps, then settled into the healthy range (-0.1 to -0.3) for a long
stretch (~step 4200-7000) — confirming the term does what it was built
for. It still spiked back up twice near the end (step 7100-7200: +1.0/
+1.1; step 8000: +2.1), so not a complete fix. More importantly: **at
step 5100, `encoder_koleo` was healthy (-0.2254) while `state_sim_within/
across` was fully collapsed (0.985/0.980).** With the encoder confirmed
healthy at that point, the remaining collapse had nowhere left to hide
except `combine.pool`/`router` — directly motivating `pool_koleo_loss`
below. Qualitatively, the run also looked very different from every prior
one: the decoder's dominant failure mode shifted from full-length
repeated-token loops (`"management"x32` etc., the norm in every previous
run) to short, fluent, plausible single words (`"Terry"`, `"Peter"`,
`"neutral"`, ...) — including two genuine `reward=1.000` hits, the first
in this whole investigation. But `unique_pred_fraction` itself barely
moved (still 0/10 final checkpoints above the harness's 0.02 pass bar) —
several checkpoints showed the exact same word (often `"True"`) printed
for `logi_glue`/`trivia_qa`/`nq_open` samples simultaneously, i.e. the
same "same output regardless of input" collapse, just wearing a more
fluent default than before. This motivated `most_common_pred_fraction`
below.

## `pool_koleo_loss` (via `HYPERPARAMS["reward"]["pool_koleo_coef"]`)

**Why**: see the `encoder_koleo_loss` result above — once the encoder is
confirmed healthy, state can still fully collapse, meaning `combine.pool`
(`AdaptiveAttentionPooling`) and/or `router` are still only protected
architecturally (the ReZero gates in `CHANGELOG_EncCombine.md`/
`CHANGELOG_Logic.md`), not with any direct training-time diversity
pressure the way the encoder now has.

**Change**: `encode_to_state(..., return_encoder_memory=True)` now returns
a 3-tuple (`state, memory, combined`) instead of 2 — `combined` (combine
.pool's own output) was already computed by every call path regardless of
this flag, so this is free (no extra forward pass). Updated both call
sites (`train_stage`'s batch-boundary block, `collapse_fix_harness.py`'s
mirror) to collect `pooled_pools` alongside `pooled_states`/
`pooled_memories`, and added `pool_koleo = koleo_loss(torch.stack(
pooled_pools, dim=0))` with its own coefficient (`pool_koleo_coef`,
started at `1.0`, same reasoning as `encoder_koleo_coef`) into
`batch_term_loss`. Also added to the periodic print/wandb log.

**Verified**: locally — confirmed `combined` returned under
`return_memory=True` is bit-identical to a plain call's `combined` once
dropout is disabled (`model.eval()`); the two calls differ under
`model.train()` purely because of dropout's own run-to-run randomness,
not because of anything wrong in the new plumbing.

**Result** (`slurm-4829741`): **regressed**, and the regression is now
traced to this term — see "Regression review" below. Coefficient set to
`0.0` (value still computed and logged).

## `most_common_pred_fraction` (in `evaluate_rewards`)

**Why**: see the `encoder_koleo_loss` result above — `unique_pred_fraction`
alone can't distinguish "32 distinct wrong answers out of 200" from "199
copies of one fluent default word plus 1 different one." Both read as the
same low number, but `slurm-4829152`'s sample log showed the second case
specifically (the same word printed across all three sources at a single
checkpoint) — a real, different-in-kind collapse signature this file had
no way to surface on its own before.

**Change**: `evaluate_rewards` now also returns `most_common_pred_fraction`
(fraction of the sampled predictions equal to the single most frequent
one, via `collections.Counter`) — return signature changed from 4 values
to 5 (`rewards, unique_pred_fraction, most_common_pred_fraction,
precision_recall, state_similarity`). Updated all three call sites (both
in `train_stage`, one in `collapse_fix_harness.py`) and added to both the
periodic print lines and the wandb/JSONL logs.

**Verified**: locally, with synthetic prediction lists — 200 fully
distinct answers gives `most_common_pred_fraction=0.005` (correctly low);
199-copies-of-one-answer gives `0.995` (correctly high); a case
constructed to have a similarly-low `unique_pred_fraction` either way (32
evenly-split clusters vs. one dominant cluster) is cleanly distinguished
by `most_common_pred_fraction` (0.031 vs. 0.995) even when
`unique_pred_fraction` alone is less clear-cut.

**Not yet verified on a real training run.**

## Regression review (`slurm-4829741`) — `pool_koleo` disabled, common-mode diagnostic added

**What regressed**: compared with `slurm-4829152` (same code minus
`pool_koleo_loss`/`most_common_pred_fraction`), early state diversity was
worse at the first validation points (step 300 state koleo +0.52 vs
−0.16; state_sim_within 0.75 vs 0.21), and `most_common_pred_fraction`
sat at exactly 1.000 for most of the run (one answer, `"sesesese..."` then
`""` or `"True"`, across all three sources). Validation CE was lower than
before, so this is a diversity regression, not an overfitting one.

**Root cause (evidence, not guess)**: `pool_koleo` was numerically
duplicating `koleo`. In the log, while the router gate is near zero
(steps ≤ 1000), mean |koleo − pool_koleo| = 0.016 (e.g. step 50: 0.3254 vs
0.3252). Because `state = state_in + state_rezero·(T(state_in) − state_in)`
with `state_rezero ≈ 0`, `state ≈ combined`, so the two terms measured the
same geometry. Enabling `pool_koleo_coef=1.0` therefore doubled the
effective koleo pressure on the pooled representation exactly where the
regression appears. The gap only grows (mean 0.12 after step 1000) once the
router gate opens to ~0.05–0.10, at which point the two terms stop being
redundant — but by then the early dynamics had already been pushed.

**Change**: `HYPERPARAMS["reward"]["pool_koleo_coef"]` 1.0 → 0.0 (with a
comment giving the evidence). The term is still computed and logged, so
its value remains a live diagnostic; only its gradient is removed. No
structural code removed. Re-enable only if it is made genuinely independent
of the state path.

**Caveat**: single-seed comparison. Model init is not seeded in the
harness, so the 4829152-vs-4829741 difference could partly be init
variance. The mechanistic duplication (0.016 mean gap while the router
gate is small) does not depend on that and is the basis for the change.
A short A/B (same seed, pool_koleo on vs. off, ~1000 steps) would settle
the init question.

**Open issue, not changed here — `encoder_koleo` stuck in the collapsed
range.** In the same run `encoder_koleo` sat at +2.2 to +2.8 for ~2000
steps (≈ steps 4100–6000) even with `encoder_koleo_coef=1.0` active, while
the final-state koleo was healthy (≈ −0.2). A plausible mechanism:
`koleo_loss` L2-normalizes its input, so its gradient scales as 1/|x|. If
mean-pooled encoder memory carries a large shared offset, the offset
dominates the norm and damps the gradient on the informative residual.
This is a hypothesis, not a finding, so the change is instrumentation only:

**New diagnostic — `common_mode_ratio(pooled)`**: norm of the batch-mean
vector divided by the mean per-row deviation norm. Verified locally: a
diverse batch gives 0.37; an offset-dominated batch gives 106. Logged per
step as `cm_memory` (encoder) and `cm_state` (final state) in both
`train_stage` and `collapse_fix_harness.py`. If `cm_memory` is large in the
steps where `encoder_koleo` is elevated, the next change is to centre the
batch before `koleo_loss` on the encoder path (the same idea as DINO's
centering). That should be applied only after the diagnostic confirms the
mechanism.

**Still open — decoder-side collapse, unrelated to the koleo terms.** Even
at checkpoints where state is source-differentiated (e.g. step 3900:
within 0.80, across 0.27), the decoder emits one constant answer for every
row. Outputs are mostly `""` (EOS at position 0) or `"True"`, and
`blank_w` had already ramped to 1.0 by step 3050 without eliminating the
empty outputs. This needs its own investigation of `compute_task_loss`'s
blank-answer penalty and the RL term; it is not addressed here.

## A/B result: `pool_koleo` on vs. off (`slurm-4829831` / `slurm-4829832`)

Same seed (0), same init, same data order, two arms. `pool_koleo_coef` was
0.0 in one and 1.0 in the other (set via `HARNESS_POOL_KOLEO_COEF`).

| step | arm | state_sim_within / across | koleo | pool_koleo | output |
|---|---|---|---|---|---|
| 100 | off | 0.48 / 0.33 | +0.22 | +0.23 | `importantly fumble Hutchinson...` |
| 100 | on  | 0.41 / 0.19 | +0.18 | +0.18 | `True` |
| 300 | off | **0.11 / 0.00** | −0.21 | −0.21 | `""` |
| 300 | on  | **0.78 / 0.75** | **+1.71** | **+1.70** | `""` |
| 500 | on  | 0.93 / 0.89 | +1.59 | +1.57 | `""` |

**Reading**: turning the pool term on reproduces the earlier regression at
the same step. `slurm-4829741` (pool on) showed 0.75 at step 300, and this
A/B arm shows 0.78. With pool off, state at step 300 is differentiated
(0.11/0.00). That matches the duplication explanation in the regression
review. Because both arms share a seed, the on/off difference is not init
noise for this seed. That is still one seed, so it does not rule out
init variance across seeds. A second seed would be needed for that.

**Second observation in the on arm**: `gate_salience_mean` sits near 1.0
(0.998 at step 300, 0.9975 at step 400, 0.99 at step 600) against 0.63 and
0.87 in the off arm. The salience gate saturates open with the pool term
on. This is the same saturation failure `salience_diversity_loss` was built
to guard against, so it is a second channel through which the duplicate
pressure does damage. Not addressed separately; it disappears with the
term disabled.

**Both arms** end on a constant output (`""`, `"True"`, or a repeated
token) at most validation points, so the decoder collapse is independent of
the pool term.

## Blank-output penalty widened to PAD/BOS/EOS (`compute_task_loss`)

**Why**: in the A/B, state is differentiated at step 300 in the off arm
(0.11/0.00) yet the decoder emits `""` for every row. The state-side
explanation is therefore ruled out for that output. Reading the code
shows the blank penalty was EOS-only. Verified against the real tokenizer
(`models/Encoders/multimodal_bpe.model`): ids 0 (PAD), 2 (BOS), and 3 (EOS)
all decode to `''`, and 1 (UNK) decodes to `' ⁇ '`. Greedy decoding starts
from `generated=[BOS]` and only stops on EOS. So an argmax of PAD or BOS
yields an empty output and keeps generating, and the old penalty never
touched it.

**Change**: `blank_penalty` now sums teacher-forced probability at position
0 over `[PAD_ID, BOS_ID, EOS_ID]`, gated by `gold_not_empty` (gold first
token not in that set). Same coefficient ramp
(`blank_answer_penalty_coef_*`), no new hyperparameter.

**Verified**: through the real `compute_task_loss` with a small real
`TextOutputExpert`: for gold `"Paris"` the penalty difference (coef 1 minus
coef 0) is 0.9951, equal to the summed PAD+BOS+EOS mass at position 0. For
gold `""` it is 0. The old EOS-only version would have returned roughly
P(EOS) ≈ 0 here, so it would not have registered most of this mass.

**Observation (random init, not trained)**: at init the position-0 mass
sits almost entirely on BOS (0.966). BOS is never a training target, so its
logit only moves through softmax normalization. A never-supervised special
id can therefore dominate the first decode step. Whether the same holds in
a trained model is the question the next run's `pos0` diagnostic answers.

## `pos0_diagnostics` — first-step argmax and special-id mass

**What**: `pos0_diagnostics(expert, states)` runs one teacher-forced step
with `[[BOS]]` for each state and reports the top argmax ids (counted over
the sample) and the mean probability on PAD, BOS, and EOS. It matches the
first iteration of greedy generation exactly, so it shows what generation
will emit before generation runs.

**Wired into**: `collapse_fix_harness.py`'s validation block only (100 rows,
eval mode, no grad). Logged as `pos0_top` / `pos0_mean_p` on the `[VAL]`
line and stored under `"pos0"` in the JSONL. Not yet wired into
`train_stage`'s periodic `[val]` print; that is a follow-up.

**Verified**: runs end to end on a small real expert
(`top_ids`, `mean_p` returned as expected).

**Not yet on a trained model.** The question for the next run is whether
`top_ids` is dominated by 0 or 2 (PAD/BOS). If it is, the widened penalty
is the right fix. If it is dominated by 3 (EOS), the empty outputs are real
EOS stops and the lever is elsewhere.

## Review of `slurm-4829926` (widened blank penalty + `pos0` diagnostic, pool off)

**Setup**: pool off, seed 0, widened penalty (PAD/BOS/EOS), `pos0` logged at
each validation point. Stopped by the 3.5-hour budget at 634 of 1000 steps.

**What `pos0` showed** (first greedy step, 100 rows per checkpoint):

| step | `pos0_top` (id → decoded word) | `pos0` special mass (PAD/BOS/EOS) | state_sim within/across |
|---|---|---|---|
| 100 | 3299 ×100 (`Highway`) | 0.000 | 0.48 / 0.20 |
| 200 | 25404 ×84, 31836 ×16 (`remedy`, `badges`) | EOS 0.007 | 0.40 / 0.00 |
| 300 | **3 (EOS) ×100** | **EOS 0.717** | 0.94 / 0.89 |
| 400 | 31941 ×100 (`I`) | EOS 0.079 | 0.56 / 0.39 |
| 500 | 28630 ×100 (`cardinal`) | 0.000 | 0.58 / 0.44 |
| 600 | 2303 ×38, 7965 ×31, 24277 ×18 | EOS 0.0005 | 0.40 / 0.22 |

The reward samples match these first tokens, so the diagnostic is reading
the right thing. `TextOutput.forward`'s first step is the same computation
as `teacher_forced_forward` with `[[BOS]]` and no memory, so the argmax is
the first emitted token, not an approximation.

**Three findings**:

1. **The EOS-start empty output is real and confirmed at step 300** (EOS
   argmax 100/100, mass 0.72). That matches the earlier empty outputs.
2. **PAD and BOS are gone at trained checkpoints** (mass 0.000 at every
   checkpoint). At random init BOS held 0.97 of the first-step mass, so
   the state is far from random init. Whether the widened penalty caused
   this is not separated out yet, since the same run changed both.
3. **The dominant failure is now a constant first content token that ignores
   state.** At steps 400 and 500 every row's argmax is the same token
   (100/100) even though state is differentiated (across-source 0.39–0.44).
   Each row then degenerates into repetition (`I I I...`, `cardinal ⁇ ⁇...`,
   `ictioniction ×N`). This is decoder-side: the state reaches the decoder,
   and the first step ignores it. The current losses act on the full
   distribution (`decoder_diversity_loss` repulsion on `probs0`), so the
   argmax can stay fixed while the tail moves. Not fixed yet.

**Regression signal**: at step 300 this run's state was collapsed (0.94/
0.89, koleo +1.19, cm_state 3.5), while the EOS-only pool-off run
`ab_off` (`slurm-4829831`, seed 0, same everything else) had 0.11/0.00.
That is the same step and the same seed. The only change is the widened
penalty, which is active from step 1 (blank_w is 0.21 at step 50), so
the divergence starts there. Among pool-off runs, the step-300 state is
healthy (`4829152`, `ab_off`) in two cases and collapsed in one (this).
It is one seed, so it is not proven causal. It may be chaotic sensitivity
to the first gradients rather than the penalty itself. The controlled test
is below.

**Change — switchable blank-penalty id set**: `HYPERPARAMS["reward"]
["blank_penalty_ids"]` (default `(PAD, BOS, EOS)`), read by
`compute_task_loss`. The harness override `HARNESS_BLANK_IDS=eos` restores
the original EOS-only penalty, so the A/B changes exactly one thing. Verified
through the real `compute_task_loss`: `all` gives the special mass 0.9951,
`eos` gives P(EOS) ≈ 0 for the same distribution.

**Next**: a controlled A/B of `eos` vs `all` (pool off, seed 0, ~600 steps,
`pos0` on). If `eos` reproduces `ab_off`'s healthy step 300 (≈0.11/0.00) and
`all` collapses as here, the widened penalty is the cause. The decoder's
constant-first-token issue (finding 3) is a separate problem. Its candidate
fixes are: regularize the first-step argmax or the top-1 margin directly
(not the full distribution), or a state-conditioned contrast on the first
step. Not implemented; needs its own round.

## `pos0_diagnostics` extended: state influence on the first token (`slurm-4830018`)

**Why**: the `det_a` run (`slurm-4830018`) showed the first-step argmax becoming
state-invariant by about step 200. The top-1 margin grows well past the
across-row spread of the top logit (`row_std/margin` falls from 0.50 at step 100
to 0.01–0.2 after). The state reaches the decoder but stops changing the
decision. A diagnostic was needed to tell whether the state is lost inside the
decoder's cross-attention or downstream of it.

**Change**: `pos0_diagnostics` now returns two more fields.
- `margin_mean`: mean top-1 minus top-2 logit at position 0.
- `row_std_top`: across-row std of the top-1 logit (for the modal argmax).
- `xattn_ratio`: norm of the across-row std of the decoder's first-step
  cross-attention output, divided by the norm of the mean query entering it. A
  forward hook on `expert.decoder_layer.multihead_attn` captures the first call
  for each state and is removed immediately after.

**Verified**: runs on a small real expert, returns all fields, and leaves no
hooks attached. The trained-decoder numbers from `bench/` are pending (the
background run is in progress; see `CHANGELOG_collapse_fix_harness.md` Round 12).

**Decision rule**: small `xattn_ratio` together with small `row_std/margin` →
the state is lost inside cross-attention (fix at the decoder input). Large
`xattn_ratio` with small `row_std/margin` → lost downstream of it (fix in the
FFN or final norm).

## `pos0_diagnostics` element-level extension (every TextOutput element)

**Why**: the cross-attention ratio (`xattn_ratio`) says the state reaches
cross-attention, but not what happens after it. The open decoder question is
where the state-dependence disappears: inside cross-attention, or in the
FFN / norm / output path that follows. Per-element numbers at the first decode
step answer that directly.

**Change**:
- `DECODER_ELEMENTS` (module level) lists the nine elements in forward order:
  `token_emb`, `self_attn`, `xattn`, `norm1`, `ffn_in`, `ffn_out`, `norm2`,
  `norm3`, `text_out`.
- `_decoder_element_modules(expert)` maps each name to its module:
  `token_embedding`, `decoder_layer.self_attn`, `decoder_layer.multihead_attn`,
  `norm1`, `linear1`, `linear2`, `norm2`, `norm3`, `output_proj`.
- `pos0_diagnostics` registers a first-call forward hook on each element. Hooks
  are removed in a `finally`. The first call per forward is kept, which for
  this token is the first ACT recursion step, the same one the existing
  cross-attention capture reads. The returned dict gains `"elements"`:
  `{name: {"norm": centroid norm, "rel_spread": ...}}`.
- `rel_spread` = mean distance of each row's output from the across-row
  centroid, divided by the centroid's norm. 0 means the element ignores the
  state at this step. The first element that drops toward 0 along the chain
  is where state is lost.
- Existing fields (`top_ids`, `mean_p`, `margin_mean`, `row_std_top`,
  `xattn_ratio`) are unchanged.

**Read the zeros correctly**: at position 0 the decoder input is only
`[[BOS]]`, so `token_emb`, `self_attn` and `norm1` are state-independent by
construction. `rel_spread` 0 there is expected, not a bug. The informative
elements start at `xattn`.

**Verified** (MLenv, tiny `TextOutputExpert` with d_model 64, 6 random states,
`Encoders.TextEncoder` stubbed as the tokenizer is unused here):
- all nine elements reported; no `KeyError` from elements that did not fire;
- no hooks left behind on any module afterwards (checked, 0 remaining);
- `token_emb`, `self_attn`, `norm1` = 0.0, as expected from the construction
  above; `xattn` = 2.61; `ffn_in` 0.21, `ffn_out` 0.23, `norm2` 0.20,
  `norm3` 0.20, `text_out` 0.21 (random init, so the values only test the
  mechanics, not the trained model).

**Bug found and fixed while testing**: my first insertion landed between the
`@torch.no_grad()` decorator and `pos0_diagnostics`, which made the module a
SyntaxError. The decorator now sits directly on `pos0_diagnostics`.

**Caveat on the trained bench check**: the `bench/` directory has no trained
text encoder checkpoint. `build_model` logs that it fell back to a randomly
initialised text encoder, so bench states come from an untrained encoder. The
decoder weights are trained. See the bench result below for what that does to
the interpretation.

## Bench check result (10 val rows, element diagnostics)

Run: `bench/` t2t_stage1 checkpoints (epoch 18, batch 10944, val loss 1.0594),
10 rows from `val.csv` (seed 0), `pos0_diagnostics` with the element extension.
The checkpoints were memory-mapped (`torch.load(mmap=True)`) because a plain read
of the combine checkpoint off the mount stalled for 10+ min.

**Result**:
- argmax on all 10 rows is token **12267 = `▁True`** (unique 1/10). This is the
  same "True" every-time collapse seen in training. Decoded with
  `multimodal_bpe.model`.
- `mean_p`: pad 0.0, bos 0.0042, eos 0.0021. Blank mass is essentially zero, so
  the collapse is content (`True`), not an empty output.
- `margin_mean` 5.39, `row_std_top` 0.059, `xattn_ratio` 0.54.
- Element chain (`rel_spread`): `xattn` 0.276 → `norm2` 0.125 → `ffn_in` 0.051
  → `ffn_out` 0.069 → `norm3` 0.022 → `text_out` 0.023.
- Absolute norms: `ffn_out` 1524, `ffn_in` 424, `norm2` 14, `norm1` 36,
  `xattn` 64, `text_out` 202.

**Reading**: the state reaches cross-attention strongly (`xattn_ratio` 0.54,
`xattn` spread 0.28). It is then diluted after cross-attention. The FFN
branch's output norm (~1500) is about 40× the attention residual stream
(~14–36) and dominates the post-norm sum. The LayerNorm then divides by that
norm, and the state's share of `norm3`'s output falls to 0.022. The step that
loses state is the FFN-residual magnitude, not the cross-attention itself. This
matches the margin growth seen in training (up to 76 by step 500). It is the
"fix downstream of cross-attention" branch of the decision rule.

**Caveats that limit how far this generalises** (read before acting on it):
1. **States are not the trained encoder's.** The log says `no trained text
   encoder found ... using a randomly initialised (untrained) text encoder`, so
   the bench's text encoder is random.
2. **The combine encoder was warm-started with its ReZero gates at zero.**
   Warm-start logged schema mismatches: `encoder.layers.*.ffn_residual_scale`,
   `*.attn.residual_scale` and the router's `state_rezero` are missing from the
   bench checkpoints (`strict=False`). Their zero init makes the linear-attention
   residuals and the router state update inert. So the encoder path contributes
   nothing, which is the upstream collapse the ReZero change addresses. These
   numbers describe the pre-ReZero model's decoder, not the post-ReZero one.
3. 10 rows, first decode step only.

**Next**: the meaningful check needs a bench that contains the trained text
encoder and post-ReZero combine/router weights (the checkpoints the harness
produced). The FFN-magnitude finding is worth testing on those before any fix.

## Bench check re-run with the trained frozen encoder

**Correction to the previous bench result**: the earlier run used a randomly
initialised text encoder, because its search covered only `bench/`. The frozen
encoder lives in `weights/text_encoder_best_epoch_0001_complete_valLoss2.4342.pt`.
This re-run points `find_frozen_encoder_weights` at that file. The log shows
`frozen text encoder loaded from text_encoder_best_epoch_0001_complete_valLoss2.4342.pt`
and no random-encoder warning. Decoder weights are still the `bench/` ones.

**Result** (same 10 rows, seed 0):
- argmax is `▁True` (12267) on all 10 rows, as before.
- `mean_p` pad 0.0, bos 0.0044, eos 0.0026. `margin_mean` 5.35, `row_std_top`
  0.058, `xattn_ratio` 0.54.
- Element `rel_spread`: `xattn` 0.266 → `norm2` 0.121 → `ffn_in` 0.051 →
  `ffn_out` 0.082 → `norm3` 0.025 → `text_out` 0.028. Earlier random-encoder run:
  0.276 / 0.125 / 0.051 / 0.069 / 0.022 / 0.023.
- Absolute norms: `ffn_out` 1446, `ffn_in` 420, `norm2` 14, `norm1` 36, `xattn` 65.

**What the re-run shows**: the trained encoder changes almost nothing. The
element profile and the top-token result match the random-encoder run within a
few percent. Given the combine gates are still zero (below), the states that
reach the decoder are close to the same in both runs. The decoder's first-step
behavior is not sensitive to encoder quality in this path. That supports the
downstream reading: the decoder discards the state after cross-attention.

**Still open**: the combine and router in `bench/` are pre-ReZero. Warm-start
logs missing `*.residual_scale` / `ffn_residual_scale` and `state_rezero`, which
zero-init (inert). So this bench still describes a model whose encoder path is
switched off. A faithful bench needs a post-ReZero combine and router. None is in
`bench/`, so one has to come from a run that trained the ReZero gates (see the
harness changelog, Round 14, where the gates stay near 0.002).

## Round 15 -- offline decoder variants: mode-mass penalty, local-run paths

**Change**:
1. **`decoder_mode_mass_loss(probs0_batch)`** (new). Batch-level penalty on the
   probability the batch puts on its shared first-token mode (argmax of the
   batch-mean distribution, detached): `-log(1 - mean_b p_b[mode])`. It is added
   to the batch-boundary term, in both `train_stage` and the harness, with
   `HYPERPARAMS["reward"]["mode_mass_coef"]`, default 0.0, set via
   `T2T_MODE_MASS_COEF`.
   Why this form: the existing `decoder_diversity_loss` and the contrastive term
   both repel rows from each other. Both have zero gradient once rows are
   identical (Round 14, point 4 of the harness changelog), so they cannot separate
   a fully collapsed batch. This penalty's gradient is largest exactly at full
   collapse. The known cost is that it also penalizes legitimate convergence on a
   common answer (logi_glue has about 46 repeated answers). The offline arm
   decides whether that costs more than it fixes.
2. **`T2T_SCRATCH_DIR`** (new env override, default unchanged). Points local runs at
   the scratch mount. The cluster default is the same path as before.

**Verified**: `test_decoder_variants.py`, mode-mass tests (6 of the 16 tests in that
file): spread batch gives a small loss (<0.2); collapsed batch gives a large loss
(>10); gradient nonzero at full collapse; the existing distance repulsion has
zero gradient at coincidence (reproduced directly, so the motivating problem is
measured, not assumed); the mode is detached; the coefficient defaults to 0.

**Caveat on local speed**: the MPS device did not finish 50 steps in 48 minutes,
so local arms run on CPU (`HARNESS_DEVICE=cpu`, see the harness changelog).

## Round 18 -- hedged stage-1 run: production flags, per-source eval, collapse watchdog

**Why**: the schedule needs stage 1 started before the decoder is fully settled (see `CHANGELOG_collapse_fix_harness.md`, Round 31). Offline, the only settings that moved the decoder were
the scaled embedding init (fixes the CE scale) and, on the logi_glue-only pool, lower learning rates and clipping (keep the state-use gap positive, but not stable). This round ports what
is safe into the production `train_stage` as opt-in flags, and adds the monitoring needed to see a collapse early. All defaults leave `train_stage` unchanged; the launcher turns them on.

**Changes** (`text_to_text.py`):
- `T2T_GRAD_CLIP` (default 0 = off): global gradient-norm clip after the all-reduce, before the optimizer step.
- `T2T_DECODER_LR_SCALE` (default 1.0): when not 1.0, the optimizer is built from `decoder_lr_param_groups` (decoder at scale x, everything else at the tuned rate); the default keeps the single-group optimizer.
- `T2T_EVAL_PER_SOURCE=1`: at each eval (every `eval_every_batches`, 300 steps) prints `[per-source]` (first-token accuracy, majority baseline, margin, state-use gap, n per source, up to 60 rows
  each) and logs `val/<source>_first_token_margin` to wandb. Model is put in eval mode for the report and restored after.
- `per_source_report(...)` and `CollapseWatchdog` (new). The watchdog prints `[WATCHDOG] COLLAPSE SUSPECTED ...` when `unique_pred_fraction` is under 0.03 for 3 consecutive evals, and a line when logi_glue
  has been 5 points above its majority baseline for 3 evals. It never stops the job: an abort from rank 0 alone could leave other ranks at a barrier, and that path is untested.

**Changes** (`text_to_text.sh`): overridable defaults `T2T_DECODER_EMB_INIT=scaled`, `T2T_GRAD_CLIP=1.0`, `T2T_EVAL_PER_SOURCE=1`, `T2T_DECODER_LR_SCALE=1.0`, with a comment block explaining each. The tokens in that file were not touched.
Clip 1.0 is the value tested offline (two arms: no harm, and it avoided the one blow-up that the unclipped lr x0.1 arm hit); it is a hedge, not a proven improvement.

**Verified**:
- `test_decoder_variants.py` 41 of 41 OK (watchdog: warns after the window, recovery resets, logi streak reported, NaN ignored, never raises; per-source report groups and caps rows).
- End-to-end smoke of the real `train_stage` on CPU with all four flags on (60 train / 40 val rows, temporary weights dir): the decoder-lr line prints (9.19e-05 vs 9.19e-04), clipping runs, `[val]` and
  `[per-source]` print at steps 2, 4, 6, val loss falls 20.5, 19.1, 16.3, checkpoints written to the temporary directory only, nothing added to `weights/`.
- pyflakes: no undefined names.

**Not verified**: multi-rank behavior (the report runs on rank 0 only, like the existing eval); a full-length run; whether clip 1.0 helps in production.

## Round 19 -- hyperparameter overrides, stage 0 integration, causal decoder

**Changes** (`text_to_text.py`):
- `T2T_OVERRIDES`: a JSON object of dotted keys applied once at import (`reward.<name>`, `global.<name>`, `data.<name>`, `epochs_stage1`, ...). Keys starting with `hp.` are returned by `load_best_hparams()`
  and win over both the tuned file and the defaults. Strict: an unknown key, a type mismatch (`global.d_model: 10.5`, a string for a number) or naming a whole section raises; ints, floats, bools and tuples are coerced to the type
  of the value they replace. This is what makes every hyperparameter reachable by the stage-0 search.
- `apply_stage0_winner()` and the stage-1 gate in `run_stages`: see `CHANGELOG_screen_stage0.md`. Stage 1 now stops with a message until stage 0 completed (`T2T_SKIP_SCREEN=1` bypasses), applies the winner's configuration to
  stages 1 and 2, and warm-starts stage 1 from `t2t_stage0` weights when they exist.
- The decoder is now causal by default (`CHANGELOG_TextOutput.md`, Round 4). The training loss and `validate()` are meaningful for the first time: a decoder that does not use the input can no longer score well in training.

**Verified**: `test_decoder_variants.py` 61 of 61 (override parser: reward and global keys, copy semantics, hp keys, top-level scalars, unknown keys, coercion, type errors, JSON strings, None-valued caps, environment reaches
`load_best_hparams`); `test_screen_stage0.py` stage-1 integration tests; pyflakes clean.
**Not verified**: a full `train_stage` after the causal change (the Round-18 smoke predates it); speed at full size.

## Environment note (local testing only)

Importing `models/Experts/TextOutput.py` locally pulls `datasets` through
`Encoders/TextEncoder.py`, which fails here on a pandas/numpy binary
mismatch in the MLenv conda environment. The test used a stub for
`Encoders.TextEncoder` (`createTokenizer` only). This does not affect the
cluster environment (`mulEnv`), which ran these jobs without problems.

## Round 16 -- mode-mass value on the step log

**Change**: the per-step `train_stage` print now includes `mode_mass`, the value of the
mode-mass batch term. Before this, the term was in the loss but never logged, so its size
could not be read from a run (`decoder_arms` mode arm, Round 15).

**Verified**: `py_compile` passes. pyflakes reports no undefined names. The print sits
after the assignment, inside the same batch block. Not yet seen on a real run.

## Round 17 -- decoder learning-rate groups (offline harness only)

**Why**: the decoder arms (Round 15 results) showed the confident wrong predictions (CE 50 to 110)
are not fixed by bounding the logits. One remaining candidate is that the decoder's own updates
are too fast. The tuned `label_smoothing` is already 0.1 in every arm (see
`studies/text_to_text/text_to_text_best_hparams.json`), so more smoothing is not a separate test.

**Change**: `decoder_lr_param_groups(model, expert, base_lr, decoder_lr_scale)` (new). It splits
trainable parameters into the decoder (`expert`'s parameters) and the rest. The decoder gets
`base_lr * decoder_lr_scale`. With scale 1.0 both groups get `base_lr`, which is the same update
as one group. The production `train_stage` does not call this helper, so cluster training is
unchanged. Only the harness uses it, through `T2T_DECODER_LR_SCALE`.

**Verified**: `test_decoder_variants.py`, 20 of 20 OK. Four new tests on the helper: every trainable
parameter appears in exactly one group; the decoder gets the scaled rate and the rest the base;
scale 1.0 gives equal rates; frozen parameters are excluded.

## Status as of this writing

Every diagnostic and the checkpoint-safety fix are confirmed working on
real runs. `encoder_koleo_loss` is confirmed working (with occasional
relapse and a long stretch stuck in the elevated range; see the regression
review above). The A/B confirmed that the `pool_koleo` term reproduces the
regression and that disabling it removes the early collapse. The blank
penalty now covers PAD/BOS/EOS (verified locally; not yet on a real run).
`pos0_diagnostics` is in place to test whether PAD/BOS or EOS is the
dominant first-step token on a trained model. `pool_koleo_loss` is confirmed to duplicate `koleo_loss`
early on and is now disabled (coefficient 0.0). `most_common_pred_fraction`
is confirmed working on real logs (it clearly exposes the constant-output
collapse). `common_mode_ratio` is unit-tested only and has not yet run on a
real job. Open threads: the
`encoder_koleo` elevated stretch (diagnostic `cm_memory` now logged, centring
fix pending), and the decoder-side empty/constant-output collapse.

## Round 20 -- `save_checkpoint(write_latest=...)` (stage-0 screening only)

`save_checkpoint` gained a keyword `write_latest=True`. With `False` it writes only the `best` set (and only when `val_loss` improves), and skips the `latest` set, whose expert-registry file carries about 2 GB of optimizer state and which only serves as a resume point.
Default `True`, so `train_stage`, `dim_tune` and every other caller are unchanged. The only caller that passes `False` is the screening harness (`HARNESS_SAVE_BEST_ONLY=1`, see `CHANGELOG_collapse_fix_harness.md` Round 35): a candidate then holds about 1.2 GB instead of about 4 GB.
Verified (`test_screen_stage0.py::TestSaveCheckpointWriteLatest`, stub model): `write_latest=False` writes four `best` files and no `latest`; the default writes both tags.
Separately noted while reading `train_stage` for the 5-node stage-1 run (no code change): `HYPERPARAMS["global"]["checkpoint_every_batches"]` is 1, so rank 0 saves the full `latest` set after every optimizer step that is not an eval step. Override with `T2T_OVERRIDES='{"global.checkpoint_every_batches": 100}'`.

## Round 21 -- stage 1 result (job 4862294), duplicate questions in the validation set, `eval_clean_val.py`

**Result**: stage 1 (winner `c48`'s config, 5 nodes, 50 epochs) finished cleanly in about 34 hours (40 min per epoch). Validation loss was best at epoch 15 (2.2723) and flat to slightly worse afterwards (epoch 49: 2.3492), with the lr already at its floor, so the run was not extended. Details and tables: `RUNS_CATALOG.md` section 7.
**Finding**: `split_dataset` splits each source row by row with no grouping, and the data contain repeated questions: 84.5% of the TriviaQA validation questions and 67.2% of the logi_glue ones also occur verbatim in the training rows (with the same answer in 99% of the cases); NQ-open, deepmind_math and asqa have none.
**Correction (Round 22, 2026-10-17): the logi_glue half of that finding was wrong.** The 67.2% is real as a count, but those "duplicates" are prompts that became identical only because `max_input_len=96` cut off everything after the first 96 words (the statement, the question and the answer options); 95% of the repeated logi_glue inputs have different answers in the training rows, and a lookup rule on them scores 0.146, not the 0.80 stated in an earlier version of this entry (that figure came from a set-membership check, not from accuracy). The TriviaQA numbers stand.
TriviaQA validation accuracy (0.85 to 0.87) equals what a lookup rule gives (about 0.85); NQ-open training cross-entropy fell from 5.6 to 1.5 while its validation cross-entropy stayed at 7.2. So validation loss and the per-source numbers for the QA sources measure memorization, and the epoch-15 "best" was picked by them. logi_glue stayed near its majority baseline (accuracy 0.42 to 0.47, cross-entropy 1.25 to 1.40, state-use gap 3 to 4).
The stage-0 screening pool (logi_glue plus capped TriviaQA and NQ rows) has the same QA duplicates, and its logi_glue rows have the truncation problem of Round 22. No code changed in this round.
**New** (`eval_clean_val.py`, `eval_clean_val.sh`, `test_eval_clean_val.py`; no training, no writes except an optional results JSON): splits the validation rows into "clean" (normalized question not in the training rows of that source) and "seen", and for each checkpoint spec (`LABEL=PREFIX[:best|latest]`) prints per source the first-token accuracy against the majority baseline,
cross-entropy and state-use gap, using `per_source_report` with hundreds of rows instead of 60, plus the lookup-rule accuracy on the seen rows. It applies `stage0_winner.json` first, so the architecture matches what stages 1 and 2 train with. Default job: stage-0 winner, stage-1 best, stage-1 latest, 800 rows per source and subset, one GPU, about an hour.
**Verified**: 9 unit tests (the duplicate filter keys on source plus normalized text, every validation row lands in exactly one bucket, the lookup rule uses the most common training answer and tokenizes only needed rows, checkpoint specs); an end-to-end CPU run in a local copy with generated weights (random model, so the scores are meaningless) and synthetic data with known duplicates: winner config applied, 4 clean / 3 seen logi_glue, 4 / 0 NQ, 4 / 4 TriviaQA, lookup rule 1.0 on the seen rows,
all three spec forms (`PREFIX`, `PREFIX:best`, `PREFIX:latest`) load the right files, results JSON written.
**Not verified**: a cluster run on the real checkpoints. **Not changed**: `split_dataset` and the CSV files (a deduplicated split would invalidate stage 1's numbers; decide after the clean evaluation). Stage 2 is not run yet: it warm-starts from the stage-1 `best` set (epoch 15).


## Round 22 -- logi_glue prompts are cut off by the 96-word cap; `T2T_INPUT_LEN_OVERRIDES` and `T2T_RUN_TAG` (both default off)

**Finding** (2026-10-17, measured on the raw dataset in the HF cache and on `train.csv`). `global.max_input_len = 96` is a word cap applied by `_mkrow` to every source. logi_glue prompts put the statement, the question and the answer options at the END, and most of them are longer than 96 words:
| config | rows | median / 99th / max words | share over 96 words |
|---|---|---|---|
| proofwriter | 89,872 | 138 / 227 / 251 | 93.1% |
| logiQA | 8,027 | 144 / 267 / 375 | 88.2% |
| logicNLI | 18,000 | 240 / 267 / 283 | 100% |
| babi_task_16 | 5,000 | 47 / 47 / 47 | 0% |
In `train.csv` (114,855 logi_glue rows) ProofWriter (85,418 rows) keeps its `statement:` in only 35.4% of the rows and its options in 16.9%; LogicNLI (17,062 rows) never keeps the statement, the question or the options (its answer is one of four relation labels). So for about two thirds of ProofWriter and all of LogicNLI the answer cannot be derived from what the model is given. That explains why logi_glue stayed at its majority baseline in stage 0 and stage 1, and it means no conclusion about decoder capacity or state use can be drawn from those rows. The text encoder is not the limit: `TextEncoder` has no token cap and builds its sinusoidal positions for any length.
This corrects Round 21 (the "67% duplicates, lookup would reach 0.80" statement about logi_glue; see the correction there).

**New** (`text_to_text.py`; with neither variable set nothing changes, and the existing `compiled.csv` is recognised as built with the 96-word default):
- `T2T_INPUT_LEN_OVERRIDES` = JSON `{source: max words}`, for example `{"logi_glue": 384}` (the longest prompt is 375 words). `parse_input_len_overrides` rejects non-positive or non-integer caps; `input_len_cap(source)` is what `_mkrow` now uses. The screening harness loads logi_glue through the same loader, so it picks the variable up too.
- `T2T_RUN_TAG` = a short name (1 to 24 letters, digits or `-`). It adds `_<tag>` to `compiled/train/val.csv`, to `text_to_text_progress.json` (a tagged run starts from the base file's `tune` and `screen` marks, never its training stages) and to the stage prefixes (`t2t_stage1_<tag>`, `t2t_stage2_<tag>`; stage 2 warm-starts from the tagged stage 1). The untagged files and weights are never touched.
- Guard: `compiled<tag>.meta.json` records the caps a CSV was built with. `compile_dataset` raises when the existing CSV was built with other caps (a CSV without a meta file counts as 96 words, no overrides) and when an override names an unknown source, so an override can no longer be silently ignored by a skipped rebuild.
- `text_to_text.sh`: header comment only.

**Verified**: `test_t2t_data_caps.py`, 16 tests (override parsing, tag rules, the cap guard, and in a subprocess: defaults unchanged, tagged file and prefix names, a 300-word logi_glue prompt kept at 384 while another source keeps 96, refusal of a stale CSV, unknown source name, tagged compile writes the meta file and leaves `compiled.csv` alone, progress seeding). Regression: `test_decoder_variants.py` 67, `test_screen_stage0.py` 60, `test_eval_clean_val.py` 9 pass.
**Incident, for the record**: the first draft of the progress-seeding test used `BASE_PROGRESS_PATH`, which is the project's real `text_to_text_progress.json`, and deleted it at the end of the test run. I noticed it in the next `git status`, restored it from the content read earlier in this session (`{"completed":["tune","screen","train_stage1"]}`, byte-identical in meaning; no weights were involved) and changed the test to use a temporary path, with a module-level tripwire that fails if the real file differs before and after the run.
**Not verified**: a cluster run; how much slower the longer prompts make an epoch (about 40 minutes at 96 words; unmeasured, my estimate is 1.2 to 1.6 times for the logi_glue rows); whether logi_glue accuracy rises once the statement is visible (that is what the next stage-1 run tests: it should clearly leave the 0.42 to 0.47 majority band within the first few epochs).
**Not changed**: `split_dataset` (row-level split as before), `eval_clean_val.py`, the stage-0 winner.


## Round 23 -- deepmind_math bytes fix, asqa cap 256, token-memory plumbing, stage-2 branches, output budget

Everything below that is not a bug fix is opt-in. The stage-1 job in progress reads only code that was already loaded, and a restart of it behaves as before (stage-1 sources are not touched by any of this).
**Data bug fixed** (`text_to_text.py`): every one of the 23,745 training (and 1,249 validation) deepmind_math rows held the text of a Python bytes literal, e.g. input `b'What is the derivative of ... wrt g?\n'`, target `b'-3104058*f**3*g**2\n'`, because the upstream dataset yields `bytes` and `_mkrow` applied `str()` to them. The decoder had to learn to write the leading `b'` and trailing `\n'` around every answer (about 4 tokens on a 10-token median answer). Two fixes: `_mkrow` now decodes real `bytes` (so a new compile is clean), and `load_csv_rows` repairs rows that still hold the literal (`decode_bytes_repr`, `repair_bytes_repr_row`, only for `BYTES_REPR_SOURCES = {"deepmind_math"}`, so existing CSVs, tagged or not, need no rebuild and the stage-1 sources are untouched). Checked on the real `train.csv` and `val.csv`: 23,745 and 1,249 rows repaired, none left wrapped, none empty, no other source changed. The decoding handles embedded quotes, `\xNN` escapes and non-ASCII text, and leaves anything that is not exactly a bytes literal alone.
**asqa target cap 128 -> 256** (`HYPERPARAMS["global"]["max_target_len_overrides"]`): at 128, 20.1% of asqa's training targets were cut off mid-sentence and, because `encode_target` appends EOS after truncating, taught a false early stop on one row in five (the comment beside the setting already warned about exactly this). Token lengths: median 90, p90 157, p99 246; the share cut off is 20.1% at 128, 8.9% at 160, 3.8% at 192, 1.6% at 224, 0.8% at 256. Only stage 2 uses asqa. Long free-run evaluation and the REINFORCE term now generate up to 256 tokens for these rows, which is what the decoder's KV cache is for (`CHANGELOG_TextOutput.md` Round 5: it switches on by itself above 48 tokens; without it one 256-token rollout of a 4-layer decoder would save about 18 GB for backward).
**Token memory plumbing**: with `T2T_DECODER_TOKEN_MEMORY=1`, `encode_to_state` (all three return forms) attaches the encoder's token-level output to the state it returns as `state.token_memory` (`_encode_to_state_with_token_memory`), which the decoder reads. No other function signature changed, a shuffled state in `state_use_gap` carries its own memory with it, and with the flag off `encode_to_state` calls `combine` exactly as before (test).
**Stage-2 branches** (`T2T_STAGE2_TAG=<name>`): stage 2 writes `t2t_stage2<run tag>_<name>` weights and its own progress file `text_to_text_progress<run tag>_<name>.json`, warm-starting from the run's shared stage-1 weights, seeded from the run's progress with stage 1 kept and stage 2 dropped. This is what lets several stage-2 variants (for instance `T2T_DECODER_LAYERS` 1, 2 and 4) run from one stage-1 result without one resuming from, or overwriting, another's checkpoints (a resume would otherwise find the other variant's `latest` file and load it through the tolerant path). Works with or without `T2T_RUN_TAG`.
**Output budget** (`models/OverallModel.py`): `MultimodalModel(max_output_len=256)`; it was a hard-coded 20 tokens for the assembled model's `text_output` (training passes `max_length` itself and never used it).
**Verified**: `test_t2t_round23.py` 12 tests (bytes decoding cases, row repair only for deepmind_math, `_mkrow` with real bytes, loading an old-format CSV, the asqa cap, the output-budget default, the token-memory plumbing with a stand-in model in all return forms and off by default, the pipeline's `teacher_forced_forward` reading the attached memory), `test_t2t_data_caps.py` now 18 tests (adds the stage-2 branch naming and progress seeding), `test_decoder_layers.py` 22. Regression: `test_decoder_variants.py` 67, `test_screen_stage0.py` 60, `test_eval_clean_val.py` 9, `test_submit_encoder_chain.py` 18, `test_enc_probe_gate.py` 9, `test_enc_pre_flags.py` 24. The real progress file is untouched (compared byte for byte before and after).
**Not verified**: a cluster run; the new compiles (nothing was recompiled; the repair runs on read); that the repaired deepmind rows improve anything (they remove a formatting burden, no more).
**Still open (not changed)**: the BPE tokenizer splits numbers into inconsistent chunks (`-3104058` becomes `3|10|40|5|8`), which hampers arithmetic; the tokenizer is shared with the pretrained text encoder, so changing it means retraining that encoder. minerva_math has only 259 rows.


## Round 24 -- stage-1 extension without rewarding memorization, stage-2 layer variants, mock runs (2026-10-18)

**Context**: the finished stage 1 (`t2t_stage1_long`, 20 epochs, `RUNS_CATALOG.md` section 10) was still improving by about 0.006 per epoch on the mixed validation loss at the floor learning rate, but that loss is dominated by memorized QA (84.5% of the TriviaQA validation questions repeat in training), so "train further" and "do not overfit" pull against each other unless the checkpoint choice is made on something memorization cannot win. The user also wants the stage-2 decoder compared at several layer counts.
**Changes** (`text_to_text.py`, `dist_utils.py`, `text_to_text.sh`; everything is off by default and the defaults are unchanged):
- `T2T_VAL_MODE=clean`: validation loss, the choice of 'best' and early stopping use only the validation rows whose normalized question does not occur in the training rows of the same source (`clean_val_rows`, the same rule as `eval_clean_val.py`; test checks they agree). `T2T_EARLY_STOP_PATIENCE=n` (+ `T2T_EARLY_STOP_MIN_DELTA`, default 0.002): `EarlyStopper` counts epochs in which no evaluation (mid-epoch or end) beat the best loss by the minimum; its counters are stored in the checkpoint so a resume keeps them. Rank 0 alone validates, so its decision is broadcast to all ranks at every epoch end (`dist_utils.broadcast_flag`). `T2T_VAL_BASELINE=1` (implied by the two above, when the run warm-starts from other weights) measures the starting weights first, so 'best' is written only for an evaluation that really beats them; if nothing does, the run says so and names the weights to keep using.
- `T2T_STAGE1_TAG=<name>` and `T2T_STAGE1_INIT_PREFIX=<prefix>`: a branch of stage 1 with its own weights (`t2t_stage1<run tag>_<name>`) and progress file that starts from `<prefix>` (checked to exist) instead of stage 0. A stage 2 with the same `T2T_STAGE1_TAG` continues from it (its weights are `t2t_stage2<run tag>_<stage-1 tag>_<stage-2 tag>`; the progress file chain is run -> stage-1 branch -> stage-2 branch). `save_checkpoint(extra_state=...)` carries the early-stop counters.
- **Precedence fix**: `apply_stage0_winner` applied the winner's overrides after the user's `T2T_OVERRIDES`, so for any key both set (for example `hp.learning_rate`, `hp.warmup_steps`) the user's value was silently replaced. The user's `T2T_OVERRIDES` now win. (Without this the learning rate of the extension below would have been ignored.)
- `T2T_STATE_DIR` / `T2T_WEIGHTS_DIR`: move the progress files, the Optuna study and the weights (the mock runs and tests use them).
- New scripts: `submit_stage2_variants.sh` (login node; `DRY_RUN=1`; submits `l1 l2 l4 l4tm` = 1, 2, 4 layers and 4 layers + token memory of the same stage 1, in parallel or `MODE=chain`, each with its own `T2T_STAGE2_TAG`, `--time=08:00:00`, 40 epochs = about 1,160 steps because stage 2 has about 29 steps per epoch; refuses when stage 1 is unfinished or weights are missing or a `t2t_s2_*` job is queued) and `compare_stage2_variants.py` (reads the SLURM logs and prints best and last validation loss and the mean free-run reward per source of the last epochs, with the differences against the first variant; also reads stage-1 logs).
- `mock_runs.py` (see below).
**Recommended extension command** (12 epochs, a learning rate of 0.3 times the original peak, patience 3; it measures the starting weights first and keeps the original `t2t_stage1_long` if nothing beats them):
`T2T_RUN_TAG=long T2T_STAGE1_TAG=x T2T_STAGE1_INIT_PREFIX=t2t_stage1_long T2T_VAL_MODE=clean T2T_EARLY_STOP_PATIENCE=3 T2T_OVERRIDES='{"epochs_stage1": 12, "hp.learning_rate": 8e-5, "hp.warmup_steps": 100, "global.checkpoint_every_batches": 100}' sbatch text_to_text.sh`
At about 39 minutes per epoch (13 hours for the 20 epochs of the run it continues) that is at most 8 hours. The 8e-5 is a judgement (the run's learning rate fell from 2.54e-4 to 2.54e-5; this re-warms it to about a third of the peak and decays to 8e-6); a lower value such as 5e-5 is the safer reading of "a bit further". What to expect is not known: the clean-validation loss may gain a little or nothing, and early stopping will then end the run after about four epochs.
**Verified**:
- Tests: `test_t2t_round24.py` 18 (clean rows and their agreement with `eval_clean_val.py`; the stopper in the normal, mid-epoch, minimum-delta and resume cases; `broadcast_flag` with two gloo processes; winner versus user override precedence; names with a stage-1 and a stage-2 branch; the progress seeding chain; `run_stages` passing the init prefix and stopping when its files are missing; `save_checkpoint(extra_state)`), `test_stage2_variants.py` 13 (the submit script in a sandbox with stand-in `sbatch`/`squeue`/`scancel`: dependency and environment of each job, chain mode, custom variants, a stage-1 branch, dry run, preflight refusals, queued-job refusal, cancellation when a submission fails; the report on fixture logs and on the real stage-1 logs). All 354 tests of the 15 suites pass.
- **Mock runs** (`mock_runs.py`, the real entry points on a handful of rows in a temporary folder, CPU, 1024 wide; the project's weights and progress files compared before and after each run): `stage2` (4 layers + token memory + KV cache, asqa targets to 256 tokens, deepmind rows in their old bytes-literal form) 10 of 10 checks in 14.6 minutes: the stage-1 registry loaded with the extra layers' keys missing and the file kept, nothing deleted, weights and progress under the branch name; `stage1x-2rank` (two CPU ranks) 10 of 10 in 2.8 minutes: clean validation, the baseline of the starting weights, the warm start from the init prefix, the early stop decided by rank 0 and honoured by rank 1 without a hang; `reasoning` with the real dataset loaders against the real hub (`reasoning_to_text.py` phase `trm_text`: GSM8K, TruthfulQA, CommonsenseQA, logi_glue FOLIO, and NuminaMath-CoT where 97% of the rows scanned had a boxed answer) with stubbed Qwen, a 2-trial Optuna tune and the training stage, initialised from the stage-1 weights, 12 of 12; `reasoning-2rank` 12 of 12; `reasoning-chain --selector fixed` (all five phases, with the educational agent loading the checkpoints) 42 of 42, see Round 2 of `CHANGELOG_reasoning_to_text.md`.
- **Limit of these mock runs**: the network mount to the cluster delivered under 0.4 MB/s while this was done, so the real stage-1 files could not be read (1.2 GB); the mocks started from stage-1-shaped weights generated locally (the project's own `build_model` and `save_checkpoint`: same architecture, key names, shapes and file layout; random values). Earlier, the real files' index was compared with the model: the stage-1 decoder file has the stage-0 winner's `ffn_gate` and matches exactly once that configuration is applied, and the combine file matches exactly; the router file was not compared. To run the mocks against the real files, on the cluster: `python mock_runs.py reasoning --real-loaders`, `python mock_runs.py stage2`, `python mock_runs.py stage1x-2rank` (they read `weights/` by default, link and never modify it).
**Not verified**: a cluster run of anything above; a GPU run; whether the extension improves the clean-validation loss; the layer-count comparison itself (that is what the variants are for).

- **Final regression, Round 24 (2026-10-18), local interpreter**: all 18 test files were rerun under the conda environment MLenv (torch 2.6.0, the interpreter the user named for local runs; earlier runs used a separate torch 2.0.1 environment). MLenv's pandas 2.1.1 is built for numpy 1.x while the environment has numpy 2.0.2, so every module that imports pandas failed with "numpy.dtype size changed"; MLenv itself was not modified, a numpy-2-compatible pandas 2.2.3 was placed in the scratchpad and put on PYTHONPATH. Result: every suite passes (about 354 tests in the suites this work touched) except `test_inat_pool_cache.py`, where 3 of 4 tests error inside enc_pre's `datasets` path (numexpr/bottleneck, also built for numpy 1.x; the same file passes 4 of 4 under the other environment), so that is the environment and not the code. `test_screen_stage0.py` failed 1 of 60 once in a first pass under the other environment and then passed on three reruns (one there, two under MLenv); the failing test was not captured. The project's `text_to_text_progress*.json` files were identical before and after (46 and 69 bytes, unchanged timestamps).


## Round 25 -- first cluster use of the stage-2 variants and the mock runs failed; caps of a tagged dataset are adopted; mock runs find torch (2026-10-18)

What failed (read from `text_to_text_slurm-4878683` to `-4878687` and the four pasted mock-run logs):

- **Jobs 4878683 / 4878684 / 4878685 / 4878686 (stage-2 variants l1, l2, l4, l4tm) and 4878687 (the stage-1 extension, `t2t_stage1_long_x`) all stopped within seconds, before any training, at the same line:**
  `RuntimeError: .../text_to_text_data/compiled_long.csv was built with caps {'max_input_len': 96, 'input_len_overrides': {'logi_glue': 384}}, but this run asks for {'max_input_len': 96, 'input_len_overrides': {}}`.
  Cause: the `long` dataset was built (Round 22) with `T2T_INPUT_LEN_OVERRIDES='{"logi_glue": 384}'`, and the refusal introduced in Round 22 (an override must never be silently ignored) also fires in the other direction: a later stage with the variable unset is refused. None of my commands for stage 2 (Round 23's header examples, `submit_stage2_variants.sh`, the Round 24 extension command) set the variable, so every one of them would have failed this way on the real `long` dataset. My mock runs did not see it because they passed `T2T_INPUT_LEN_OVERRIDES` themselves. Nothing was written: the failing check precedes any weight or progress write, and `text_to_text_progress*.json` and `weights/` hold no stage-2 or `_x` files from these jobs.
- **Mock runs 1 to 4:** `ModuleNotFoundError: No module named 'torch'` (and `Error while finding module specification for 'torch.distributed.run'`): `python` on the login node is the base miniconda, which has no torch, and `mock_runs.py` ran every child with `sys.executable`. The checks that passed were only the ones that need no torch (the weights link, the project files unchanged).

Changes:

- `text_to_text.py`: new `adopt_recorded_caps(have, expected, tagged, overrides_env_set)`, called by `compile_dataset`. When the run is tagged (`T2T_RUN_TAG`), `T2T_INPUT_LEN_OVERRIDES` is not set, the dataset's `.meta.json` records overrides and the global `max_input_len` equals this run's, the recorded caps are used and the log says `[data] T2T_INPUT_LEN_OVERRIDES is not set: using the caps recorded for the tagged dataset ...`. This turns a case that always raised into a case that works; nothing that ran before changes: an untagged run, a variable that is set (a value that differs from the record still raises), a different global cap, and a first build are as before. The caps matter only when a dataset is built, so adopting them changes no training behaviour.
- `mock_runs.py`: `resolve_python` picks the interpreter for every child run: the one running the script if it can import torch, else `$MOCK_PYTHON`, else the environment `text_to_text.sh` puts on PATH (its `ENV_BIN` and `VENV_NAME` lines), or `--python PATH`; it prints `interpreter: ... (torch x.y)` and, when none has torch, stops with exit 2 and the list of what it tried, before any work. The two text scenarios no longer pass `T2T_INPUT_LEN_OVERRIDES`, so they run the commands as documented, and each now checks that the recorded caps were adopted.
- `submit_stage2_variants.sh`: the preflight prints the caps recorded for the run's dataset (`Dataset caps recorded for tag long: ...`) or a NOTE when the dataset file is missing. `text_to_text.sh` header: a short note. Nothing else in either script changed (backups before the change were kept in the session scratchpad).
- Tests: new `test_t2t_round25.py` (18: the adoption rules, the real `compile_dataset` on a built `long` dataset with and without the variable, a conflicting variable still refused, the interpreter resolution, `main` exiting 2 without torch, the mock source passing no override), two new tests in `test_stage2_variants.py` (the preflight line and the missing-dataset note).
- New `mock_runs.sh` (sbatch, 1 node, 1 GPU, 8 CPUs, 2 h, `dcs-48hr` like `eval_clean_val.sh`): puts the training environment (the same `ENV_BIN` as `text_to_text.sh`) on PATH, then runs `python -u mock_runs.py --python <that env> "$@"`, so the mocks run on a compute node and never on the login node's base interpreter. One scenario per job (`all` can pass the 2 h limit). No tokens or keys in it (checked by a test, which also checks that its environment path equals `text_to_text.sh`'s). Cluster commands: `sbatch mock_runs.sh stage2 --from-csv $CLUSTER_SCRATCH/text_to_text_data --device auto`, `sbatch mock_runs.sh stage1x-2rank --from-csv <same folder>`, `sbatch mock_runs.sh reasoning --real-loaders`, `sbatch mock_runs.sh reasoning-chain --selector fixed`.
- Local interpreter for these tests: the conda environment MLenv with a scratch pandas overlay (see the note at the end of Round 24).
- `mock_runs.py` also ignores one exact block when it looks for "Traceback" in a run's log: the warning that an environment whose numexpr / bottleneck were built for numpy 1.x prints at every pandas import under numpy 2 (the local MLenv does this; its text contains a stack that passes through `text_to_text.py` because that is where pandas is imported). Found when the first local reruns of `stage2` and `stage1x-2rank` under MLenv exited 0 with every other check passed and failed only "no traceback"; the kept log confirmed that the four "Traceback" lines were this warning. A genuine traceback is still reported (tested).

Commands after this fix (unchanged from before; the variable is no longer needed): `./submit_stage2_variants.sh` and the stage-1 extension command of Round 24. On the cluster, the mock runs need the training environment: `source` or `conda activate mulEnv` first (or `python mock_runs.py stage2 --python $CONDA_ENVS/mulEnv/bin/python`; with this change the plain command finds it by itself).

- **Verification of Round 25 (2026-10-18, local, MLenv with the scratch pandas overlay, synthesized stage-1-shaped weights):** `mock_runs.py stage2` 11 of 11 checks (12.4 min, now including "the tagged dataset's recorded caps were used without T2T_INPUT_LEN_OVERRIDES"), `stage1x-2rank` 11 of 11 (2.0 min), `reasoning` 12 of 12; all 19 test files pass except the known `test_inat_pool_cache.py` environment errors (3 of 4, see Round 24 note). Read-only check against the REAL `long` dataset on the mount: `T2T_RUN_TAG=long` with `T2T_INPUT_LEN_OVERRIDES` unset now prints `using the caps recorded for the tagged dataset ... {'logi_glue': 384}` and passes `compile_dataset`; the real `compiled_long.*`, `train_long.csv` and `val_long.csv` were byte-size and mtime identical afterwards. `text_to_text_progress*.json` unchanged; no `t2t_stage2_long*` or `t2t_stage1_long_x*` file exists (the failed jobs wrote nothing). Not verified: any run on the cluster.

- **Stage-1 extension time limit (2026-10-18, after the real mock runs 4879247 and 4879248 passed 11 of 11 on the cluster with the real stage-1 weights and rows of the real `long` data):** the Round 24 note said the extension takes under 8 h; at the measured 39 minutes per epoch, 12 epochs are about 7.8 h, so that was too tight. The command now carries `sbatch --time=10:00:00` (the header comment of `text_to_text.sh` shows it; the script's default request is 48 h). No code changed.


## Round 26 -- stage 2 with a small share of stage-1 QA rows (opt-in), variants-script options, `long_x` removed (2026-10-19)

Context: the stage-1 extension `long_x` gave nothing (clean baseline 2.8208, best 2.8134, early stop at epoch 3) and the four stage-2 variants all had their best validation epoch at 4 of 40 (`RUNS_CATALOG.md` section 12). The user asked for small amounts of the QA datasets in the stage-2 training run, for production once the best format is chosen. Backups of the files before the change were kept in the session scratchpad.

- `text_to_text.py`, **`T2T_STAGE2_REPLAY=<fraction>`** (default unset = off; stage 1, `reasoning_to_text.py` and every existing run are unchanged) and `T2T_STAGE2_REPLAY_SOURCES` (default `trivia_qa,nq_open`, the QA datasets; any stage-1 source is allowed, including `logi_glue`):
  - Each stage-2 epoch trains on the stage-2 rows plus `round(fraction x stage-2 rows)` rows of the replay sources, split evenly between them (at least 1). The replay rows are the next window of a pool (that source's whole stage-1 training rows, shuffled once with `seed + 2`), advancing by the source's share every epoch and wrapping, so every epoch sees different QA rows and a run does not memorize a fixed few; the same epoch always rebuilds the same rows, so resuming mid-run is exact. The number of rows per epoch is constant, so the step count, the learning-rate schedule and the per-rank sharding are as before.
  - Validation gets `round(fraction x stage-2 validation rows)` rows of the replay sources from `val_<tag>.csv`, split evenly, **only questions that do not occur in that source's stage-1 training rows** (a retention score, not memorization; the old stage-1 validation set was 85% duplicates). `T2T_VAL_MODE=clean` still applies to the stage-2 rows only (the mix is added after it). The validation loss and the rewards therefore include the QA rows and are not comparable to the numbers of `l1` to `l4tm`; the per-source rewards (`[epoch N] ... rewards={...}`) show trivia_qa / nq_open next to the stage-2 sources, which is the forgetting check. Per-source RL baselines cover the replay sources.
  - Parsing is strict: a value outside (0, 1], a non-number, an unknown or repeated source, or a source with no training rows raises instead of silently running without the mix. Log line: `[data] T2T_STAGE2_REPLAY=0.1: +N stage-1 training rows per epoch {...} ... +M clean validation rows ...`.
- `submit_stage2_variants.sh`: optional `REPLAY` (-> `T2T_STAGE2_REPLAY`), `REPLAY_SOURCES` (-> `T2T_STAGE2_REPLAY_SOURCES`) and `PATIENCE` (-> `T2T_EARLY_STOP_PATIENCE`); the script clears any such variable from the caller's environment unless the option is given; the first output line shows what is on. Production-like: `EPOCHS=12 PATIENCE=3 REPLAY=0.1 VARIANTS="p1:1" ./submit_stage2_variants.sh` (the first version of this entry said `l1:1`, which is wrong: the tag `l1` is a finished variant, its progress file lists `train_stage2`, so the job would have skipped stage 2 and trained nothing; the script now refuses a finished tag and notes a resumable one). Defaults unchanged (off).
- `mock_runs.py`: new scenario `stage2-replay` (stage-2 rows plus trivia_qa / nq_open rows; `T2T_STAGE2_REPLAY=0.25` because 18 tiny rows need a larger share to show anything; the documented setting is 0.1); checks the log line and that the evaluation reports the replay sources. `mock_runs.sh` lists it.
- Weights removed at the user's request: the eight `t2t_stage1_long_x_*` files (2.4 GB) and the marker `text_to_text_progress_long_x.json`, method in `CLEANUP_LOG.md` (thirteenth pass). The base `t2t_stage1_long_*` is intact.
- Tests: `test_t2t_round26.py` (17: parsing and strictness, the split, the pools and windows, per-epoch size, new rows each epoch, reproducibility, wrap-around, clean validation rows, the wiring: only the stage-2 call passes it and the mix is built after clean validation), two new tests in `test_stage2_variants.py` (17 now); all test files pass except the known `test_inat_pool_cache.py` environment errors.

- **Verification of Round 26 (2026-10-19, local, MLenv with the scratch pandas overlay):** `mock_runs.py stage2-replay --synthesize`: exit 0 in 13.8 min and 12 of 12 functional checks (the log line `T2T_STAGE2_REPLAY=0.25: +...`, trivia_qa and nq_open in the evaluation lines, warm start, tolerant load, stage-2 weights and progress under the branch name). Its 13th check, "the project's weights and progress files are unchanged", reported a difference: the only change in the project during the run was that the (empty) folder `weights/archive_pre_normalized_head` disappeared from `weights/` (done by the user, about 22:37 to 22:40); no weight or progress file was written or modified in that window (newest weights file 22:23, before the run started at 22:30; newest progress file 2026-10-19 14:26), so the mock itself changed nothing. The check lists the names in `weights/`, so it also trips on a running job's new epoch files; run the mocks while no job is writing there. All 24 test files pass except the known `test_inat_pool_cache.py` environment errors (3 of 4).
- **Variant-tag guard in `submit_stage2_variants.sh` (2026-10-19, found while checking the production command):** a variant tag owns its weights and progress file, so reusing a finished tag does nothing (the job reads `train_stage2` in `text_to_text_progress_<run>[_<stage-1 tag>]_<tag>.json` and skips stage 2) and reusing a half-finished one resumes its old checkpoint. The first production example in this round used `l1` and would have trained nothing; it now uses a new tag (`p1:1`). The preflight now refuses a finished tag (message names the file and suggests `p1:1`) and prints a NOTE for a tag that has weights but no finished progress (resume). The bare default (`l1 l2 l4 l4tm`) is therefore refused from now on, correctly: `l1` and `l2` are finished and `l4`/`l4tm` have weights. 3 new tests in `test_stage2_variants.py` (20 now). Dry run against the real project state with `EPOCHS=12 PATIENCE=3 REPLAY=0.1 VARIANTS="p1:1"`: preflight passes, one job `t2t_s2_p1`, caps of the `long` dataset shown, nothing written.
- Read of the encoder recovery dry run (user's paste, 2026-10-19 22:50) against the real run directory: it matched (weights hold only the from-scratch `vision_gram_anchor_encoder_..._0050000`, the Gram candidate and the 100,000 pretrain encoder; progress lists `vision_ssl_pretrain` and `vision_gram_anchor`; the 98,000 wrapper in `scratch/enc_pre_backup_98k` is 644,924,570 bytes).

## Round 27 -- extending the final stage 2 as a branch (2026-10-22)
Request: extend stage 2 by 5 to 10 epochs before the OCR stage, to be sure the decoder is sound. Backups of the changed files were kept in the session scratchpad.
- `text_to_text.py`: **`T2T_STAGE2_INIT_PREFIX=<prefix>`** (default unset = stage 2 starts from the stage-1 weights, as before): stage 2 starts from another stage-2 run's weights, the counterpart of `T2T_STAGE1_INIT_PREFIX`. Used with `T2T_STAGE2_TAG=<new tag>` the run is a branch with its own weights and progress file that cannot overwrite the weights it starts from; with `T2T_EARLY_STOP_PATIENCE` (or `T2T_VAL_BASELINE`) it measures the starting weights first and records a `best` only if a later evaluation beats them, so the worst case is the end message `no evaluation beat the starting weights` and the original weights stay the answer. A missing file stops the run. Log line `[stage2] warm start from: <prefix> (T2T_STAGE2_INIT_PREFIX)`.
- `submit_stage2_variants.sh`: `INIT` (-> `T2T_STAGE2_INIT_PREFIX`, preflight checks that its weights exist), `LR` and `WARMUP` (-> `hp.learning_rate`, `hp.warmup_steps` in `T2T_OVERRIDES`; default the stage-0 winner's 2.5e-4 and 100); the first output lines show what is set. Found and fixed on the way: an apostrophe inside a `${VAR:-default}` word swallowed the rest of an echo line under bash 3.2 (the macOS shell); the other scripts have no such default.
- `mock_runs.py stage2x` (and `mock_runs.sh`): the extension through the real entry point on tiny data: warm start from `--prefix`, strict load, baseline of the starting weights, the QA mix, early stop, own weights and progress; 13 of 13 checks locally.
- Tests: 3 new in `test_t2t_round26.py` (23 now: off by default, the prefix becomes stage 2's warm start only, a missing file stops the run), 3 more in `test_stage2_variants.py` (INIT, LR and WARMUP reach the job; a missing INIT file is refused; the start line is complete).
- Command (the learning rate 5e-5 and warmup 50 are my judgement: the original run's 2.5e-4 restarted on already-trained weights would mostly undo them):
    INIT=t2t_stage2_long_p1 EPOCHS=10 PATIENCE=3 REPLAY=0.1 LR=5e-5 WARMUP=50 TIME=03:00:00 VARIANTS="p1x:1" ./submit_stage2_variants.sh
- Expectation, from the data: stage 2 overfits after 3 to 4 epochs (l1: validation loss 3.01 at epoch 4, 3.65 at epoch 39; p1: best at epoch 3, early stop after 6), so a longer run is expected to find no better weights; that outcome is the evidence that the decoder is at its floor, not a failure. `deepmind_math` exact match crept up from 0.09 to 0.12 over the 40 epochs of l1 while the loss rose, so the rewards are worth reading too; the checkpoint is chosen by validation loss.

## Round 28 -- the wider stage 2: more and broader data, a reversible unknown-token layer, depth trials restored (2026-10-24)
Request: revisit stage 2 so the decoder is self-sufficient before the reasoning stage uses it ("the reasoning module will call on the decoder to transcribe its own train of thought"): more intermediate text-decoding datasets and elementary math, find out whether the tokenizer's unknown tokens limit the module, and bring back the multi-layer add-on trials before the decoder is finalized. The plan was agreed first (plan file `dazzling-toasting-moler.md`); the user chose worked-solution targets, all four text families (science QA with support, news/dialogue summaries, explanation sets, Dolly with context) and the digit-splitting A/B arm. Backups of the changed files were kept in the session scratchpad. Everything is opt-in: with none of the new variables set, `long` and every earlier run behave as before (the earlier tests still pass: `test_t2t_data_caps` 18, `test_t2t_round23` 12, `round24` 18, `round25` 18, `round26` 20, `test_stage2_variants`, `test_eval_clean_val`).

What the audit found (details and numbers: `CHANGELOG_text_escape.md` Round 1): the shared tokenizer has no piece for `* \ ^ _ # < > { } | ~ `` ` `` or for `x / pi`-style symbols; 8.4% of deepmind_math input tokens and 6.9% of its target tokens (11.5% of its targets) and 15.8% / 21.6% of minerva_math's are the unknown token, i.e. the decoder was trained to emit it for `*` in polynomial answers and `\` in LaTeX. Stage 2 was 28,140 rows, about 25k of them synthetic short-answer arithmetic, and best at epoch 3 (about 90 optimizer steps).

`text_to_text.py` (new variables, all default off; the new sources are in `WIDE_LOADERS`, never in `SOURCE_LOADERS`):
- **`T2T_TEXT_ESCAPE=1`** (`T2T_TEXT_ESCAPE_DIGITS=1` for the digit arm; `=0` forces off): input, target and `aux` are written through `text_escape.py` in `_mkrow`; the setting is recorded as `text_escape` in `compiled<tag>.meta.json` and **adopted by every later stage** when the variable is unset; a contradicting setting stops the run (`check_text_escape_matches`). Rewards are computed in the original character space (`compute_reward_metric` unescapes first), so an escaped and a raw dataset are scored alike; log lines (`[reward-sample]`) show the text with the layer undone. `write_text_escape_marker` puts `<stage-2 prefix>_text_escape.json` beside the weights (read by `eval_clean_val.py`; the OCR and reasoning stages do not read it yet, see below).
- **`T2T_EXTEND_FROM=<tag>`** (with `T2T_RUN_TAG`): the tagged dataset is an extension. `compile_extended_dataset` fetches only the nine new sources (`T2T_WIDE_SOURCES` selects a subset); `split_extended_dataset` copies the base tag's train and validation rows **with their split unchanged** (no row `t2t_stage1_long` trained on can land in a new validation set), reduces the deepmind_math training rows to `data.wide_deepmind_train_rows` (11,400; the 25k synthetic rows were about 90% of stage 2) and escapes the copied rows when the layer is on. The meta records `extends`, `stage2_set`, `text_escape`, `wide_sources`, `licenses`, `dropped` and the merged word caps. Later stages on the tag need only `T2T_RUN_TAG`: stage 2 takes `STAGE2_SOURCES` plus `WIDE_SOURCES` (`stage2_set()`), starts from `t2t_stage1_long` (`extended_stage1_prefix()`), and `extended_progress_seed()` counts the base tag's finished tune / screen / **stage 1** as done (only if its weights exist), so a stage-2 job on the new tag can never retrain stage 1 on it.
- **Sources** (field names and licenses checked against the live cards on 2026-10-24): `gsm8k` (MIT; calculator annotations removed, ends "The answer is N."), `orca_math` (MIT; 40k, de-duplicated and 13-gram-decontaminated against GSM8K train/test and the MATH test problems), `math_l1_3` (MIT; levels 1 to 3, 3k), `dolly_ctx` (CC BY-SA 3.0; closed QA / information extraction / summarization with a context), `sciq` (**CC BY-NC 3.0**), `arc` (CC BY-SA 4.0), `ecqa` (CDLA-Sharing 1.0; question + options -> answer and a free-flow explanation; added in place of unverifiable e-SNLI as the default explanation set), `esnli_expl` (**no license on the card**), `xsum` (**license "unknown" on the card**; the secondary mirror's CC BY-SA claim is not on the card). `check_license` reads the card, allows MIT / Apache / CC0 / CC BY(-SA) / CDLA, and refuses the rest unless **you** set `T2T_ALLOW_NONCOMMERCIAL=1` (sciq) or name the source in `T2T_ALLOW_UNVERIFIED_LICENSE` (esnli_expl, xsum); every decision is recorded in the meta. OpenBookQA (card "unknown") is not included. Worked-solution sources drop a row whose question is over the word cap instead of cutting it off. A row whose target does not fit the source's token cap (`WIDE_TARGET_CAPS`: gsm8k 160, orca 192, math 192, dolly 128, ecqa 128, esnli/xsum 48, sciq/arc 32) is **dropped, never truncated**, and so is a row that still has an unknown token after escaping; the rule is judged on the plain-escaped form so the three arms keep the same rows (the digit arm also needs its longer form to fit its caps, which are x1.75). Measured on the real data: GSM8K solutions median 66 tokens (97% fit 160), **Orca-Math answers median 153 (64% fit 192; the plan's 128 would have kept 39%)**, MATH levels 1 to 3 median 114 (84% fit 192). A named source that fails or is refused **stops the build before anything is written**.
- **Found by the live build** (real Hugging Face rows, scratchpad only; `STAGE2_WIDE_DATASETS.md`): joining the lines of GSM8K / Orca solutions with a bare space ran the steps together, so `_join_lines` now ends a line that has no punctuation with a full stop (single-line text is untouched); the characters still costing rows were spelled out in the text layer (`CHANGELOG_text_escape.md` Round 2); the e-SNLI id in the plan (`esnli`) is `esnli/esnli`; XSum and e-SNLI carry no usable license on their cards (the plan's CC BY-SA for XSum came from a mirror); OpenBookQA's card says "unknown".
- **`T2T_RL_MAX_TARGET_TOKENS=n`**: a training row with a longer target skips `t2t_rl_term` (the per-row sampled generation, the main cost) and trains supervised only (weight 1.0); announced in the log with the number of rows it affects. `target_cap_for()` replaces four dictionary lookups of the per-source target cap (default `max_target_len_overrides` is still exactly `{"asqa": 256}`).
- **Rewards**: `final_answer` (last `\boxed{}`, else the number after "answer is", else the last number; commas and trailing zeros normalized) and `worked_solution_reward` (half ROUGE-L, half "the final answers agree", the shape of asqa's reward) for gsm8k / orca_math / math_l1_3; every other new source uses the existing exact-or-ROUGE-L path.
New files: `build_wide_dataset.sh` (one job per arm: `ARM=escape` -> tag `wide`, `raw` -> `wide-raw`, `digits` -> `wide-dig`; refuses without the base files, leaves an existing tag alone, passes the license switches through and never sets them for you), `Logs/STAGE2_WIDE_DATASETS.md`.
Other changes: `submit_stage2_variants.sh` gets `STAGE1_FROM` (the tag whose stage-1 weights and progress the arms start from when the dataset tag differs; the dataset must already exist, because four parallel jobs must not build it at the same time; the meta must record `extends=<STAGE1_FROM>`) and `RL_MAX_TOKENS`; `eval_clean_val.py` gets `--free-run N` (reward, ROUGE-L, final-answer accuracy of worked solutions, loop rate, capped rate, distinct-2, unknown-glyph rate, dangling-escape rate, one example) and prints a NOTE when a checkpoint was trained in the other character space; `eval_clean_val.sh` takes `EVAL_OUT`; `mock_runs.py` gets `stage2-wide`; `text_to_text.sh` documents the variables.
Tests: `test_t2t_wide.py` (36: settings and adoption, `_mkrow`, rewards in the original space, caps incl. the digit arm, the license gate, the row filter, the nine loaders on recorded fixtures, an extension build in a temporary folder with the split, caps, meta, progress seed, contradiction and failure paths, the marker), `test_build_wide_dataset.py` (8), `test_stage2_variants.py` (+7: the depth arms on the wide dataset), `test_eval_clean_val.py` (+3), `test_text_escape.py` (22). A tripwire checks that the real progress files are unchanged.
Not done yet / limits: `ocr_to_text.py` and `reasoning_to_text.py` do not read the marker or apply the layer (to be done only if the escape is adopted after the trials); the educational agent's input/output hook likewise. The digit arm and the raw control exist to measure the layer, not because the result is known.
Verification done locally (nothing has run on the cluster): the unit and integration tests above (`test_t2t_wide` 37, `test_text_escape` 23, `test_build_wide_dataset` 8, `test_stage2_variants` 29, `test_eval_clean_val` 12 and the older `test_t2t_*`, `test_ocr_to_text`, `test_reasoning_phases`, `test_decoder_*`, `test_fixed_sequence`, all passing); **a live build** of the extension against the real Hugging Face rows (all nine sources, exit 0, in a scratchpad folder; see `STAGE2_WIDE_DATASETS.md`); **`python mock_runs.py stage2-wide --synthesize --device cpu`: 20 of 20 checks** (the extension built with recorded fixtures, then the real entry point for stage 2 with only `T2T_RUN_TAG`, the variant tag, 2 decoder layers, the RL cap and the replay set: stage 1 not rerun on the new tag, warm start from `t2t_stage1_long`, wide sources and the text layer adopted from the dataset's recording, marker written, extra decoder layer loaded through the tolerant path, new sources in the evaluation, reward samples shown with the layer undone, the project's own weights and progress files unchanged; 9.9 minutes on a laptop CPU). A first version of that scenario used 24 rows per source and hit the 40-minute limit on the CPU (functionally fine, too many evaluations); the committed one uses 6.
Dry run of the depth-arm command against the live-built dataset record printed four jobs `w1 w2 w4 w4tm` (1, 2, 4, 4+token-memory layers), `RL skipped above: 48 target tokens`, `Dataset record: extends=long stage2_set=wide text_escape={'version': 'v1', 'digits': False}`. For this much data the launcher's default `TIME=08:00:00` is likely short (an epoch of about 115k rows is my estimate at 30 to 60 minutes on 5 nodes; the first log gives the real figure): use `TIME=12:00:00`; a job that hits the limit resumes from its latest checkpoint when the same command is run again.

## Round 29 -- the full-data stage 2: every row that fits, longer targets, epoch windows (2026-10-27)
Request: "Go ahead with the larger dataset size. I assumed that when you developed the datasets you used all of the datasets. Can you make this work?", then "the effectiveness of the model matters more than the deadline so I want you to focus on that instead of speed". Backups of the changed files were kept in the session scratchpad. Everything is opt-in; with none of the new variables set, the tags `wide`, `wide-raw`, `wide-dig` and every earlier run behave as before.

What was wrong with the first wide build (read from `compiled_wide.meta.json`; details and the table in `STAGE2_WIDE_DATASETS.md`, addendum): it was not built from all rows. Orca-Math kept 40,000 of 200,035 (row cap), and only about 32% of its answers fit the 192-token cap (88,610 of the 131,106 rows examined were dropped for length), XSum kept 10,000 of 204,045 (row cap), MATH used levels 1 to 3. My Round 28 statement "Orca-Math median 153 (64% fit 192)" came from a partial sample and is wrong, and so was my later "Orca 40k to 120k" estimate (the 192-token cap would have allowed about 64,000).

`text_to_text.py` (new variables, default off):
- **`T2T_WIDE_FULL=1`**: the row caps of the wide sources (`data.orca_math_cap`, `xsum_cap`, `sciq_cap`, `gsm8k_cap`, `math_l1_3_cap`, ...) are set to none, and the target token caps become `FULL_TARGET_CAPS` (gsm8k 256, orca_math 512, math_l1_3 384, dolly_ctx 256, ecqa 256, esnli_expl 48, xsum 64, sciq 32, arc 32; a longer target is still dropped, never truncated). `wide_target_caps()` resolves the caps in this order: `target_caps` recorded in the dataset meta (so **every later stage adopts the caps of the build without any variable**), else `FULL_TARGET_CAPS` while building with `T2T_WIDE_FULL=1`, else the old `WIDE_TARGET_CAPS`. `target_cap_for` and the row filter use it. The meta of an extended build now also records `full`, `target_caps` and `math_levels`; the "compiled dataset already present" line prints `full-data build, target caps {...}`.
- **`T2T_MATH_LEVELS=1,2,3,4,5`** (default `1,2,3` without full mode, `1..5` with it): the MATH levels of `math_l1_3`; values outside 1 to 5 stop the run.
- **`T2T_EPOCH_WINDOWS='{"xsum": 60000}'`**: a source with more training rows than its window contributes only that many rows to each epoch (`build_window_pools`, `window_rows_for_epoch`: one fixed shuffled order per source, consecutive windows that wrap, so every row is used before any is repeated; the same number of rows in every epoch, a resumed run rebuilds the window from the epoch number). The validation rows of the source stay whole. Names that are not stage sources stop the run before training; a bad value (not a JSON object of positive integers) raises. The window is applied before the stage-1 replay share is computed, so the replay share follows the epoch's size, and `total_steps` and the learning-rate schedule use the windowed epoch size.
- Shell scripts: `build_wide_dataset.sh` gets **`ARM=full`** (tag `wide-full`, escape layer on, `T2T_WIDE_FULL=1`; the other arms unset `T2T_WIDE_FULL`, and no arm passes `T2T_EPOCH_WINDOWS` to a build); `submit_stage2_variants.sh` gets **`WINDOWS='{"xsum": 60000}'`** (checked as a JSON object of positive integers before anything is submitted; exported to every variant; unset otherwise, so a stray shell variable cannot leak).
- `mock_runs.py stage2-wide` now mirrors the handed commands: it builds with `T2T_RUN_TAG=wide-full T2T_WIDE_FULL=1 T2T_TEXT_ESCAPE=1` (as `build_wide_dataset.sh ARM=full` does), then runs stage 2 with only the dataset tag typed plus the variant tag, 2 decoder layers, the RL cap, the replay and `T2T_EPOCH_WINDOWS={"gsm8k": 2}`; it checks the meta (`full`, orca cap 512, MATH levels 1 to 5), the window line, the adopted caps and the new file names.
Tests: `test_t2t_wide.py` 46 (+9: full-mode defaults unchanged, full-mode caps, MATH levels incl. bad values, caps written to the meta and adopted by a later stage, the default build keeps the old Orca count, window parsing, pools only for sources larger than their window, constant window size and full coverage before repeats, two windowed sources), `test_build_wide_dataset.py` 13 (+5), `test_stage2_variants.py` 32 (+3: windows reach every job and are off by default, no leak from the shell, bad values refused). Earlier suites unchanged and passing: `test_t2t_data_caps` 18, `round23` 12, `round24` 18, `round25` 18, `round26` 20, `test_eval_clean_val` 12, `test_diagnose_decoder` 24, `test_text_escape` 23, `test_ocr_to_text` 37, `test_reasoning_phases` 55, `test_decoder_layers` 22, `test_fixed_sequence` 26.

Also changed: `diagnose_decoder.sh` gets the opt-in labels `f1`, `f4` (tag `wide-full`, weights `t2t_stage2_wide-full_f1` / `_f4`) and `w1f` (the earlier `t2t_stage2_wide_w1` on the validation rows of `wide-full`); the default list is unchanged (+1 test in `test_diagnose_decoder.py`, 25). The validation rows of the base sources are identical across tags (the base split is copied unchanged); the new sources' validation rows are a random 5% of a different row list per tag, so `w1f` is the like-for-like comparison and favours w1 (some of those rows were in its training set). `text_to_text.sh` documents the new variables in its header (comments only).
Verification (local, nothing has run on the cluster): the test suites listed above; **`python mock_runs.py stage2-wide --synthesize` on the CPU: 22 of 22 checks** (the build as `ARM=full` runs it, then the real entry point with only the dataset tag and the variant settings: meta `full` / orca cap 512 / MATH levels 1 to 5, the window line `T2T_EPOCH_WINDOWS={'gsm8k': 2}: pools {'gsm8k': 5}, 68 of the 71 stage rows per epoch`, caps adopted, warm start from `t2t_stage1_long`, marker, own progress file, the project's own files unchanged; 10.6 minutes). `DRY_RUN=1 ARM=full ./build_wide_dataset.sh` against the real scratch paths prints tag `wide-full`, "every row that fits: 1" and the MATH levels line, and runs nothing.
Cost estimate (mine, to be replaced by the first epoch's log): w1 ran 12 epochs of about 106,000 rows (96,399 + 9,640 replay) in about 4.7 hours, about 23 minutes per epoch on 5 nodes. The full dataset with `WINDOWS='{"xsum": 60000}'` is about 250,000 rows per epoch with much longer targets (Orca's median is above 150 tokens against a few tens elsewhere); rows above 48 target tokens skip the sampled-generation term, which is the expensive part, so I expect 1 to 1.5 hours per epoch, 12 epochs in 12 to 18 hours. Use `TIME=24:00:00`; a job that reaches the limit resumes from its latest checkpoint when the same command is run again.

Why this and not another lever (from the decoder diagnosis, `CHANGELOG_diagnose_decoder.md` Round 2): the state carries the question (retrieval 0.41 against 0.042 chance), the decoder does not turn it into text (teacher-forced next-token accuracy 0.20 to 0.34, loops from the gold prefix 55 to 67%); depth and token memory changed nothing. My inference, not proven: a 63M-parameter decoder trained on about 6 million target tokens is short of text. The full build raises that to about 50 million without changing the architecture, so it is also a test of the inference: if the free-running text and the teacher-forced accuracy do not move, data volume is not the lever and a language-model pretraining of the decoder is next.
Open choices (not made for you): MetaMathQA (MIT, 395k rows, derived from GSM8K and MATH training sets) as one more worked-solution source; an ablation of the stage-1 auxiliary terms (blank / repetition / closeness penalties) that may hurt language-model quality; decoder pretraining on a large text corpus.

## Round 30 -- the full-data stage 2 as one dependency chain (2026-10-27)
Request: "Can you chain these jobs with dependencies so I can run the commands directly? Also, can you review the dry run attached below to clear the command?" Backup of `submit_stage2_variants.sh` before the edit is in the session scratchpad.
- **Review of the user's dry run of `ARM=full ./build_wide_dataset.sh`**: it shows tag `wide-full`, extends `long`, escape layer on without digits, `every row that fits: 1` (that is `T2T_WIDE_FULL=1`), the eight sources (e-SNLI left out on purpose: its download fails on the cluster), MATH levels at the full-mode default 1 to 5, the two licence switches exactly as the user typed them, and the cluster's own Python. It passed the launcher's checks (base files present, no `wide-full` yet). What a dry run cannot show: the Hugging Face downloads, the licence-card reads and the Orca-Math decontamination, all of which run in the job and stop it before anything is written if one fails (a failed build leaves no tagged files, so it can simply be resubmitted).
- **`chain_full_stage2.sh`** (new; login node, `DRY_RUN=1` first): one command submits the build, the variants, the evaluations and the diagnosis, every arrow `--dependency=afterok:<job> --kill-on-invalid-dep=yes`:
  `build (ARM=full, 8 h)` -> `f1`, `f4` (parallel, 36 h each; `submit_stage2_variants.sh` with `AFTER=<build>`) -> `eval_f1` (after f1 only), `eval_f4` (after f4 only), `diagnose` (after both). The evaluations run `eval_clean_val.sh` on `T2T_RUN_TAG=wide-full` for the variant and the earlier arm with the same depth (w1 / w4; omitted with a NOTE when those weights are missing), `--n-per-source 200 --free-run 60`, results in `eval_<variant>.json`; the diagnosis runs `ONLY="f1 f4 w1f"`. Token-memory variants get `T2T_DECODER_TOKEN_MEMORY=1` in their evaluation.
  - Everything is checked before the first `sbatch`: the files, a queued `build_wide*` job (a second build into one tag would collide), **the licence switches** (it stops and names the switch when a source it is about to build needs one; it never sets them), and the variants launcher's own preflight (stage-1 weights, tag names, windows, queue) run as a dry run first, so a refusal cannot leave a build job behind. An existing `compiled_wide-full.csv` skips the build (the variants then do not wait). A failure part-way cancels everything submitted by this call (the job list `chain_full_stage2_<time>.jobs`).
  - The training and evaluation jobs do not inherit the build's variables (`T2T_WIDE_SOURCES`, the licence switches, `T2T_WIDE_FULL`, ...).
  - A variant that stops at its time limit is not a success, so its evaluations are cancelled rather than run on half-trained weights; the end of the output prints the evaluation commands for submitting them by hand after the variant has been resumed.
  - Defaults: `EPOCHS=12 PATIENCE=2 REPLAY=0.1 RL_MAX_TOKENS=48 WINDOWS='{"xsum": 60000}' VARIANTS="f1:1 f4:4"`, `TIME=36:00:00` for each variant (24 h in my earlier message; my estimate of 12 to 18 hours is uncertain, so the limit leaves room for a slower epoch, and a limit that is too low costs a requeue and the cancelled evaluations), `BUILD_TIME=08:00:00 EVAL_TIME=04:00:00 DIAG_TIME=04:00:00`.
- **`submit_stage2_variants.sh` `AFTER=<job id>[:<job id>]`**: every variant gets `--dependency=afterok:<ids> --kill-on-invalid-dep=yes`; a dataset record that does not exist yet is then a NOTE instead of an error (the build writes it first), but a record that does exist is still checked (`extends`). In `MODE=chain` a later variant waits for `afterok:<ids>,afterany:<previous>` (a job cancelled for an unsatisfiable dependency counts as terminated for afterany, the same reasoning as `submit_encoder_chain.sh`). Without `AFTER` the submitted commands are unchanged. A malformed value is refused before anything is submitted.
- Tests: `test_chain_full_stage2.py` (11, with stand-ins for sbatch / squeue / scancel running the exact commands handed to the user: order and dependencies of the six jobs, the environment each gets, existing dataset, dry run, licence refusals, launcher refusal leaves nothing behind, bad windows, queued build, cancel on a failed submission at two positions, variants the diagnosis does not know, token memory, the real project untouched), `test_stage2_variants.py` 37 (+5 for `AFTER`).
- Dry run against the real paths (nothing submitted): prints the six `sbatch` lines with the dependencies above and the three manual evaluation commands.

## Round 31 -- a full quota went unnoticed for 18 hours: checkpoint guards (2026-10-28)
Request: go through the finished build (4889110) and the failed f1 (4889111), check whether the running f4 (4889112) has an issue that can be mitigated, and plan the next steps for f1. Findings: `Logs/RUNS_CATALOG.md` section 23. In short: the build is fine; f1 and f4 both stopped being able to write checkpoints after their first one (19:50 and 20:06 on 10-27; `PytorchStreamWriter file write failed`, probably a full quota or disk, not read from the cluster), `save_checkpoint` skipped every failed save by design, f1 trained 12 epochs without keeping anything and died in the final `_strip_training_state`; f4 is doing the same. Backups of the changed files are in the session scratchpad.
`text_to_text.py` (the first two are opt-in; the launcher turns them on for the stage-2 variants; the third fires only on a failure):
- **`T2T_CKPT_MAX_FAILS=n`** (default 0 = off): the n-th CONSECUTIVE `save_checkpoint` that fails after its own retries raises a `RuntimeError` that names the cause (full disk or quota, files on disk are from the last good save, resubmit the same command to resume) instead of being skipped again; a good save resets the count. A single transient GPFS failure is still survived, which was the reason the swallowing exists. The skip message shows `(k in a row; the job stops at n)` when the option is on.
- **`T2T_CKPT_PREFLIGHT_GB=g`** (default 0 = off): at the start of `train_stage`, rank 0 writes `g` GB of zeros into the weights folder, fsyncs and deletes them (`checkpoint_space_preflight`); a failure stops the job before it trains with a message naming the folder and the OS error. `statvfs` does not show a GPFS quota, so real bytes are the test. Takes seconds to a minute for 12 GB.
- **The stage is not completed on stale weights** (not behind an option): if the last `save_checkpoint` of a stage failed (`CKPT_STATE["consecutive"] > 0`), `train_stage` raises before `_strip_training_state` and the completion message, so the progress file never lists a stage whose result on disk is older than the end of training. Before, f1 ended in the error of the strip step by luck: with space for that one write the stage would have been "completed" with the epoch-0 weights.
`submit_stage2_variants.sh`: `CKPT_MAX_FAILS` (default 3) and `CKPT_PREFLIGHT_GB` (default 12: a 4-layer checkpoint set is about 4 GB, a save holds the old and the new set, and the `best` set is added) export the two variables to every variant; 0 turns either off; malformed values are refused before anything is submitted; a stray shell value does not leak when the option is 0. `chain_full_stage2.sh` calls the launcher, so the chain has both guards by default. `text_to_text.sh` documents the variables. The jobs already running (f4) have the old code and cannot be changed.
Tests: `test_ckpt_guard.py` (14: the parsing, the preflight with a good and a failing write and nothing left behind, `save_checkpoint` counting and raising, reset by a success, the log line, the source order of the stage-end check and the preflight), `test_stage2_variants.py` 41 (+4), `test_chain_full_stage2.py` 11 unchanged and passing. `mock_runs.py ckpt-guard` runs the real entry point on tiny data with `torch.save` failing after the first checkpoint set (a `sitecustomize` hook in the mock's temporary folder, the same error text as the job): defaults (the stage ends with an error saying it is not complete, and is not recorded as done), `T2T_CKPT_MAX_FAILS=2` (stops at the second failed save), the preflight on a good disk (passes, file removed, stage completes) and on a failing write (stops before the first epoch).
- Verification added the same day: `python mock_runs.py ckpt-guard --synthesize` on the CPU: **11 of 11 checks** (with every save after the first set failing: the default run goes on, ends with the error that the stage is NOT marked complete and is not recorded as done; `T2T_CKPT_MAX_FAILS=2` stops at the second failed save in 2 minutes; `T2T_CKPT_PREFLIGHT_GB=0.02` passes on a good disk, removes its file and the stage completes; with a failing write (EDQUOT) the job stops in the preflight before any epoch; the project's own weights and progress files unchanged).
- New `move_weights_to_scratch.sh` (+ `test_move_weights.py`, 14 tests): verified copy of weights to scratch, `archive` and `relocate` modes; see `CLEANUP_LOG.md`, twenty-second pass. The mount cannot do the move itself (under 1 MB/s, rename across barn and scratch refused), so the user runs it on the login node.

## Round 32 -- the loss-recipe trials (2026-10-28)
Request: "can you set up the trials in this case?" after the reading in `RUNS_CATALOG.md` section 23 (update of 10-28): the training cross-entropy (4 to 5 nats) is as high as the validation cross-entropy (5.2 to 5.6), so the decoder underfits and four times more text changed nothing; the suspect is the loss recipe built against the stage-1 collapses. Backups of the changed files are in the session scratchpad. Nothing changes for existing commands.
- **`chain_loss_ablation.sh`** (new; login node, `DRY_RUN=1` first): three stage-2 runs on the old `wide` dataset, one decoder layer, 4 epochs, replay 0.1, 5 nodes each, run limit 6 h, own tags `t2t_stage2_wide_<arm>`, then one `diagnose_decoder.sh` job after all three (`--dependency=afterok:<ids> --kill-on-invalid-dep=yes`). Arms: **b0** the current recipe (control; RL skipped above 48 target tokens as in w1); **s0** `reward.scheduled_sampling_prob = 0` (35% of the training rows used the model's own greedy rollout as decoder input with the gold text as target); **ce** cross-entropy only for the decoder: scheduled sampling, self-correction, Brier, blank-answer, repetition, content-closeness and length-closeness terms, decoder-diversity and contrastive terms and the entropy bonus all 0, and `RL_MAX_TOKENS=1` (every row skips the sampled-generation RL term and trains supervised only). The state-health terms (KoLeo on the state and the encoder output, salience-gate terms) and the ponder cost stay on in every arm, so the state cannot collapse while the decoder is tested. Before the first `sbatch` it dry-runs the variants launcher for every arm (finished tags, missing dataset record, malformed overrides stop everything), refuses while a `t2t_s2_*` job is queued (FORCE=1), and cancels what it submitted if a submission fails part-way. `PRINT_ARMS=1` prints the arms as JSON (used by the tests and the mock run).
- **`submit_stage2_variants.sh` `EXTRA_OVERRIDES='{...}'`**: a JSON object of dotted `T2T_OVERRIDES` keys merged into the run's overrides; refused before anything is submitted when it is not valid JSON, not an object, or repeats a key the launcher sets itself (`epochs_stage2`, `global.checkpoint_every_batches`, `hp.learning_rate`, `hp.warmup_steps`). An unknown key still stops the job at import (`apply_overrides` raises); the tests check every key of every arm against the real `HYPERPARAMS`.
- **`diagnose_decoder.sh`**: opt-in labels `b0`, `s0`, `ce` (tag `wide`, 1 layer, weights `t2t_stage2_wide_<arm>`); the default list is unchanged.
- Comparison caveat: the composite `val_loss` in the logs is NOT comparable between the arms (the `ce` arm has no auxiliary terms in it), so the arms are compared by `diagnose_decoder.py` (pure teacher-forced cross-entropy per position bucket, top-1, loops from the gold prefix and from the start) and by the rewards of the log.
- Tests: `test_chain_loss_ablation.py` (15: the printed arms; every key exists in the real `HYPERPARAMS`; b0 changes nothing; s0 changes only scheduled sampling; ce zeroes exactly the fourteen decoder-side values, each of them non-zero before, and leaves cross-entropy, KoLeo, salience and ponder untouched; the jobs, dependencies and per-arm environments; dry run; a subset of arms; unknown arm; missing dataset record, finished tag and queued job stop everything before the first `sbatch`; cancellation on a failed submission; the real project untouched), `test_stage2_variants.py` 44 (+3 for `EXTRA_OVERRIDES`), `test_diagnose_decoder.py` 26 (+1).
- `mock_runs.py ablation`: runs the REAL chain script and launcher in a sandbox copy against a stand-in `sbatch` that records each job's environment, checks the recipes (RL caps 48 / 48 / 1, replay, tags, guards, the diagnosis dependency), imports `text_to_text.py` under each arm's recorded environment and checks the coefficients the module sees, and runs a tiny stage 2 of the `ce` arm under its recorded environment (dataset swapped for the mock's, sizes cut down, the 12 GB preflight cut to 20 MB; result below).
- Not run on the cluster. Dry run against the real project printed the three `sbatch` lines and the diagnosis with `afterok` on all three.
- Result of `python mock_runs.py ablation --synthesize` on the CPU: **14 of 14 checks** (the real chain and launcher against the recording `sbatch`: four jobs, RL caps 48 / 48 / 1, replay 0.1, own tags, guards 3 / 12, the diagnosis `afterok:5001:5002:5003` with `ONLY=b0 s0 ce`; the module under each arm's recorded environment sees scheduled sampling 0.35 / 0 / 0, Brier end 0.3 / 0.3 / 0, self-correct 0.15 / 0.15 / 0, decoder diversity 0.5 / 0.5 / 0, KoLeo 1.0 in all three, RL cap 48 / 48 / 1; the tiny stage 2 of the `ce` arm under its recorded environment exits cleanly in 2.5 minutes, announces `T2T_RL_MAX_TARGET_TOKENS=1: 20 of 20 training rows`, passes the checkpoint preflight and writes `t2t_stage2_long_ce_*` weights; the project's own weights and progress files unchanged). Deviations from the handed command, all in the mock only: dataset `long` instead of `wide`, 2 epochs and a batch of 2 instead of 4 epochs, the 12 GB preflight cut to 20 MB.
- Found while testing: launcher calls made in the same second share one job-list file (`stage2_variants_<second>.jobs`), so after a failed submission the launcher's clean-up and the chain's clean-up may both cancel the same ids (harmless; the test accepts it).
- Results of the Round 32 trials (jobs 4891389 to 4891392): see `RUNS_CATALOG.md` section 24. Scheduled sampling off lowers the pure cross-entropy by 0.24 nats at equal schedule (5.10 to 4.87) and the loops from 0.60 to 0.38 to 0.45; the other recipe terms make no measurable difference but double the run time (ce 41 min, s0 75 min, b0 87 min). Not a cure at 4 epochs: the 12-epoch old-recipe w1 (4.42) is still ahead. No code change.

## Round 33 -- the three runs with the corrected recipe (2026-10-29)
Request: "Let's do the 3 simultaneous runs. Once complete, we can decide on further steps", after the trial results of `RUNS_CATALOG.md` section 24 (scheduled sampling off lowers the pure cross-entropy by 0.24 nats at equal schedule; the other recipe terms make no difference but double the time). Backups of the changed files are in the session scratchpad.
- **`chain_ce_runs.sh`** (new; login node, `DRY_RUN=1` first): the `ce` recipe (read from `chain_loss_ablation.sh` through `PRINT_ARMS`, so it exists in one place; RL cap 1, the fourteen decoder-side values 0, the state-health terms on) with one decoder layer, replay 0.1, the checkpoint guards on, in three runs: **cw** (tag `wide`, 12 epochs, patience 3, 6 h limit: the like-for-like comparison with w1), **cf** (tag `wide-full`, 12 epochs, patience 2, XSum window 60,000, 24 h limit: the data test under the corrected recipe; my estimate 8 to 10 hours), **ctm** (tag `wide`, 4 epochs, the gated token memory on, 4 h limit: compare with the 4-epoch `ce` arm). Two diagnosis jobs: `diagnose_ce_wide` after cw and ctm (the short runs are read hours before cf), `diagnose_ce_full` after cf, with `w1f` (the old w1 on the validation rows of `wide-full`) for a like-for-like base. Preflight, per-run launcher dry runs before the first `sbatch`, refusal while a `t2t_s2_*` job is queued (FORCE=1), cancellation on a failed submission, `PRINT_RUNS=1` as in the ablation chain.
- **`diagnose_decoder.py`**: prints and stores the learned gate of the token-memory block (`token_memory_gate`; None for a decoder without the block). The block is a ReZero gate that starts at 0, so it does nothing until the gate moves, and its attention weights get no gradient while the gate is 0; a gate still near 0 after training means the exact-input-token path was never used (the logs of the earlier w4tm run did not record it, so that case is open). `diagnose_decoder.sh` gets the labels `cw`, `cf`, `ctm` (the last with token memory on).
- Tests: `test_chain_ce_runs.py` (11: the printed runs; the recipe equals the `ce` arm of the ablation exactly; the five jobs with their environments and dependencies; dry run; subsets; unknown run; missing full-data record, finished tag and queued job stop everything before the first `sbatch`; cancellation; the real project untouched), `test_diagnose_decoder.py` 29 (+2 gate readout, +1 labels).
- `mock_runs.py ce-runs`: the real chain against the recording `sbatch`, the recorded environments of the three runs checked (tags, epochs, patience, window, token memory, RL cap, guards, dependencies), then a tiny stage 2 under the recorded environment of ctm (token memory on one layer, the new combination) and of cw (patience 3: baseline and early stopping); result below.
- Reading, written before the results (also in the script header): a clear win for cw is a pure teacher-forced cross-entropy on the long targets of about 4.1 or lower (w1 4.42) with loops from the start about 0.3 or lower (w1 0.60); cf must beat cw on the same recipe, measured against w1f on the validation rows of `wide-full`; ctm helps if its copy-token cross-entropy falls clearly below the 4.59 of `ce` and its gate has left 0.
- Result of `python mock_runs.py ce-runs --synthesize` on the CPU: **13 of 13 checks** (the real chain against the recording `sbatch`: five jobs; the recorded environments of cw / cf / ctm carry their tags, epochs 12 / 12 / 4, patience 3 / 2 / none, the XSum window only on cf, token memory only on ctm, RL cap 1 and guards 3 / 12 on all; the diagnoses `afterok:5001:5003` with `ONLY=cw ctm` and `afterok:5002` with `ONLY=cf w1f`; a tiny stage 2 under the recorded environment of ctm, the token-memory block on one layer, completes in 2.6 minutes, every row skips the RL term, the block is loaded through the tolerant path as a new module; the same under cw's environment completes in 2.4 minutes with the baseline of the starting weights measured; the project's own files unchanged). Deviations from the handed commands, in the mock only: dataset `long` instead of `wide` / `wide-full`, 2 epochs and a batch of 2, the 12 GB preflight cut to 20 MB. The cf combination (full data, windows, patience) was covered by `stage2-wide`, the ce recipe by `ablation`; their union was not run as one job.
- Results of the Round 33 runs (jobs 4891560 to 4891564): see `RUNS_CATALOG.md` section 25. cw beats w1 on every measure but not the stated threshold; cf on 4 times the text with the corrected recipe lowers the pure cross-entropy by 1.0 nats against w1f on the same rows (4.42 to 3.42), top-1 0.25 to 0.39, loops from the start 0.57 to 0.40, and was still improving at epoch 11 (5.3 hours for 12 epochs); ctm's token-memory gate stayed at -0.0005, so token memory was never used and the arm says nothing about it. No code change.
- Evaluation of cf (job 4891798, `eval_cf.json`): see `RUNS_CATALOG.md` section 25. Retention gate passed (trivia_qa seen rows 0.870 against p1 0.885); large gains on orca_math, xsum, ecqa; regressions on sciq (0.785 to 0.210), arc (0.754 to 0.329) and dolly_ctx, whose share of each epoch fell by 2.5 times; free-run final answers still about 0. No code change.
- `eval_clean_val.py --train-csv` accepts several comma-separated files (a row is "clean" only if it is in none of them), so that checkpoints of different dataset tags can be compared on rows none of them trained on (`split_paths`, +2 tests, 14 in all). Found because the tag-relative "clean" rows of `eval_cf.json` were mostly in w1's training set (see the CORRECTION in `RUNS_CATALOG.md` section 25: the sciq / arc / dolly_ctx "regressions" of cf were memory of w1, not regressions). Results of job 4891803 (w1, b0, s0, ce, cw on the `wide` validation rows) are in the same section.
- Results of the clean cross-dataset comparison (job 4891883): `RUNS_CATALOG.md` section 25. cf is better than w1 and cw on the sources where text was added (orca_math first-token accuracy 0.40 to 0.66, xsum cross-entropy 5.7 to 4.7, reward 2 to 3 times) and equal elsewhere (sciq 0.16 in all three); no regression; the retention gate is passed (0.855). Final answers still 0 to 5%. No code change.

## Round 34 -- the token-memory screen: a gate that can open (2026-10-30)
Request: the user approved the three steps proposed after the clean comparison (token-memory screen, then continue cf with the winning setting, then more worked-solution data) and asked for the remnants of the trials to be removed first (done, `CLEANUP_LOG.md` twenty-third pass). Backups of the changed files are in the session scratchpad.
- **`T2T_TOKEN_MEMORY_GATE_INIT=<g>`** (`models/Experts/TextOutput.py`, default 0 = unchanged): the starting value of the ReZero gate of the token-memory block (`GatedTokenMemory(gate_init=...)`, `TextOutputExpert(token_memory_gate_init=...)`). With a gate of exactly 0 the block's attention weights get no gradient until the gate moves, and a gate fed only by an untrained attention did not move (-0.0005 after four epochs in `ctm`); a small positive start lets the attention learn from the first step. A checkpoint that already has the block keeps its own gate (test); a bad value raises. Tests: `test_decoder_layers.py` 27 (+5).
- **`submit_stage2_variants.sh` `TM_GATE_INIT=<g>`**: exported as `T2T_TOKEN_MEMORY_GATE_INIT` for the variants marked `:tm` only (a stray shell value never leaks; a malformed value is refused before anything is submitted). +3 tests (47).
- **`chain_ce_runs.sh` runs `tm1` and `tm3`** (select with `RUNS="tm1 tm3"`; the default runs are unchanged): the `ce` recipe with token memory, tag `wide`, 4 epochs, one layer, gate start 0.1 and 0.3, one diagnosis job after both; `diagnose_decoder.sh` gets the labels `tm1`, `tm3` (token memory on). Reading, written before the results: the block helps if the copy-token cross-entropy falls clearly below the 4.59 of the 4-epoch `ce` arm (and the first-token accuracy on sciq / arc, answers that sit in the support text, rises), and the printed gate has stayed away from 0; a gate that returned to about 0 means the block was not wanted. Tests: `test_chain_ce_runs.py` 13 (+2), `test_diagnose_decoder.py` 30 (+1).
- **`mock_runs.py tm-screen`**: the real chain against the recording `sbatch`, the recorded environments of tm1 / tm3 checked (token memory, gate starts, ce recipe, 4 epochs, no patience, the diagnosis dependency), the expert built under tm1's environment starts with gate 0.1, and a tiny stage 2 under tm1's recorded environment completes and saves a decoder whose gate has moved (0.1000 to 0.1008): **9 of 9 checks**. Dry run against the real project prints the two runs and the diagnosis.
- The continuation of cf with the winning setting (`INIT=t2t_stage2_wide-full_cf`, token memory on, the new block loaded as a missing module) and the MetaMathQA source follow the result of the screen; not built yet.

## Round 35 -- mock fit runs of the OCR and reasoning stages, and the curriculum analysis (2026-10-30)
Request: "create a mock training run for the OCR to text sequence and reasoning with text with the stage 1 decoder ... to verify that the processes fit the data at all and anticipate any faults", then "analyze the curriculum for the reasoning stages to anticipate if the process needs more data to prevent overfitting" (OCR not a worry). Backups of the changed files are in the session scratchpad.
- **`mock_runs.py fit`** (also `fit-ocr`, `fit-reasoning`; options `--fit-epochs`, `--fit-ocr-epochs`, `--fit-rows`): the REAL entry points on a handful of rows with the validation set equal to the training set: `ocr_to_text.py` (12 rendered pages, no text replay so that the validation holds only what it trains on, 20 epochs, batch 2, learning rate 5e-4), then `reasoning_to_text.py` phases `trm_text`, `trm_ocr`, `vae_text` in order from the OCR weights (`MOCK_FIT=1` in the fixture driver replaces `split_by_group` by "validation = training"; tune and traj_gen stages run as in the real launcher). Per stage it checks that epoch lines are printed, that loss and reward stay finite, that the validation loss falls to at most 60% of the first epoch's and that the mean reward rises by at least 0.1 (`check_fit`, `epoch_series`; 8 tests in `test_mock_fit_helpers.py`); a phase refused or not completing, a traceback and a deleted weight file are failures. Locally the weights are synthesized (stage-1-shaped, random); on the cluster `sbatch mock_runs.sh fit --from-csv <data dir> --prefix t2t_stage1_long --device auto` uses the real stage-1 weights and real rows and also runs the **forgetting probe**: the cross-entropy of the decoder on 12 real long-target text rows per source (asqa, deepmind_math, minerva_math, trivia_qa) through the weights of the start and of each stage (`FORGET_PROBE`, loads every stage's combine / router / registry tolerantly like the evaluation script; exercised locally on fixture rows). `mock_runs.sh` documents the new scenarios.
- **`analyze_reasoning_curriculum.py`** (new, read-only): parameters per phase counted on the real model, rows and answer tokens per source after the script's caps, epochs, optimizer steps, passes per source over the whole curriculum, and flags. Results and recommendations: `Logs/REASONING_CURRICULUM_ANALYSIS.md`.
- Results of the fit runs: `RUNS_CATALOG.md` section 27.
- Additions to Round 35 after the first runs: the fit scenarios gained `ocr_state_distinctness` (pooled-state cosine and effective rank of the rows before and after the OCR stage; a hard check below cosine 0.9 when the OCR encoder file is real, informational with a random encoder), an informational reward check for random encoders, the OCR page size 896 on a GPU (224 on a CPU), and the forgetting probe now loads combine, router and the decoder's own file (the registry of a reasoning phase has five experts and was refused). Results and the faults found: `RUNS_CATALOG.md` section 27 and `REASONING_CURRICULUM_ANALYSIS.md` section 6. Verification: `fit-reasoning` 29 of 29, `fit-ocr` 13 of 13 locally (random encoders), the probes exercised on the kept weights of all three reasoning phases, `test_mock_fit_helpers.py` 8.

## Round 36 -- the checkpoint guards in the three later stages (2026-10-30)
Request: "Go ahead with the checkpoint guards" (the proposal at the end of Round 35: the OCR, reasoning and image stages swallow a failed checkpoint save exactly as `text_to_text.py` did when f1 lost 18 hours). `text_to_text.py` itself is unchanged. Details and per-script logs: `CHANGELOG_ocr_to_text.md` Round 3, `CHANGELOG_reasoning_to_text.md` Round 4, `CHANGELOG_image_to_text.md` Round 1.
- Opt-in options with the same meaning as `T2T_CKPT_MAX_FAILS` / `T2T_CKPT_PREFLIGHT_GB`: `OCR2T_*`, `R2T_*`, `IMG2T_*` `CKPT_MAX_FAILS` and `CKPT_PREFLIGHT_GB` (default 0 = off in the scripts; the launchers `ocr_to_text.sh`, `reasoning_to_text.sh`, `image_to_text.sh` default them to 3 and 12 unless the variable is already exported). The stage-end check (a stage whose last save failed is not completed and not stripped) is unconditional.
- `test_stage_ckpt_guards.py` (new, 12 tests); `test_ocr_to_text.py` expects 5 `os.remove(` calls instead of 4 (the preflight's temporary file). `mock_runs.py ckpt-guard-stages` (new scenario; the hook now takes its file-name pattern from `MOCK_FAIL_MATCH`): the OCR stage and the reasoning phase `trm_text` through their real entry points with injected save failures: **13 of 13 checks**.
- Not ported (not asked): `enc_pre.py` has similar save handling; `image_to_text.py` was only given the guards (no mock of its entry point).

## Round 37 -- results of the token-memory screen and of the cluster fit mock; `mock_runs.py --fit-lr` (2026-10-30)
Request: the user reported jobs 4892868 (tm1), 4892869 (tm3) and 4892870 (`diagnose_ce_wide`) as finished and asked for next steps; the cluster `fit` mock (4892873) had finished as well. Backup of `mock_runs.py` before the change: session scratchpad (`mock_runs.py.before_fitlr`).
- **Token-memory screen: no effect.** Copy-token CE 4.59 (tm1) and 4.58 (tm3) against 4.60 of the 4-epoch `ce` arm, overall CE 4.86 / 4.84 against 4.87, and the gate did not open (0.1000 to 0.0968, 0.3000 to 0.2949). By the rule written beforehand the block does not help at this training length. Table and reading: `RUNS_CATALOG.md` section 26a.
- **Cluster fit mock (38 of 41 checks):** the OCR stage fits (reward 0.08 to 1.00), trm_text fits, trm_ocr and vae_text fit more slowly than the mock's 60% threshold (ratios 0.63 and 0.62; rewards double); the OCR pooled-state check failed (cosine 0.995; question-alone states 0.31 to 0.999) in a regime of rate 5e-4, 12 rows and no replay; the forgetting probe shows the decoder's cross-entropy on real long text rising from 11 to 27 nats across the stages (trivia_qa 1.6 to 19.5). Details and what they do and do not show: `RUNS_CATALOG.md` section 27a.
- **`mock_runs.py --fit-lr <rate>`** (new option, default 5e-4 = unchanged): the learning rate of the OCR stage and of the reasoning phases in the `fit*` scenarios, so that the state and forgetting measurements can be repeated at a rate inside the real stage's search range. `test_mock_fit_helpers.py` +1 test (9). The cluster command in `mock_runs.sh` is unchanged; add `--fit-lr 1e-4`.

## Round 38 -- the A/B continuation of cf: `chain_ce_runs.sh` runs `cx` and `cxtm` (2026-10-30)
Request: "can you implement all of the blockers from decisions 1-3" (decision 1: the token-memory screen had no winner, so the approved step 2 "continue cf with the winning token-memory setting" became two arms started from cf's own weights, with and without the block). Backups of the changed files: session scratchpad (`chain_ce_runs.sh.before_cont`, `diagnose_decoder.sh.before_cont`). `text_to_text.py` and `submit_stage2_variants.sh` are unchanged (the branch mechanism `T2T_STAGE2_INIT_PREFIX`, `LR`, `WARMUP`, `TM_GATE_INIT` was already there); the default runs of `chain_ce_runs.sh` (`cw cf ctm`) and the screen (`tm1 tm3`) are unchanged.
- **`RUNS="cx cxtm" ./chain_ce_runs.sh`** (login node, `DRY_RUN=1` first). `cx`: tag `wide-full`, `T2T_STAGE2_INIT_PREFIX=t2t_stage2_wide-full_cf`, the `ce` recipe (read from `chain_loss_ablation.sh` as for the other runs), 6 epochs, patience 2, the XSum window of cf, replay 0.1, RL cap 1, 1 layer, limit 8 h (cf took 5.3 h for 12 epochs, so about 2.7 h expected). `cxtm`: the same plus the gated token memory with the gate starting at 0.3, limit 10 h. Rate and warmup are `hp.learning_rate` 1e-4 and `hp.warmup_steps` 50 (`CONT_LR`, `CONT_WARMUP`, `CONT_GATE` change them; a non-number is refused): **my choice, not measured**: cf ran its cosine from the stage-0 winner's 2.54e-4 down to 0.1 x that, so a restart at 1e-4 is 0.4 x its peak and 4 x its final rate, in the range of the `p1x` extension (5e-5) and cf's own run; cf was still improving by about 0.01 per epoch at its end. One diagnosis job after both (`diagnose_ce_cont`, `ONLY="cf cx cxtm"`, `afterok` on both, kill on invalid dependency): cf is re-measured in the same job so that all three are read on the same rows. The launcher refuses everything (before the first `sbatch`) when cf's weights are missing, when a tag is finished, or while a `t2t_s2_*` job is queued, as before.
- Reading, written before the results (also in the script header): `cx` beats cf if its pure cross-entropy on the long targets falls below cf's 3.42; token memory helps if `cxtm` beats `cx` by more than the difference between the screens' seeds (~0.02) in copy-token cross-entropy with its printed gate still away from 0. If `cxtm` = `cx`, take `cx`; if neither beats cf, cf is the decoder the OCR and reasoning stages start from.
- Properties worth knowing: (1) the block is new to cf's weights, so `cxtm` is loaded through the tolerant path (missing module) and starts from a function perturbed by gate 0.3 x an untrained attention; it has to earn that back, and the branch's baseline measurement is of that perturbed start, not of cf (the diagnosis' `cf` row is the true reference). (2) The epoch windows restart at epoch 0 under the new tag, so the XSum rows of cf's first six epochs come again; every row still gets about the same number of passes overall. (3) The decoder was trained at 0.3 x the rate in cf (stage-0 winner `T2T_DECODER_LR_SCALE`); the branch inherits that through the same winner file.
- `diagnose_decoder.sh`: labels `cx` and `cxtm` (tag `wide-full`, 1 layer, token memory off / on, weights `t2t_stage2_wide-full_cx` / `_cxtm`).
- Tests: `test_chain_ce_runs.py` 22 (+9): the printed runs (init, rate, warmup, gate, group), the other runs never get an init or a rate, the overrides and typos, the environment of both jobs and the diagnosis dependency, a mixed call (`cw cx`) gets one diagnosis per group, a missing cf checkpoint / a finished tag stops everything before the first `sbatch`; `test_diagnose_decoder.py` 30, `test_stage2_variants.py` 47, `test_chain_loss_ablation.py` 15, `test_chain_full_stage2.py` 11 unchanged and passing.
- `mock_runs.py cf-continue` (new) and `mock_runs.py stage-options` (new, for `CHANGELOG_ocr_to_text.md` Round 4 / `CHANGELOG_reasoning_to_text.md` Round 5); `mock_runs.sh` documents both. `mock_runs.py` gained: `fixture_rows` for the wide sources (worked solutions with characters the layer escapes), `link_weights(marker=True)`, `make_wide_data`, a per-arm weights folder for `ocr_state_distinctness` and `forgetting_probe`, a `special` fixture flag for page questions and `MOCK_LONG_TRAJ` for the reasoning driver. Existing scenarios behave as before.
- Verification (local CPU, synthesized weights, random encoders, fixture rows): `python mock_runs.py cf-continue --synthesize`: **17 of 17 checks**; `python mock_runs.py stage-options --synthesize --fit-lr 1e-4 --fit-epochs 2 --fit-ocr-epochs 3`: **61 of 63**, the two failures being the mock's own folder name with square brackets (fixed afterwards and verified on the kept folders). Results and what they do and do not show: `RUNS_CATALOG.md` section 29. Deviations from the handed commands, in the mock only: dataset `long` / fixture rows instead of `wide-full`, a handful of epochs and rows, validation = training, a stand-in for cf, the 12 GB preflight cut to 20 MB.

## Round 39 -- license-clean replacements for sciq and xsum: `qasc`, `cnn_dailymail`, `build_wide_dataset.sh ARM=clean`, runs `cc` / `cctm` (2026-10-30, late night)
Request (after the user's own look at `compiled_wide-full.meta.json`, which listed `sciq` as "noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)" and `xsum` as "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)"): "Can you replace sciq and xsum with ones that have Commercial and Verified licenses? Everything else looks good. I'm submitting this to a popular conference so I don't want to take chances." I read "Commercial and Verified" as the build gate's decision `ok`: a card license in `LICENSES_ALLOWED`, accepted with no switch.
- **Consequence stated to the user:** `cf` and every weight file trained on a wide tag (the build logs of `wide`, `wide-dig` and `wide-full` all list the eight sources with sciq and xsum) saw both sources, so none of them can be described as trained on citable sources only; `cx` / `cxtm` continue cf and inherit that. Nothing was deleted or overwritten: the old loaders, the `wide-full` data and all weights stay as they are. Anything for the paper is trained on the new tag.
- **Audit** (live Hub API, the field `lookup_card_license` reads; also in `Logs/LICENSE_AUDIT.md`): sciq `cc-by-nc-3.0`, xsum `unknown` (confirmed). Candidates that pass and load without a script: `allenai/qasc` CC BY 4.0, `allenai/quartz` CC BY 4.0, `abisee/cnn_dailymail` Apache-2.0, `FiscalNote/billsum` CC0, `ucinlp/drop` / `rajpurkar/squad(_v2)` / `hotpotqa/hotpot_qa` CC BY-SA 4.0, `openlifescienceai/medmcqa` Apache-2.0. Fail: `knkarthick/dialogsum` CC BY-NC-SA 4.0 (my earlier note of CC BY-SA was wrong), `allenai/scitldr` unknown, `Yale-LILY/aeslc` unknown, `ccdv/*-summarization` and `allenai/scitail` no tag, `allenai/openbookqa` unknown. `GEM/xsum` is tagged CC BY-SA 4.0 but is the same BBC text behind a loading script, so it was not used as a way around xsum.
- **Choice.** `qasc` for sciq (science questions answered from supporting facts; 8,134 train rows, about sciq's 11,679; targets of median 2 tokens, cap 32; input `question Context: fact1. Fact2. Options: A) ...`, options kept so that the answer is determined, as in arc) and `cnn_dailymail` (3.0.0) for xsum (article to bullet highlights as one summary; 287,113 train rows). Measured on 600 real CNN/DM and 400 real QASC rows (Hub datasets server, the project tokenizer and escape layer): highlights median 59 tokens, p95 111, 98.3% fit a cap of 128 (XSum's 64 would keep 57.7%); 4% of the articles have 220 words or fewer, so the input is the first 220 words as for xsum; the real pipeline kept 563 of 600 CNN/DM rows (10 targets too long, 27 unknown token: all 27 are the one character `»`, web furniture, left as it is because the escape layer's character space is recorded in existing weights) and 400 of 400 QASC rows.
- **`text_to_text.py`** (additive; defaults unchanged): `QASC_HF`, `CNN_DAILYMAIL_HF`; `build_qasc_row`, `clean_cnn_article` (removes exactly the leading Daily Mail byline and PUBLISHED / UPDATED stamp: all 196 `By . ` openings of the sample match, none keeps a stamp), `clean_cnn_highlights` (bullets joined; the space before each sentence-final stop removed, 595 of 600 highlights had it, article bodies do not), `build_cnn_dailymail_row`; loaders `load_qasc`, `load_cnn_dailymail` (seed salts 20, 21); `WIDE_LOADERS`, `WIDE_TARGET_CAPS` and `FULL_TARGET_CAPS` (qasc 32, cnn_dailymail 128), `WIDE_INPUT_LENS` (140, 220), `data.qasc_cap` (None) and `data.cnn_dailymail_cap` (10,000; None with `T2T_WIDE_FULL=1`). The default source list of a build (`T2T_WIDE_SOURCES` unset) is every registered loader, now eleven, which the two builds so far never used (they named their sources). `sciq`, `xsum`, `esnli_expl` are still registered and still gated.
- **`build_wide_dataset.sh ARM=clean`**: tag `wide-clean`, escape layer on, `T2T_WIDE_FULL=1`, default sources `gsm8k,orca_math,math_l1_3,dolly_ctx,qasc,arc,ecqa,cnn_dailymail`, and `T2T_ALLOW_NONCOMMERCIAL` / `T2T_ALLOW_UNVERIFIED_LICENSE` are unset inside the script even if the caller set them, so a source that needs a switch stops the build. After the build, `check_wide_licenses.py` (new module, `CHANGELOG_check_wide_licenses.md`) prints each source's card license and decision into the slurm log and the job exits 3 unless every decision is `ok`.
- **`chain_ce_runs.sh`**: `cc` (tag `wide-clean`, 12 epochs, patience 2, window `{"cnn_dailymail": 60000}` as xsum's was, 24 h limit, the same `ce` recipe read from `chain_loss_ablation.sh`, from the stage-1 weights like cf) and `cctm` (the same plus the token memory, gate `CONT_GATE`, default 0.3). They are an equal-budget A/B started from the same weights, which replaces the cx / cxtm continuation for the paper (those continue cf). Diagnosis group `clean`: `diagnose_ce_clean`, `ONLY="cc cctm cfc"`. Reading, written before the results (also in the script header): `cc` is worth keeping if its long-target cross-entropy on the shared sources is within about 0.05 of `cfc`'s (cf's weights on the same rows), and the token memory helps if `cctm` beats `cc` by more than ~0.02 in copy-token cross-entropy with its gate away from 0; both thresholds are mine.
- **Diagnosis** (`CHANGELOG_diagnose_decoder.md` Round 5): labels `cc`, `cctm`, `cfc`; the default sources follow the dataset.
- **Tests:** `test_t2t_wide.py` 56 (+10: both loaders pass the gate with no switch, rows, the 220-word cut, the byline and highlight cleaners on real fragments, the cap tables, a full build takes every row, sciq / xsum still refused, an extension build records only `ok` decisions); `test_build_wide_dataset.py` 22 (+9: the clean arm, switches cleared, a named source list kept, a failed check fails the job, a failed build skips the check, other arms never run it, dry run, existing tag left alone, a stray `CLEAN` variable); `test_check_wide_licenses.py` 7 (new); `test_chain_ce_runs.py` 29 (+7); `test_diagnose_decoder.py` 31 (+1); `test_mock_fit_helpers.py` 16 (+2: the generated fixture code compiles and holds every registered wide repo, the mock's clean source list equals `ARM=clean`'s default and holds no flagged source). All 41 test files of the project pass.
- **`mock_runs.py`**: the `wide_fake_datasets_code` fixtures gained the two repos (the unchanged `stage2-wide` build would otherwise have failed, its default being all eleven sources) and `stage2-wide` is now parametrised: `stage2-clean` builds as `ARM=clean` does (no switch), runs `check_wide_licenses.py`, then the same tiny stage 2 with the `cnn_dailymail` window. `mock_runs.sh` documents it.
- **Real-network check** (local, `datasets` 2.19.2 = the cluster's version, real license lookup, real download, no switch set): `load_qasc` 8,134 rows, `load_cnn_dailymail` a 400-row sample, both `ok`.
- **Not decided / not done:** whether `cnn_dailymail` is acceptable beyond its card tag (its articles are news-publisher text; the alternative is to build without it, `dolly_ctx` has summarization rows under CC BY-SA 3.0); the base sources `logi_glue` and `minerva_math` have no usable license and the later stages' sources include ChartQA (GPL-3.0), ai2d (no tag) and encoder-pretraining sets tagged "other" (`Logs/LICENSE_AUDIT.md`): untouched, the user's decision. OCR and reasoning stages need only a different tag and init prefix (`OCR2T_REPLAY_TAG` / `R2T_TEXT_REPLAY_TAG=wide-clean`, `OCR2T_INIT_PREFIX=t2t_stage2_wide-clean_cc`); `mock_runs.py stage-options` still hard-codes `wide-full` (it only tests wiring and keeps nothing).
- **Verification** (local CPU, synthesized stage-1-shaped weights, fixture rows; nothing was run on the cluster): `python mock_runs.py stage2-clean --synthesize`: **24 of 24 checks** (the build as `ARM=clean` runs it with no license switch gives the eight clean sources, every decision `ok`, `check_wide_licenses.py` exits 0, no flagged source in the training file; stage 2 on `wide-clean` completes with the `cnn_dailymail` window, the marker, the adopted caps; the project's weights and progress files unchanged); `python mock_runs.py stage2-wide --synthesize` (the original scenario, now building all eleven sources): **22 of 22**. All 41 test files of the project pass. The mocks use random weights and a handful of fixture rows, so they show the wiring works, not that `cc` trains as well as cf.

## Round 40 -- `chain_ce_runs.sh` can run `cc` / `cctm` before the clean dataset exists (2026-10-30, late night)
Request: the user's dry run of `RUNS="cc cctm" ./chain_ce_runs.sh` was refused with "MISSING: .../compiled_wide-clean.meta.json ... Preflight failed" (correct: the build had not run) and asked to "modify it accordingly"; they then gave the job id of the dataset build they had already submitted, 4893363.
- **Three cases for the runs on `wide-clean`** (documented in the script header): the dataset exists (`compiled_wide-clean.csv`) -> the runs start at once, as before; `AFTER=<job id>[:<job id>]` -> the runs wait for that build (`--dependency=afterok:... --kill-on-invalid-dep=yes` through the variants launcher's existing `AFTER`, which tolerates a missing record), so a failed build cancels them and their diagnosis; neither -> the chain submits `ARM=clean sbatch --job-name=build_wide_clean --time=$BUILD_TIME` (default 08:00:00) first and the runs wait for it, as `chain_full_stage2.sh` does for `wide-full`. The build's id goes into the `.jobs` file, so the scancel line covers it. The user's command for the build they already submitted: `AFTER=4893363 RUNS="cc cctm" ./chain_ce_runs.sh`.
- **Guard:** if the chain would submit a build and a `build_wide*` job is already queued, it refuses, prints the job and names `AFTER=<its job id>`; `FORCE=1` builds twice. Unlike the `t2t_s2_*` check, this one also runs in a dry run, because it decides which command works (a dry run that passes where the real run refuses would mislead).
- `AFTER` reaches the runs on `wide-clean` only; every other run gets `AFTER` set to empty explicitly (before, an `AFTER` in the caller's environment would have leaked into all of them through the launcher). The variables of a dataset build (`T2T_WIDE_SOURCES`, `T2T_ALLOW_*`, `T2T_WIDE_FULL`, `T2T_MATH_LEVELS`, `T2T_TEXT_ESCAPE*`, `T2T_EXTEND_FROM`) are now unset for the training jobs; a `T2T_WIDE_SOURCES` typed in the shell still reaches the build (to leave a source out). `AFTER` is validated (ids separated by colons, exit 2 otherwise).
- Not changed: the runs `cw cf ctm tm1 tm3 cx cxtm`, their environments, the `.jobs` format, the diagnosis groups. `AFTER` trusts that the id is the `ARM=clean` build: with another job's id the runs start after it and fail at once for want of the dataset (the first line of the build's log reads `Arm clean -> tag wide-clean`).
- Tests: `test_chain_ce_runs.py` 43 (+14; the old "refused until built" test became "a dataset whose record is missing is refused" and the sandbox now holds `build_wide_dataset.sh`, `check_wide_licenses.py` and the datasets' csv files): the build submitted first and the runs and the diagnosis ordered behind it, the dry run (placeholder id, nothing submitted), an existing dataset needs no build, `AFTER` waits for the user's build and only for the clean runs, `AFTER` validated and never reaching other runs, a queued build stops the chain (also in a dry run) and `AFTER` is the way out, a queued build is irrelevant when the dataset exists, the caller's source list reaches the build and never a training job, `BUILD_TIME`, a failed build submission stops before any run, a failed run submission cancels the build too, a missing build script is reported first, other runs never trigger a build. `test_chain_full_stage2.py`, `test_chain_loss_ablation.py`, `test_stage2_variants.py`, `test_mock_fit_helpers.py` unchanged and passing.

## Round 41 -- `mock_runs.py stage-options --replay-tag`, so the OCR / reasoning mock can start from `cc` (2026-10-31)
Context: the user submitted the clean cross-tag evaluation (cc against cf) and decided not to rerun stage 1 for `logi_glue` / `minerva_math` ("let's move on and make sure that future datasets have citeable licenses"; recorded in `Logs/LICENSE_AUDIT.md`, Decisions, and in memory). The next stage runs from `cc` or `cf` depending on that evaluation, and the `stage-options` mock hard-coded cf's dataset `wide-full`; this makes the tag a parameter. No stage code and no default changed.
- **`mock_runs.py`:** new option `--replay-tag` (default `wide-full`, so the handed cf command and its mock are unchanged). In `scenario_options` it sets `OCR2T_REPLAY_TAG`, `R2T_TEXT_REPLAY_TAG`, the tag the fixture / real rows are read under (`make_wide_data(..., tag=tag)`), `T2T_RUN_TAG` and the tag of the forgetting probe's validation rows; the check texts name the tag. A note is printed when the start prefix `t2t_stage2_<tag>_<run>` was trained on a different dataset than the one replayed (printed, not a failure: replaying another dataset can be intended).
- **`mock_runs.sh`:** the handed command for cc, `sbatch --time=04:00:00 mock_runs.sh stage-options --from-csv <data dir> --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --device auto --fit-lr 1e-4 --fit-epochs 6 --fit-ocr-epochs 12`.
- **Tests:** `test_mock_fit_helpers.py` 18 (+2: the option and its default, no tag typed inside the scenario any more, the shell and the docstring carry the cc command; the fixture can be written under another tag); the existing options test now expects `tag` where it expected the literal `wide-full`.
- Not done: the options arm still replays whichever sources the dataset's meta calls clean (for `wide-clean` all eight); the real cluster run of this mock has not been done. Backups `*.before_r41` in the session scratchpad.
- Verification (local CPU, synthesized weights, random encoders, fixture rows, optuna from the scratchpad overlay; nothing was run on the cluster): `python mock_runs.py stage-options --synthesize --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --fit-lr 1e-4 --fit-epochs 2 --fit-ocr-epochs 3`: **65 of 65 checks** (both arms, the replay logged under tag `wide-clean`, the marker adopted, the forgetting probe ran; the real-text cross-entropy comparison is informational with random weights). Without `--from-csv` the fixture still lists one flagged source (`xsum`); the cluster command reads the real `wide-clean` meta, which has none.

## Round 42 -- `co`: the stage-2 run without `cnn_dailymail` and with `logi_glue` replayed; `ARM=core`; a resumable `stage-options` mock (2026-11-01)
Request: "Can you remove the weaker cnn_dailymail dataset if it isn't significant or helpful? Then I want you to fix the data mix to correct the issue you pointed out and then set up the process to start again. However, I don't want you to remove the current cc weights since they can still be used by the future mock runs. Can you then modify the stage options script to look for the endpoints [checkpoints] in scratch so that it can continue?"
- **cnn_dailymail is dropped from the next run** (nothing is deleted: the loader, the `wide-clean` files and the `cc` / `cctm` weights stay). Evidence, from `RUNS_CATALOG.md` 30a and 30b: on rows neither tag trained on it adds no measurable gain on the shared sources (mean accuracy difference cc against cf +0.002), its own teacher-forced cross-entropy falls (6.06 against 7.34) but its free-run reward is 0.096 against 0.086 for `cf`, which never saw it, retrieval is 0.33 for `cc` and for `cfc` alike, and 55% of its free-run outputs loop. It took 22% of every `cc` epoch (60,000 of 270,569 rows). For a decoder meant to write the reasoning module's train of thought, news summaries are not the target. The user had also asked to review it; this removes the open question for the next run only.
- **Correction of my own earlier statement.** I said `cnn_dailymail` was "a third of cc's training rows" (reply of 2026-11-01 and `RUNS_CATALOG.md` 30b). That is its share of the DATASET (260,664 of 776,485 train rows); with the 60,000-row window it was 22% of each epoch, and `cf`'s `xsum` window was the same size. So dilution by `cnn_dailymail` does not explain the `logi_glue` gap. Corrected in 30b.
- **The issue in the mix, found in the code and the log.** `STAGE2_SOURCES = {asqa, deepmind_math, minerva_math}` plus the wide sources, and the stage-1 replay defaults to `trivia_qa,nq_open` (`parse_stage2_replay`): `logi_glue`, a stage-1 source, is in NEITHER, so stage 2 only lets it be forgotten (the `cc` log: 446,636 stage rows, replay `{'trivia_qa': 12299, 'nq_open': 12298}`). That fits the one clear gap of the clean evaluation (`logi_glue` cross-entropy 2.41 for `cc` against 1.97 for `cf`, accuracy within 0.015). It is a hypothesis until `co` is measured.
- **`co`** (`chain_ce_runs.sh`): `cc`'s recipe on tag `wide-core`, 12 epochs, patience 2, from the stage-1 weights, no window, 24 h limit, token memory off, and `T2T_STAGE2_REPLAY=0.2` over `T2T_STAGE2_REPLAY_SOURCES=trivia_qa,nq_open,logi_glue`. 0.2 of the 185,972 stage rows is 12.4k rows per replayed source per epoch, what `cc` gave `trivia_qa` and `nq_open` (12.3k each), so their retention is not diluted and `logi_glue` gets the same. Per epoch: 223,166 rows against `cc`'s 270,569 (about 22% fewer steps, so about 4 h at `cc`'s pace; the estimate is mine). Weights prefix `t2t_stage2_wide-core_co`; `cc`'s weights are not touched. Replay settings are now per run (`R_REPLAY`, `R_REPLAY_SOURCES`; every other run gets `REPLAY_SOURCES` set explicitly to empty, so a value in the caller's environment cannot leak into them); `PRINT_RUNS` lists `replay_sources`.
- **Confound to remember.** `orca_math` keeps its own rows per epoch (about 136k; 143,035 x 0.95, the exact count was not read) but is about 61% of `co`'s epoch against about 50% of `cc`'s (73% of the stage rows without replay). I did not window it: that would change `orca_math`'s exposure as well and make `co` a different experiment from "cc without cnn_dailymail". If `co` shows `orca_math` drifting, a window is the next step.
- **`ARM=core`** (`build_wide_dataset.sh`) and **`derive_wide_dataset.py`**: `wide-core` is `wide-clean` filtered, not rebuilt (`CHANGELOG_derive_wide_dataset.md` Round 1 gives the reason: the splitter's single random generator would re-split six sources). The chain submits it itself when `compiled_wide-core.csv` is missing (`CORE_BUILD_TIME`, default 01:00:00; it needs `compiled_wide-clean.csv` and refuses otherwise; `AFTER=<job>` makes `co` wait for a filter you submitted; a queued `build_wide*` job stops the chain and names `AFTER`).
- **Diagnosis:** `diagnose_decoder.sh` labels `co` (its weights, tag `wide-core`) and `cco` (`cc`'s weights on `wide-core`'s validation rows: the same rows, unlike `cfc`); the chain's group `core` submits `diagnose_ce_core` with `ONLY="co cco"`. Reading of `co`, thresholds mine and written before the results (also in the chain header and `RUNS_CATALOG.md` 31): dropping `cnn_dailymail` costs nothing if, on the same validation rows, the mean accuracy over the other shared sources is within 0.01 of `cc`'s and the mean cross-entropy (`logi_glue` excluded) within 0.05; the replay fixed the forgetting if `co`'s `logi_glue` cross-entropy is at most 2.2 with accuracy not below `cc`'s 0.465; if the first holds and the second does not, the cause was not the mix.
- **`mock_runs.py`:**
  - `stage2-core` (new): the clean build, then `derive_wide_dataset.py` exactly as `ARM=core` runs it, then a tiny stage 2 under `co`'s environment (no window, replay 0.2 over `trivia_qa,nq_open,logi_glue`; the base fixture gains `logi_glue` rows). Local result: 30 of 31 checks on the first run; the one failure was my check (the `[stage2] sources:` line prints the code's whole registry of wide names, `cc` would show the same, so it cannot show a source absent); replaced by a check of the adopted dataset record and the evaluated rows. The real code path was confirmed: the replay line shows `logi_glue` in the train windows (4 of 12 rows) and in the replay validation rows, and the adopted input caps no longer list `cnn_dailymail`.
  - `--workdir DIR` (new, opt-in): keeps the work folder (default: a temporary one, deleted as before) so that a mock killed by its time limit, resubmitted with the same command, continues; the stages resume from the progress files and checkpoints kept in it, logs are numbered and never overwritten, and the checks read the logs of every invocation. Refuses a folder that is not new, empty or made by this option (a marker file), and the project folder or its parents, so it cannot be pointed at `weights/`. Synthesized start weights are reused, not regenerated.
  - The start weights are also looked up in `<scratch>/weights` (`T2T_SCRATCH_DIR`) when the project's `weights/` lacks them (the request's "look for the checkpoints in scratch"; my reading of "endpoints"). `prepare_weights` now counts the files present, not only the ones it linked, so a resumed folder passes.
  - My reading of the request is the two items above; if "continue" meant something else (for example continuing the OCR stage from another stage's checkpoint), say so.
- **Tests:** `test_derive_wide_dataset.py` 19 (new); `test_build_wide_dataset.py` 30 (+8: `TestCoreArm`; the sandbox became a base class); `test_chain_ce_runs.py` 56 (+13: `TestCoreRun`; the stub logs `RS=`; the sandbox holds the new files); `test_diagnose_decoder.py` 32 (+1); `test_mock_fit_helpers.py` 27 (+9). Verification of the mock and the resume: see the last lines of this entry.
- **Verification (local CPU, synthesized weights, random encoders, fixture rows; nothing was run on the cluster):**
  - `python mock_runs.py stage2-core --synthesize`: **31 of 31 checks** (the clean build with no license switch; `derive_wide_dataset.py` makes `wide-core`; its validation rows are `wide-clean`'s without `cnn_dailymail`, same rows and order; the license check exits 0; stage 2 under `co`'s environment completes, the replay line shows `logi_glue` in the train windows and in the validation rows, and the dataset record stage 2 adopted lists no `cnn_dailymail`).
  - Resume, `python mock_runs.py stage-options --synthesize --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --fit-lr 1e-4 --fit-epochs 2 --fit-ocr-epochs 3 --workdir <folder>` run three times on the same folder: invocation 1 with `--timeout 1` (a minute per command), which killed the OCR stage mid-run as a time limit would (5 of 6 checks, the failure being that kill); invocation 2 with the same command and the default timeout reused the same synthesized weights, resumed the OCR stage from its checkpoint and finished both arms: **60 of 60**; invocation 3, everything already complete: **51 of 51**, every stage recognised as finished in 0.0 minutes, and the checks that read lines printed only by an earlier invocation (the text layer adopted from the marker) still passed because the logs of all invocations are read. (The session ended during the first attempt of invocation 2; it was rerun from the intact folder.)
  - `derive_wide_dataset.py` on a synthetic 100,000-row file set of 176 MB: 2.8 s (about 60 MB/s), so the real files (about 1.5 GB) should take a minute or two of CPU plus the file system's time; the `ARM=core` time limit of 1 h is generous.
  - Not verified: the real `wide-clean` files on the cluster; the `stage-options` mock from `cc`'s real weights with `--workdir` on the cluster; a real run of `co`.

## Round 43 -- the OCR and reasoning mocks start from `cc`; the stage-2 mix reviewed (2026-11-02)
Requests: (1) "I meant mock runs for the reasoning and OCR to text segments. Can you make this work?" (starting from `cc`); (2) before submitting `co`: "I want the split to be even and make math the minority ... explore other datasets to be added on top to fix this issue."
- **The dedicated mocks work from `cc` now.** `ocr`, `ocr-reasoning`, `reasoning`, `reasoning-2rank`, `reasoning-chain`, `fit`, `fit-ocr` and `fit-reasoning` used `prepare_weights` without the escape marker, so from `cc` they would have run with the text layer off (and `fit`'s forgetting probe would have fed raw text to a decoder trained on escaped text). Changes in `mock_runs.py`:
  - `start_weights` (new): links `<prefix>_text_escape.json` beside the start weights, writes a marker for a synthesized wide-style prefix, fails the check when a `wide-clean` / `wide-core` / `wide-full` stage-2 prefix has no marker, and returns the layer; the three scenarios check that the stage adopts it with no variable typed (OCR stage, every reasoning phase; the `rl` phase writes its marker without a log line, so it is checked by the marker's content).
  - `--replay-tag` is now `None` by default: `stage-options` falls back to `wide-full` as before; `ocr` / `ocr-reasoning` set `OCR2T_REPLAY_TAG`, `OCR2T_REPLAY_SOURCES=old,wide`, `OCR2T_REPLAY_POOL=20000` when it is given, and the reasoning scenarios set `R2T_TEXT_REPLAY=0.25` and `R2T_TEXT_REPLAY_TAG` (the other Round 4 / 5 options stay in `stage-options`); `fit` ignores it.
  - The forgetting probe of `fit` writes its raw `long` rows in the weights' layer (`MOCK_TEXT_LAYER`) instead of feeding them unescaped.
  - Logs are numbered and read back whole in `ocr`, `ocr-reasoning`, `reasoning*` and `fit*` too, so `--workdir` resumes in them as in `stage-options`; the OCR scenario's logs are now `<scenario>_ocr_<n>.log` (they could collide with the reasoning logs of `ocr-reasoning`).
  - Commands for `cc` are in `mock_runs.sh` (ocr, ocr-reasoning, reasoning-chain, fit; each with its own `--workdir`).
  - Tests: `test_mock_fit_helpers.py` 30 (+3 over Round 42's 27: the scenarios use `start_weights`, numbered logs and the layer checks; log stems cannot collide; a valid marker is returned and checked, stage-1 weights have none).
- **The mix review** (`Logs/STAGE2_MIX_PROPOSAL.md`, removed on 2026-11-02 once the mix was chosen: its content is in the last addendum of `Logs/STAGE2_WIDE_DATASETS.md`; a proposal then, no code changed, nothing built): `cc`'s epoch was 59.1% math by rows (66% of the long-form rows, 88% of the target tokens); `co` as set up in Round 42 is 71.7% (91%, 97%): dropping `cnn_dailymail` removed 60,000 of the 75,000 non-math long-form rows per epoch, a consequence I did not weigh in Round 42. Loss weight is per row (`compute_task_loss` takes the token-mean of each row), so rows are the right measure of weight and long-form rows/tokens the right measure of what the decoder sees of writing. Three mixes with exact counts (A existing data only: math 28.6%; B balanced from human-written and already-accepted sources: 18.1%; C = B plus `ultrachat_200k`: 16.5%), ten candidates with licenses read live on 2026-11-02 and fit measured on 300 to 400 rows each (tokenizer, escape layer, caps), rejections with reasons, and the decisions needed. **`co` as set up should not be submitted.**
- The measurement of `squad_v2` failed (a feature-type error in my probe); it is marked not measured.
- **Verification of the OCR / reasoning mocks from a `cc`-like start** (local CPU, synthesized weights with a marker, fixture rows, `--prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean`; nothing was run on the cluster):
  - `ocr-reasoning`: **35 of 35** (the stage adopts the marker, the `wide-clean` text rows are mixed in from old and wide sources, `trm_text` replays them under `R2T_TEXT_REPLAY_TAG`, warm start from `ocr2t_*`). The first run had 34 of 35: my replay check looked for the word "wide" in a line that lists sources; replaced by a check of the sources.
  - `reasoning-chain --selector fixed` (all five phases): **49 of 49**. The first run had 48 of 49: the `rl` phase writes its marker without printing a layer line; the check now reads the marker's content for that phase.
  - `fit` at the default 10 reasoning / 20 OCR epochs: **43 of 46**. All layer checks pass (the OCR stage and every reasoning phase adopt the marker) and the layer-aware forgetting probe ran for 5 of 5 stages. The three failures are the fit-speed thresholds of `trm_ocr` (loss 1.339 to 0.948, ratio 0.71; reward flat 0.167) and `vae_text` (ratio 0.70), the same kind as Round 35's cluster run (ratios 0.63 and 0.62 for those two phases, "fit more slowly than the mock's 60% threshold"); with a random frozen OCR encoder locally the page rows cannot be told apart. I did not run a control with the pre-change code, so "not caused by the layer" rests on that earlier record, not on a measurement; the cluster run will show it. At 3 and 6 epochs, as I first ran it, five fit checks fail for lack of epochs.

## Round 44 -- the balanced mix: eight new sources, `ARM=bal`, the run `cb` (2026-11-02)
Request (after the mix review of Round 43): "Let's go with option C. The dataset being large enough is a bigger concern compared to a small amount of generated text in my eyes. Put it into action and then give me the commands for stage 2 running. Also, update the Wide Datasets .md file for stage 2 in order to reflect this and remove the proposal file since it's served its purpose. Also make sure it notes the iterations the dataset mix took."
- **`text_to_text.py`** (additive; no default changed): eight loaders and row builders, registered in `WIDE_LOADERS`, with caps in `WIDE_TARGET_CAPS`, `FULL_TARGET_CAPS`, `WIDE_INPUT_LENS` and `HYPERPARAMS["data"]`: `dolly_open` (dolly rows WITHOUT a context; the complement of `dolly_ctx`), `oasst1` (English, rank 0, first exchange, not deleted), `quartz`, `squad_v2`, `hotpot_qa` (distractor config, the gold sentences as the context), `ruletaker`, `strategyqa` (yes / no), `ultrachat` (first exchange of `train_sft`). Every builder drops a row whose input is over the word cap instead of cutting it. The four big pools keep an explicit row cap even in a `T2T_WIDE_FULL` build (`squad_v2` 40,000, `hotpot_qa` 40,000, `ruletaker` 40,000, `ultrachat` 100,000). **`DEFAULT_WIDE_SOURCES`** (new) is the eleven sources of Rounds 28 to 39: `selected_wide_sources()` no longer means "every registered loader" when `T2T_WIDE_SOURCES` is unset, so the older arms build what they built before and the new sources are opt-in (a dataset that has them is trained on them: they are in the registry).
- **Found by running the real loaders** (`datasets` 2.19.2, the cluster's version, no license switch, 300 rows each): all eight pass the gate (`ok`); **`squad_v2` cannot be loaded with `load_dataset`** (a `TypeError` on its feature metadata, streaming or not), so `load_squad_v2` reads its parquet file with `hf_hub_download` and `pyarrow`; `strategyqa`'s `facts` is a string, not a list (both handled); `dolly`'s fixture of the test suite had to be extended rather than duplicated (my first fixture entry silently replaced the original one).
- **`derive_wide_dataset.py --add-from <tag>`** (`CHANGELOG_derive_wide_dataset.md` Round 2): appends the wide sources of another finished tag, keeping every kept row, its split and its order.
- **`build_wide_dataset.sh ARM=bal`** (tag `wide-bal`): one job, three steps: the new sources built alone as `wide-newsrc` (skipped if it exists and is complete), `derive_wide_dataset.py wide-clean wide-bal --drop cnn_dailymail --add-from wide-newsrc`, `check_wide_licenses.py`. `NEW_SOURCES`, `NEWSRC_TAG`, `SOURCE_TAG`, `DROP_SOURCES` can be set. The license switches are cleared.
- **`chain_ce_runs.sh` run `cb`:** tag `wide-bal`, 24 epochs, patience 2, the `ce` recipe from the stage-1 weights, windows `{"orca_math": 8000, "gsm8k": 4000, "math_l1_3": 3000, "deepmind_math": 3000, "ultrachat": 12000, "squad_v2": 8000, "hotpot_qa": 8000, "ruletaker": 8000}`, `REPLAY=0.31` over `trivia_qa,nq_open,logi_glue`, group `bal` (diagnosis `diagnose_ce_bal`, `ONLY="cb ccb"`). The same three cases for its dataset as `cc` / `co` (exists; `AFTER=<job>`; the chain submits the build, `BAL_BUILD_TIME` default 08:00:00, and refuses without `wide-clean`). **`co` is on hold and superseded by `cb`** (nothing was removed).
- **Diagnosis:** labels `cb` and `ccb` (cc's weights on `wide-bal`'s validation rows: the old sources' rows are the same rows); `DEFAULT_SOURCES` and `LONG_SOURCES` of `diagnose_decoder.py` list the new sources.
- **A correction to my own proposal.** It said option C makes math the smallest group. With `orca_math` at 11,000 rows per epoch math was 16.4%, fifth of six groups. The window is 8,000 (math 14.4%, the smallest) and the replay 0.31 instead of 0.30 (10,009 rows per replayed source). Per epoch: 126,888 rows, math 14.4%, logic 15.4%, factual 15.8%, reading 15.9%, science 16.6%, instruction 22.0%. A test (`TestBalancedRun`) keeps the windows, the replay and these shares consistent.
- **`mock_runs.py stage2-bal`** (new): the clean build, `wide-newsrc` from the fixtures (fixtures for the eight repos, a stand-in for the `squad_v2` parquet download), `derive --add-from`, the license check, and a tiny stage 2 under `cb`'s environment taken from `chain_ce_runs.sh` (`chain_run_spec`: windows scaled to 3 rows, its replay).
- **Documents:** `Logs/STAGE2_WIDE_DATASETS.md` (a "where this stands" block at the top; the last addendum: the mix, the eight sources with their measured fit, the build, the commands, the reading of `cb`, **the iterations the dataset mix took** (seven rows, from `long` to `wide-bal`), how option C was chosen and the correction above, the candidates not used); `Logs/STAGE2_MIX_PROPOSAL.md` removed (the user asked; `CLEANUP_LOG.md` twenty-fourth pass).
- **Tests:** `test_t2t_wide.py` 64 (+8: registry and caps, the default unchanged, explicit caps of the big pools, every builder on constructed rows, the strict input cap, every loader against recorded rows with no license switch); `test_derive_wide_dataset.py` 34 (+15); `test_build_wide_dataset.py` 40 (+10); `test_chain_ce_runs.py` 67 (+11); `test_diagnose_decoder.py` 34 (+2); `test_mock_fit_helpers.py` 32 (+2).
- **Verification (local CPU, synthesized stage-1 weights, recorded fixtures for the eight repos; nothing was run on the cluster):** `python mock_runs.py stage2-bal --synthesize`: **35 of 35 checks**: the clean build with no license switch; `wide-newsrc` built from the fixtures (exactly the eight sources, every decision `ok`); `derive_wide_dataset.py --add-from` makes `wide-bal`; `check_wide_licenses.py` exits 0 and lists fifteen sources, none of them `cnn_dailymail`; the validation rows of the old sources are `wide-clean`'s, the same rows in the same order, followed by the new sources' own; the old training rows are a subset of `wide-clean`'s (nothing re-split); the stage 2 under `cb`'s windows and replay (read from `chain_ce_runs.sh`) completes, adopts a dataset record with the new sources' input caps and without `cnn_dailymail`, announces the windows, replays `logi_glue` in the training windows and in the validation rows, and its evaluation reports `ultrachat`, `oasst1`, `squad_v2`, `hotpot_qa` and `ruletaker`.
- **Real loaders** (not fixtures): each of the eight run against the live datasets with `datasets` 2.19.2, 300 rows, the escape layer and full-mode caps on (figures in `STAGE2_WIDE_DATASETS.md`). Not verified: the `ARM=bal` job on the cluster (the proxy, the download sizes, the time: `ultrachat` was 137 s for 300 rows including its first download), `derive --add-from` on the real files, and a real `cb` run.
- **Regression (the older arms are unchanged):** after the changes to `DEFAULT_WIDE_SOURCES`, the shared fixtures and the harness, `mock_runs.py stage2-wide` is still **22 of 22**, `stage2-clean` **24 of 24** and `stage2-core` **31 of 31**; all 42 test files pass (`test_derive_wide_dataset.py` is new).
- (2026-11-03) `mock_runs.py`: `LAYER_TAGS` gains `wide-bal`, so a mock started from `t2t_stage2_wide-bal_cb_*` fails its check if the escape marker is missing beside the weights (the `cb` log shows it was written: `t2t_stage2_wide-bal_cb_text_escape.json`).

## Round 45 -- `text_to_text.py` and `text_to_text.sh` move into `training_scripts/`; `cb` is the decoder for the later stages (2026-11-03)
Request: "can you actually shift text to text py and sh to the training scripts folder and then we can move on?", together with "I want to use the newer cb implementation ... let's treat it like a ground truth for future stages" and "Let's just make sure everything is correct before we move on." The text_to_text sequence (stage 0, 1, 2) was due on 2026-11-03 and is finished.
- **The move.** `text_to_text.py` and `text_to_text.sh` are now `training_scripts/text_to_text.py` and `training_scripts/text_to_text.sh` (the root copies are gone; the pre-move files are kept in the session scratchpad). No behaviour changed.
  - `text_to_text.py`: `SCRIPT_DIR` is its own folder, `PROJECT_DIR` is the parent (the project root), `MODELS_DIR = PROJECT_DIR/models`; `WEIGHTS_DIR`, `STATE_DIR`, `STAGE0_WINNER_PATH` and every progress/data path still hang off `PROJECT_DIR`, so weights, markers and `text_to_text_progress*.json` stay where they were. The root is put on `sys.path` so the root modules (`dist_utils`, `text_escape`, `t2t_replay`, ...) are still found. Importing it gives `PROJECT_DIR == the project root` and `WEIGHTS_DIR == <root>/weights`.
  - `text_to_text.sh`: `PYTHON_SCRIPT_NAME="training_scripts/text_to_text.py"`. It still `cd`s to its absolute `PROJECT_DIR`, so `sbatch training_scripts/text_to_text.sh` from the project root writes its `text_to_text_slurm-*` logs to the root as before (the `#SBATCH --output` is relative to the submit directory).
- **References updated (`text_to_text.(sh|py)` -> `training_scripts/text_to_text.\1`):** `build_wide_dataset.sh`, `chain_ce_runs.sh`, `chain_full_stage2.sh`, `chain_loss_ablation.sh`, `enc_pre.sh`, `eval_clean_val.sh`, `image_to_text.sh`, `mock_runs.sh`, `ocr_to_text.sh`, `reasoning_to_text.sh`, `submit_stage2_variants.sh` (preflight lists, `sbatch` lines, the `T2T_STAGE2_TAG` grep, `--prepare_data_only`). Importers: `diagnose_decoder.py` and `eval_clean_val.py` put `training_scripts/` on `sys.path`; `mock_runs.py` has `TRAINING_SCRIPTS`, copies the script into its sandbox with its folder, calls the launcher with the new path at every site and puts `training_scripts` on the generated `sys.path` lists. Tests (14 files plus `test_decoder_variants.py`) use the new path.
- **Found while checking:** `test_decoder_variants.py` ran `import text_to_text` in a subprocess with only the root on its path (the full suite caught it; fixed). `training_scripts/test_datasets.py` / `.sh` had been moved earlier with their paths not updated (fixed, `CHANGELOG_test_datasets.md` Round 1). `dim_tune` and the `screen_stage0` tools have the same stale paths and were left alone (finished stage 0).
- **`cb` is the decoder for the later stages** (`t2t_stage2_wide-bal_cb`, best epoch 16, validation 3.7737): `OCR2T_INIT_PREFIX=t2t_stage2_wide-bal_cb`, `OCR2T_REPLAY_TAG=wide-bal`, `R2T_TEXT_REPLAY_TAG=wide-bal`. `RUNS_CATALOG.md` 32b and `STAGE2_WIDE_DATASETS.md` record the decision.
- **Verification (local; nothing was submitted):** the full suite, 42 test files and 977 tests: all pass except one error in `test_decoder_variants.py` (the subprocess path above), which passes after the fix (67 of 67); `python mock_runs.py stage2-bal --synthesize` with the moved script: **35 of 35 checks**, run through the moved `training_scripts/text_to_text.py` (the same figure as before the move, Round 44); the 15 test files that touch logs, `.jobs`, result JSONs or the moved script were rerun after the root cleanup and pass (537 tests). Not verified: a cluster submission of the moved launcher (the user's).

## Round 46 -- the `cb` cluster mocks for the OCR and reasoning stages; header lines of `mock_runs.sh` (2026-11-05)
Request: "The mock runs completed with the following job numbers. Can you go through them before we start the OCR to text sequence?" (4900578 `ocr`, 4900579 `ocr-reasoning`, 4900580 `reasoning-chain`, all from `t2t_stage2_wide-bal_cb`, `--replay-tag wide-bal`).
- **Results:** `ocr` 22 of 22, `ocr-reasoning` 35 of 35, `reasoning-chain` 49 of 49, each exit 0, empty `.err`; line for line the same as the `cc` mocks (4898541 to 4898543) except the replay source list (15 wide sources instead of 8). The work folders are on scratch (`mock_runs/ocr-cb`, `ocr-reasoning-cb`, `reasoning-chain-cb`); `ocr-cb/ocr/ocr_ocr_2.log` shows the start weights `t2t_stage2_wide-bal_cb_*_best_epoch_0016_complete_valLoss3.7737.pt` for combine, router and expert registry, the real frozen encoders (`text_encoder_best_epoch_0001`, `ocr_encoder_best_epoch_0006`), the text layer adopted from the marker, and "replayed targets keep their own token caps" with `oasst1` and `ultrachat` at 512 and `orca_math` at 512 (the open question about long-form replay rows is answered).
- **What these mocks do not show:** the real DocVQA download and compile (they render 24 pages); the OCR pooled-state distinctness with the real encoder (only `stage-options` measures it; `fit` job 4892873 measured 0.995 in an exaggerated regime and no `stage-options` mock has run on the cluster); the real image-source loaders (no `--real-loaders`).
- **`mock_runs.sh` header (comments only):** the `cb` command lines for `ocr`, `ocr-reasoning`, `reasoning-chain` (added 2026-11-03, Round 45 session) and `stage-options` (new), each with its own `--workdir`.

## Round 47 -- the `stage-options` mock from `cb` failed four checks (job 4904625): a missed path in the forgetting probe, and an OCR state check that could not pass on its fixture (2026-11-07)
Request: "The OCR mock run failed with job number 4904625. Can you see why it failed and make any necessary changes?" The job was `stage-options` (60 of 64 checks, exit 1, empty `.err`). Backup before the change: session scratchpad (`mock_runs.py.before_r47`).
- **Two forgetting-probe failures (`forgetting probe[control]` and `[options]` "0 of 5 in 0.0 min") were my mistake from Round 45.** The probe is written out as `forget_probe.py` and run by itself; its `sys.path` list reached the root and `models/` but not `training_scripts/`, so it died on its first import (`ModuleNotFoundError: No module named 'text_to_text'`, in `stage-options-cb/stage-options/forget_control.log`). When `text_to_text.py` moved I updated the other generated snippets (lines 252, 995, 1315 and the ablation snippet) and missed this one; no local run reaches it because the probe needs real rows and real weights (`fit` and `stage-options` skip it without `--from-csv`). Fixed: `{here!r} + "/training_scripts"` added to the list. The probe body was read for anything else the move could break (only `PROJECT_DIR`-relative helpers and environment variables are used): nothing.
- **Two state-distinctness failures (`ocr[control]` cosine 0.960, `ocr[options]` 0.953, limit 0.9) were a criterion that this fixture cannot meet.** The check judged only the level after the stage; the log shows 0.980 (control) and 0.975 (options) BEFORE any training, because the twelve rendered pages look alike to the frozen OCR encoder (the earlier `fit` mock, job 4892873, started at 0.982 too, and `RUNS_CATALOG.md` 27a had already noted that the start value could not be separated from the stage's effect). New function `state_distinctness_verdict(start, after)` (constants `STATE_COSINE_LIMIT` 0.9, `STATE_COSINE_SLACK` 0.01): below 0.9 after the stage passes, as before; at or above 0.9 the stage is judged by what it did: a healthy start that ends at or above the limit fails, and a start that was already alike fails only if the stage made it worse (more than 0.01). The detail prints both cosines and the change, so the old absolute readout is still there. **This criterion was changed after seeing the result, on purpose and stated here:** the earlier collapse (0.982 to 0.995) still fails, and so does 0.30 to 0.95; the cluster numbers (0.980 to 0.960, 0.975 to 0.953) pass.
- **Tests** (`test_mock_fit_helpers.py`, 32 to 43): the probe's header is run in an isolated interpreter from an empty folder (it failed with the cluster's exact error before the fix); the verdict on the cluster numbers, on the earlier collapse, on a healthy start that crosses, on the slack boundary; the call site `ocr_state_distinctness` driven by a fake probe runner that prints the cluster numbers (and checks that a swapped start/after would be caught); a random encoder stays informational. The other seven test files that reference the harness pass (`test_smoke_ocr_reasoning.py` 5, `test_t2t_round25.py` 18, `test_t2t_round26.py` 20, `test_stage_layer_replay.py` 45, `test_stage_ckpt_guards.py` 12, `test_ocr_to_text.py` 37, `test_ckpt_guard.py` 14).
- **Not verified:** the probe body itself (cluster only); `stage-options` end to end after the change (not re-run locally: the one component that failed needs real weights). The same command resubmitted with the same `--workdir` resumes and skips the finished stages.
- **Verified on the cluster (job 4907607, 2026-11-07, the same command resumed on the same `--workdir`): 51 of 51 checks, exit 0, empty `.err`.** The probe ran for every stage in both arms (5 of 5, 0.5 and 0.4 min) and the OCR state check passed in both arms under the new verdict (control 0.976 to 0.960, options 0.976 to 0.953). The count is lower than the 64 of the first run because a resumed run skips the stages it finds finished (`ocr run 1 ... 0.0 min`, `1 run(s)`); no check was lost.

## Round 48 -- `mock_runs.py ocr --ocr-data-options`: the OCR mock with the extended data options (2026-11-10)
Request: the same as `CHANGELOG_ocr_to_text.md` Round 6 (the mock has to mirror the command that is handed over). Backup: session scratchpad (`mock_runs.py.before_r6`).
- **New flag `--ocr-data-options docvqa-train,cord,rendered`** (any distinct subset; others raise): the OCR scenarios (`ocr`, `ocr-reasoning`) give the stage exactly the variables the handed command sets for those options (`OCR2T_DOCVQA_TRAIN=1`, `OCR2T_CORD=1`, `OCR2T_RENDERED=4`, the last small because the mock's text dataset has 8 rows per source), and build the dataset with the REAL builder (`ocr_to_text.build_extended_dataset`) from fixture parquet shards (page bytes, receipts with ground truth, no Hub) written by the new `OCR_EXT_FIXTURE`, so the cluster's `datasets` and `pyarrow` run the streaming path too. `rendered` needs `--replay-tag` and `--from-csv` (the fabricated text dataset has no passages) and is refused otherwise, before anything runs.
- **New checks:** the dataset was built by the real builder; the stage said which options it runs with; it used the built dataset and fetched or built nothing itself; it trained on exactly the fixture's rows (`[data] train rows: N | val rows: M`); the progress file records the options. Existing checks unchanged.
- **Tests** (`test_mock_fit_helpers.py`, 41 to 49): the option names and the environment, the flag on the command line, a refused `rendered`, a refused unknown name, and the fixture run in a temporary folder for two combinations (folder names, counts, the marker).
- **Found by running it locally:** the scratch `optuna` overlay of the stage-2 mocks was an incomplete copy (no `__init__.py`); the OCR `tune` needs the real library, so a complete overlay was made from MLenv's packages (not installed into any environment). The failure was the local environment's, not the code's.
- **Header lines of `mock_runs.sh`** (comments only): the cluster command from `cb`, `--ocr-data-options docvqa-train,cord,rendered --workdir .../mock_runs/ocr-data-cb`.
- **Cluster result (job 4913614, 2026-11-10, `mock_runs.sh ocr ... --ocr-data-options docvqa-train,cord,rendered --replay-tag wide-bal --from-csv ...`): 27 of 27 checks, exit 0, empty `.err`.** The extended dataset was built by the real builder from fixture shards (train: 20 DocVQA, 20 receipt questions, 4 rendered passages from each of `squad_v2`, `hotpot_qa`, `ruletaker`; validation 4 + 10 + 1 per source), with the rendered passages made from real `wide-bal` rows on the cluster's Pillow 9.4 (the font path of `CHANGELOG_ocr_to_text.md` Round 7); the stage tuned and trained on it through the real `main()`, said which options it runs with, used the built dataset without building or fetching anything, read exactly the fixture's rows (52 train, 17 validation) and wrote the options, rendered sources included, into the progress file.
## Round 49 -- `TEXT_TO_TEXT_SUMMARY.md` (2026-11-24)
Request: "create a markdown file in the main directory that lists the changes we made to the text to text sequence, what ended up working, and the final results for the decoder ... pull from the Log markdown files", then "make this summary standalone so that it can work without any other context". New file `TEXT_TO_TEXT_SUMMARY.md` in the project's main directory (documentation only; no code or data touched). It was compiled by reading `RUNS_CATALOG.md` (sections 2 to 3, 7 to 10, 12 to 17, 19 to 26, 29 to 32), `CHANGELOG_text_to_text.md` (Phase 0 and Rounds 15 to 48), `CHANGELOG_TextOutput.md` (Rounds 4 and 5), `CHANGELOG_EncCombine.md`, `CHANGELOG_diagnose_state_collapse.md`, `CHANGELOG_text_escape.md`, `CHANGELOG_t2t_replay.md`, `STAGE2_WIDE_DATASETS.md` (the mix iterations and the `wide-bal` addendum) and `MODEL_ARCHITECTURE.md`; every number was copied from them, and a few claims were corrected against the logs while writing (the checkpoint-loader fix, the licence override of the `wide-full` build, the loss-recipe arms' numbers). The second version defines the project, the model, every run name and every metric in the text, has no pointer into the logs in its body (they are listed in an appendix), and describes the corrections the logs made along the way. It must be kept in step with the logs if the decoder or its mix ever changes.


## Round 50 (2026-11-26): `TEXT_TO_TEXT_SUMMARY.md` updated with the control arm's result
The paragraph "How `cb` looks downstream" said the control that separates the training effect from the reasoning module had not been run. It has (`RUNS_CATALOG.md` section 46): the decoder-only control scores 0.263 against cb's 0.068 (training effect +0.195) and TRM 0.264 (TRM minus control +0.001 [-0.014, +0.016]); the paragraph now says so. No other part of the summary changed.


## 2026-12-01 (no behaviour change): the default scratch root no longer names a cluster path
The default scratch folder of `training_scripts/text_to_text.py`, `training_scripts/dim_tune.py` and `tools/mock_runs.py` follows `T2T_SCRATCH_DIR` first (where the module has it), then the environment variable `CLUSTER_SCRATCH` (set by `secrets.env` through the launchers), then a `scratch/` folder inside the project; the trailing slash is kept. See `CLEANUP_LOG.md` (2026-12-01, third pass).
