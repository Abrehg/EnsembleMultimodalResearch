# Changelog: collapse_fix_harness.py

New file — the offline, real-GPU, real-d_model=1024 verification harness
for the collapse investigation (see `CHANGELOG_text_to_text.md`/
`CHANGELOG_EncCombine.md` for the full context). Deliberately reuses
`text_to_text.py`'s real functions directly (`encode_to_state`,
`compute_task_loss`, `t2t_rl_term`, `salience_diversity_loss`/
`salience_margin_loss`, `decoder_diversity_loss`/`_buffer_diversity`,
`koleo_loss`, `gate_scale_summary`, `build_model`, `SpmCodec`, etc.)
rather than reimplementing them, specifically so this harness can never
silently diverge from what a real `text_to_text.sh` run actually does.
Only the per-row loop's outer scaffolding (data loading, epoch/step
bookkeeping, checkpoint-free operation) is new. Always builds `combine`/
`router`/`expert_registry` from a fresh init (`checkpoint_prefix=
"t2t_HARNESS_THROWAWAY_NO_REAL_FILE"`, a prefix no real file will ever
match) — deliberate, so this harness tests "does the architecture train
correctly from scratch" in isolation, not "can old collapse-era weights
recover."

This file's own history is almost entirely "mirror whatever
`text_to_text.py`'s `train_stage` just gained" — see
`CHANGELOG_text_to_text.md` for the *why* behind each of these; this
entry just tracks where the harness picked each one up.

## Round 1 — initial creation (P1.1/P1.2 verification)

Created to verify P1.1 (decoupling anti-collapse coefficient ramps from
`total_steps`) and P1.2 (raised `scheduled_sampling_prob`) at real GPU
scale, since those two fixes were designed and locally reasoned about but
never confirmed against real training dynamics. Fixed a methodology bug
up front: `_schedule_weights` (the supervised/RL blend) and the LR
scheduler both use `total_steps` as their progress-fraction denominator,
so this harness explicitly passes the REAL production `total_steps`
(~68,700) into both, even though it only executes `HARNESS_TARGET_STEPS`
itself — otherwise a short run's own small step count would make both
ramp to full strength almost immediately, measuring something that
doesn't match what the real run experiences at a given `global_step`.

**Result**: P1.1/P1.2 failed at real scale (`unique_pred_fraction` still
pinned at 0.003-0.005 across 8000+ steps) — the finding that motivated
P2.2 and, eventually, the whole architecture investigation.

## Round 2 — P2.2 (`decoder_diversity_batch_contrastive_loss`) mirrored in

Added the same batch-boundary block `text_to_text.py` gained for the new
batch-local supervised-contrastive term, including the shared
single-`encode_to_state`-call-per-row + single-`backward()` pattern (both
`koleo_loss` and the contrastive term need a live graph over the same
batch, and each row's own graph from the main loop is already freed by
that row's own `backward()` call, so this re-encodes the batch once more
rather than twice).

**Result**: also failed at real scale (`slurm-4772416`\slurm-4781717`):
`unique_pred_fraction` still pinned despite the contrastive term's logged
value being genuinely nonzero — the finding that triggered the Phase 0
diagnostics in `CHANGELOG_text_to_text.md`.

## Round 3 — Phase 0 diagnostics mirrored in

Picked up `state_similarity`'s call-site change (3-tuple -> 4-tuple
return from `evaluate_rewards`) and the new `koleo` value in the periodic
log line.

## Round 4 — `gate_scale_summary` mirrored in

Added `gates = t2t.gate_scale_summary(model)` to the same periodic log
block, right after the architecture fixes in `CHANGELOG_EncCombine.md`/
`CHANGELOG_Logic.md` landed — this is the run
(`collapse_fix_harness_slurm-4795036.out`) that produced the "healthy
early, relapses later" finding, and the follow-up `slurm-4800583` run
(denser 150-step eval, `HARNESS_TARGET_STEPS=3000`) that used the newly
logged gate values to rule out "the gates reopened" as the relapse
mechanism (see `CHANGELOG_text_to_text.md`'s `gate_scale_summary` entry
for the full result).

## Round 5 — `encoder_koleo_loss` mirrored in

Updated the batch-boundary block's `encode_to_state` call to
`return_encoder_memory=True`, pooled the returned `memory` tensor the same
way as `state`, and added `encoder_koleo = t2t.koleo_loss(...)` with its
own coefficient into `batch_term_loss`, plus the new value in the periodic
log line.

**Result** (`slurm-4829152`, 8000 steps): `encoder_koleo` itself
genuinely recovered to a healthy range for a long stretch (~step
4200-7000) after an elevated first ~4000 steps — the term works. But
`state_sim`/`unique_pred_fraction` still showed full collapse at some of
those same later checkpoints, and the decoder's dominant failure mode
shifted from full-length repeated-token loops to a single fluent default
word repeated across sources — real progress, not full resolution. Full
analysis in `CHANGELOG_text_to_text.md`'s `encoder_koleo_loss` entry.

## Round 6 — `pool_koleo_loss` + `most_common_pred_fraction` mirrored in

Both added directly in response to Round 5's result (see
`CHANGELOG_text_to_text.md` for the full reasoning):

- Updated the batch-boundary block's `encode_to_state` call to unpack 3
  values (`r_state, r_memory, r_combined`) instead of 2, added
  `pooled_pools`/`pool_koleo` alongside the existing
  `pooled_memories`/`encoder_koleo`, and added `pool_koleo` to the
  periodic log line.
- Updated the `t2t.evaluate_rewards(...)` call site to unpack 5 return
  values instead of 4 (new `most_common_pred_fraction` inserted right
  after `unique_pred_fraction`), added it to the per-checkpoint JSONL
  `result` dict and the `[VAL]` log line.

**Result** (`slurm-4829741`, 8000 steps): regressed. See Round 7.

## Round 7 — regression review: `pool_koleo_coef` → 0.0, common-mode diagnostic mirrored in

**Trigger**: `slurm-4829741` regressed against `slurm-4829152`. Early state
diversity was worse, and `most_common_pred_fraction` was 1.000 at most
validation points (single-answer collapse across all three sources).

**Analysis** (full detail in `CHANGELOG_text_to_text.md`'s "Regression
review" section): in this run's own log, `pool_koleo` tracked `koleo` to
within 0.016 on average while the router gate was small (steps ≤ 1000),
so the Round 6 term was duplicating an existing gradient and doubling
koleo pressure on the pooled representation. Separately,
`encoder_koleo` sat in the collapsed range (~+2.2 to +2.8) for ~2000 steps
despite its active coefficient. A shared-offset mechanism is the likely
cause, but it has not been measured yet.

**Changes**:
- No code change to the harness's loss logic. It reads
  `t2t.HYPERPARAMS["reward"]` (`coefs`), so the `pool_koleo_coef: 0.0`
  change in `text_to_text.py` applies here automatically. The term is
  still computed and logged.
- Added `cm_memory` and `cm_state` to the periodic log line, using
  `t2t.common_mode_ratio(...)` on the stacked `pooled_memories`/
  `pooled_states` already in scope in the batch-boundary block. Measures
  whether a shared offset dominates the vectors that `koleo_loss`
  normalizes.

**Verified**: `py_compile` clean. `common_mode_ratio` unit-tested (diverse
batch 0.37, offset-dominated batch 106, single row NaN). Zero coefficient
confirmed to remove the gradient while the value is still computed.

**Not yet run.** Suggested next run: a short A/B (≈1000 steps, pool_koleo
off, which is now the default) to check whether state diversity recovers
toward `slurm-4829152`'s early numbers. Read `cm_memory` alongside
`encoder_koleo` in that run to test the offset hypothesis.

## Round 8 — pre-dispatch hygiene for an A/B rerun

**Trigger**: asked whether to redispatch the harness after Round 7. Checking
what the next run would actually produce surfaced three problems that would
have made it misleading:

1. **No seeding.** Neither `collapse_fix_harness.py` nor `text_to_text.py`
   seeds torch or the global `random` module, so combine/router/expert init
   differs on every run. A single-seed comparison couldn't separate an
   effect from init variance.
2. **Shared results file.** `RESULTS_PATH` was a fixed name, and
   `collapse_fix_harness_results.jsonl` already held 140 lines from earlier
   runs. Every run appended to it, so new results would mix with old data.
3. **Concurrency unknown.** Two harness jobs appending to the same file would
   interleave their results. Whether another job is still running can only be
   checked with `squeue` on the cluster, not from this environment.

**Changes** (`collapse_fix_harness.py` only; `text_to_text.py` unchanged):

- **Seeding**: `main()` now calls `torch.manual_seed(HARNESS_SEED)` and
  `random.seed(HARNESS_SEED)` before anything builds a model. `HARNESS_SEED`
  defaults to 0 and comes from the environment. Two arms given the same seed
  start from identical init, so their difference is attributable to the code
  change.
- **Run-scoped results file**: `RESULTS_PATH` is now
  `collapse_fix_harness_results_{RUN_TAG}.jsonl`, where `RUN_TAG` is
  `HARNESS_RUN_TAG`, falling back to `SLURM_JOB_ID`. Each run writes its own
  file. The existing 140-line file is left untouched as history.
- **Coefficient override for the A/B**: `main()` takes a copy of
  `HYPERPARAMS["reward"]` and applies `HARNESS_POOL_KOLEO_COEF` to
  `pool_koleo_coef` if set. The shared dict is not mutated. Unset, the
  default (0.0 after Round 7) applies, so the "off" arm needs no env var.
  The "on" arm uses `HARNESS_POOL_KOLEO_COEF=1.0`.
- **Logging**: the seed, run tag, and effective coefficients are printed at
  startup, so each log records what it actually ran.

**Verified**: `py_compile` clean. The override and seed lines were checked by
grep. Not run.

**Dispatch plan** (not yet executed):
```bash
# arm A: pool_koleo off (current default)
HARNESS_TARGET_STEPS=1000 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=1.5 \
  HARNESS_SEED=0 HARNESS_RUN_TAG=ab_off sbatch --time=02:00:00 collapse_fix_harness.sh
# arm B: pool_koleo on (regression-reproduction arm)
HARNESS_TARGET_STEPS=1000 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=1.5 \
  HARNESS_SEED=0 HARNESS_RUN_TAG=ab_on HARNESS_POOL_KOLEO_COEF=1.0 \
  sbatch --time=02:00:00 collapse_fix_harness.sh
```
The two arms share a seed, so they start from identical init. Before
submitting, confirm with `squeue -u $USER` that no harness job is still
running.

**What to read from the output**: `state_sim_within/across` and
`most_common_pred_fraction` at each `[VAL]` line, and `cm_memory` alongside
`encoder_koleo` in the step lines. The question is whether arm A's early
state diversity recovers toward `slurm-4829152`'s numbers (step 300
state_sim_within ≈ 0.21) and whether arm B reproduces `slurm-4829741`'s
early collapse (≈ 0.75). If both arms look the same, the regression was
init variance, not the term.

## Round 9 — A/B results, budget miss, blank-penalty fix, pos0 diagnostic, cleanup

**Runs**: `slurm-4829831` (`ab_off`, `pool_koleo_coef=0.0`) and `slurm-4829832`
(`ab_on`, `pool_koleo_coef=1.0`), both seed 0, both 1000-step targets. Full
analysis is in `CHANGELOG_text_to_text.md` ("A/B result"). Summary: pool on
reproduces the earlier early collapse at the same step (state 0.78/0.75 at
step 300, koleo +1.7) and pool off stays differentiated (0.11/0.00). The
pool term is confirmed as the cause.

**My error — budget**: I estimated about 45 minutes per arm. Both arms hit
`HARNESS_MAX_HOURS=1.5` before 1000 steps: `ab_off` stopped at 481 steps and
`ab_on` at 651. Observed pace was about 8–12 s/step (step 50 at 7–13 min),
slower than the earlier 8000-step run's average. The arms also got less
done than the earlier run's early pace suggests. Possibly node contention;
not verified. Recommended budget for 1000 steps with eval every 100:
`HARNESS_MAX_HOURS=3.5`, `--time=04:00:00`.

**Changes**:
- `compute_task_loss`: the blank penalty now covers PAD, BOS, and EOS
  (all decode to `''`), not EOS alone. Same ramp and gating. Verified
  through the real `compute_task_loss` (penalty equals the summed special
  mass at position 0). The `text_to_text.py` side is detailed in its
  changelog.
- `pos0_diagnostics(expert, states)` added to `text_to_text.py`.
  `collapse_fix_harness.py` runs it on 100 validation rows in eval mode with
  no grad at each validation checkpoint. Output goes to the `[VAL]` line
  (`pos0_top`, `pos0_mean_p`) and to the JSONL under `"pos0"`.
- Not wired into `train_stage`'s periodic print. That is a follow-up.

**Cleanup**: the legacy shared results file (140 lines, covering
`slurm-4829152`, `slurm-4829741`, and earlier runs) was moved, not deleted, to
`text_to_text_data/collapse_fix_harness_archive/collapse_fix_harness_results_legacy_shared.jsonl`.
Reversible, and it holds the step-300 numbers the earlier changelogs cite.
The two A/B results (`collapse_fix_harness_results_ab_off.jsonl`,
`collapse_fix_harness_results_ab_on.jsonl`) stay in place. The old `.out`
and `.err` logs are untouched, since they will be cleared separately.

**Known, not changed — harness warning**: each job's `.err` shows a PyTorch
`UserWarning` that a non-bool attention mask is converted to bool on every
call, which slows the fast path. The source is the causal mask built by
`TextOutput._causal_mask`, which is a float `-inf` mask. Fixing it means
changing the mask dtype in `models/Experts/TextOutput.py`, which is outside
this file. It is a performance issue only, and I didn't touch it.

**Verified**: `py_compile` clean for both files. `pos0_diagnostics` run on a
small real expert. Blank penalty checked through the real loss. Not yet run
on the cluster with the widened penalty.

## Round 10 — review of `slurm-4829926`, blank-penalty switch, windowed logging

**Run**: `slurm-4829926` (`pos0` tag, pool off, seed 0, widened penalty).
Stopped at 634 of 1000 steps by the 3.5-hour budget. Findings are in
`CHANGELOG_text_to_text.md` ("Review of `slurm-4829926`"). Short version:
- The EOS-start empty output is confirmed at step 300 (EOS 100/100, mass 0.72).
- PAD and BOS mass is 0.000 at every trained checkpoint.
- The dominant failure is now a constant first content token that ignores
  state (100/100 rows at steps 400 and 500), followed by a repetition loop.
- Step 300 state collapsed (0.94/0.89) where `ab_off` (same seed, EOS-only) did
  not (0.11/0.00). That points at the widened penalty, but one seed is not
  proof.

**Changes** (`collapse_fix_harness.py`):
- `HARNESS_BLANK_IDS=eos|all` (default `all`). Sets
  `coefs["blank_penalty_ids"]`. `eos` restores the original EOS-only penalty.
  Anything else raises. The chosen set is printed at startup as `[coefs]
  blank_penalty_ids=...`.
- Windowed logging. The `step%50` line now reports `ce_avg50` (mean CE over the
  window), `special0` (mean PAD+BOS+EOS mass at position 0), and `eos0`,
  computed from the `probs0` that `compute_task_loss` already returns. The old
  single-row `ce` swung from about 2 to about 185 between log lines, which made
  trends unreadable.
- Startup now also prints the effective `pool_koleo_coef`, `encoder_koleo_coef`,
  `koleo_coef`, and `blank_penalty_ids`.

**Pace problem (open)**: 634 steps in 210 min, about 20 s/step. Earlier, the
8000-step run averaged about 2.6 s/step (343 min total). Nothing in the code
since that run adds meaningful per-step cost (cheap stacks, one `isin`, a few
`.item()` syncs). Most likely node or GPU contention. Not verified. Check
`sacct`/`nvidia-smi` on the node before trusting any timing, and budget
generously until it's understood.

**Recommended controlled A/B** (same seed, pool off, one variable changed):
```bash
HARNESS_TARGET_STEPS=600 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=4 HARNESS_SEED=0 \
  HARNESS_RUN_TAG=blank_eos HARNESS_BLANK_IDS=eos sbatch --time=05:00:00 collapse_fix_harness.sh
HARNESS_TARGET_STEPS=600 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=4 HARNESS_SEED=0 \
  HARNESS_RUN_TAG=blank_all HARNESS_BLANK_IDS=all sbatch --time=05:00:00 collapse_fix_harness.sh
```
Read at step 300: `blank_eos` should match `ab_off` (≈0.11/0.00). If
`blank_all` collapses there again (≈0.9/0.9), the widened penalty is the cause.
Also check `pos0_top` at 400–600 for whether the constant-first-token problem
depends on the penalty.

**Verified**: compile clean. The override path was checked through the real
`compute_task_loss`: `eos` gives P(EOS) ≈ 0 and `all` gives 0.9951 for the same
distribution. Not yet run on the cluster.

**Still open** (not changed): the `UserWarning` about the float causal mask
(performance, in `TextOutput._causal_mask`). And the constant-first-token
decoder failure, which needs a loss change on the first decode step, not a
harness change.

## Round 11 — review of `slurm-4829973` (blank_eos) and `slurm-4829974` (blank_all), determinism, margin diagnostics

**Runs**: 600-step controlled A/B, pool off, seed 0, one variable changed
(`HARNESS_BLANK_IDS=eos` vs `all`). Both stopped on the time budget or at
target; both finished.

**Finding 1 — the runs are not reproducible.** Identical configs diverge at
step 50: koleo 0.3055 (`4829926`), 0.3236 (`4829974`), 0.2936 (`4829973`); cm_state
0.992 / 1.047 / 1.008. Seed 0 is set, but no deterministic mode was on. The
step-300 numbers for the same config disagree sharply: `4829926` collapsed
(0.94/0.89), `4829974` did not (0.15/−0.01). So the earlier "widened penalty
causes early collapse" reading is not supported. It is one non-reproducible
run. No single-run A/B result from before this round can be trusted for small
effects.

**Finding 2 — the penalty set is not the bottleneck.** Both arms collapse by
step 400–600. `blank_eos` at 300 (0.13/0.03) matches the earlier pool-off run
(0.11/0.00), but goes collapsed at 500–600 (0.99/0.97, 0.9997/0.9988).
`blank_all` is healthy at 300 and collapses at 400 (0.86/0.81) and 600.

**Finding 3 — EOS takes over again while the penalty is weak.** The blank
penalty's weight is on a ramp, so during these steps it is only 0.2–0.4
(`blank_w` in the log). The per-row CE it competes with is 10–100. At step 400
`blank_eos` has EOS 100/100 (mass 0.71), and at 500 `blank_all` has EOS 100/100
(mass 0.97). The ramp keeps the penalty too weak to hold EOS down through the
first 1000 steps.

**Finding 4 — the constant first token is in every checkpoint of both arms.**
`pos0_top` is 90–100/100 identical argmax at most checkpoints, with state
differentiated across sources. The argmax changes between checkpoints (e.g.
`12267`, `10105`, `207`), but the decoder emits one token for everything at any
given point. The token does decode to a real word, and the repetition loop
follows.

**Changes** (`collapse_fix_harness.py`, `collapse_fix_harness.sh`,
`text_to_text.py`):
- **Deterministic mode.** `torch.backends.cudnn.deterministic=True`,
  `cudnn.benchmark=False`, and `torch.use_deterministic_algorithms(True,
  warn_only=True)` in the harness, plus `export CUBLAS_WORKSPACE_CONFIG=:4096:8`
  in the job script (it must be set before CUDA starts). `warn_only` keeps any
  op without a deterministic kernel from crashing the run. Runs should now
  reproduce step for step on the same node.
- **`HARNESS_BLANK_COEF`.** A fixed blank-penalty weight that replaces the ramp
  when set, so the penalty can be tested at full strength from step 1.
  Unset, the ramp applies, which keeps the current behavior.
- **Margin diagnostics in `pos0_diagnostics`.** Two new fields, logged on the
  `[VAL]` line as `pos0_margin` and `pos0_row_std`, and stored under `"pos0"` in
  the JSONL. `pos0_margin` is the mean top-1 minus top-2 logit gap at position 0.
  `pos0_row_std` is the across-row standard deviation of the top-1 logit. If
  `row_std` is much smaller than `margin`, the state reaches the decoder but
  cannot flip the first token. If it is comparable, the state is changing the
  decision and the bottleneck is elsewhere. This is the decisive test for
  finding 4.

**Analysis on the production checkpoints**: the trained combine, router, and
text-output checkpoints were moved by the user to `bench/`. The first attempt
at the first-step analysis on them was stopped before it finished (a
background-task teardown, not a result), so nothing from it is recorded. It is
re-run in Round 12.

**Verified**: compile clean for both files. Not run on the cluster.

**Recommended next run** (determinism means these should reproduce):
```bash
HARNESS_TARGET_STEPS=600 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=4 HARNESS_SEED=0 \
  HARNESS_RUN_TAG=det_a HARNESS_BLANK_IDS=all HARNESS_BLANK_COEF=1.0 \
  sbatch --time=05:00:00 collapse_fix_harness.sh
```
Run it twice with the same settings. If the two runs match step for step, the
determinism fix worked and the single-run comparisons can be trusted again. If
they don't, the source is still nondeterministic and the warning output shows
which op.

## Round 12 — review of `slurm-4830018` (det_a), complete determinism, cross-attention diagnostic

**Run**: `slurm-4830018`, tag `det_a`, 600 steps, pool off, `HARNESS_BLANK_COEF=1.0`
(confirmed in the step lines: `blank_w 1.0000` throughout). Only one `det_a` run
exists, so determinism is **not yet verified**; that needs a second identical run.

**Results (VAL)**:

| step | unique | most_common | state within/across | pos0_top | margin | row_std | row_std/margin |
|---|---|---|---|---|---|---|---|
| 100 | 0.095 | 0.67 | 0.47 / 0.27 | 7358 ×99 | 8.06 | 4.04 | 0.50 |
| 200 | 0.010 | 0.94 | 0.42 / 0.19 | 18071 ×93 | 0.50 | 0.104 | 0.21 |
| 300 | 0.005 | 1.00 | 0.35 / 0.18 | 7358 ×100 | 0.57 | 0.083 | 0.15 |
| 400 | 0.035 | 0.84 | 0.31 / 0.09 | 23661 ×100 | 4.47 | 0.045 | 0.01 |
| 500 | 0.010 | 0.995 | 0.49 / 0.13 | 2442 ×100 | 1.43 | 0.064 | 0.045 |

**Finding 1 — the state stops changing the first token early.** At step 100 the
state moves the top logit by about half the margin (row_std/margin 0.50), so it
does influence the decision. From step 200 on, the ratio drops to 0.01–0.2. The
first token is effectively state-invariant from about step 200, and this happens
while state diversity stays healthy (within/across 0.31–0.49 / 0.09–0.19). So the
state reaches the decoder, and the decoder stops using it.

**Finding 2 — the degeneration is partly reduced, not fixed.** Compared with
Round 9–10 runs, unique fraction is higher at 100 and 400, but most_common is
0.995 at step 500, which is worse. Mixed, not a clear improvement.

**Finding 3 — determinism is incomplete.** The stderr shows a memory-efficient
attention kernel and `cumsum_cuda_kernel` flagged nondeterministic. `warn_only`
lets them run, so the same config can still diverge.

**Changes** (`collapse_fix_harness.py`, `text_to_text.py`):
- **Force the math attention kernel.** `torch.backends.cuda.enable_mem_efficient_sdp(False)`
  and `enable_flash_sdp(False)` at harness import. The math path is
  deterministic and has the same semantics, just slower. Guarded with `hasattr`.
  `cumsum` remains a known source of tiny reordering noise in the length term; it
  is noted, not changed.
- **Cross-attention diagnostic in `pos0_diagnostics`.** A forward hook on
  `expert.decoder_layer.multihead_attn` captures, at the first decode step, the
  query entering cross-attention and its output for each state. `xattn_ratio` is
  the norm of the across-row std of that output divided by the norm of the mean
  query. It is logged on `[VAL]` as `xattn_ratio` and stored in the JSONL. Small
  values mean the state barely moves the decoder residual at this step. The hook
  is removed after use, so nothing stays attached (verified: 0 hooks remain).

**Decision rule** (to read from the next run and the trained-decoder check):
- If `xattn_ratio` is small while `pos0_row_std/margin` is also small, the state
  is lost **inside cross-attention**. The fix is at the decoder input (how the
  state enters: its common-mode, its normalization, or the cross-attention's
  learned sharpness).
- If `xattn_ratio` is large but `row_std/margin` stays small, the state is lost
  **downstream** of cross-attention (the FFN or final norm). The fix is there.

**Verified**: compile clean. The hook was checked on a small real expert (ratio
computed, hook removed). Not yet run on the cluster. The trained-decoder check
(`bench/` checkpoints) is running in the background; its numbers will be added
here when it finishes.

**Recommended next runs**:
```bash
# two identical runs to test determinism (must match step for step)
HARNESS_TARGET_STEPS=600 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=4 HARNESS_SEED=0 \
  HARNESS_RUN_TAG=det_b HARNESS_BLANK_IDS=all HARNESS_BLANK_COEF=1.0 sbatch --time=05:00:00 collapse_fix_harness.sh
HARNESS_TARGET_STEPS=600 HARNESS_EVAL_EVERY=100 HARNESS_MAX_HOURS=4 HARNESS_SEED=0 \
  HARNESS_RUN_TAG=det_c HARNESS_BLANK_IDS=all HARNESS_BLANK_COEF=1.0 sbatch --time=05:00:00 collapse_fix_harness.sh
```

## Round 13 — per-element `pos0` state dependence on the VAL path

**Change**: the VAL block now prints a `[POS0-ELEM]` line after `[VAL]`, one
`rel_spread` per element in forward order (`token_emb` … `text_out`), read from
the new `pos0["elements"]` returned by `text_to_text.pos0_diagnostics` (see
`CHANGELOG_text_to_text.md`). The JSONL already stores the whole `pos0` dict, so
`elements` is written there too, with no extra code.

**Why a separate line**: `[VAL]` is already long. A separate line keeps it
scannable and lets a grep for `POS0-ELEM` pull the chain on its own.

**Verified**: `py_compile` passes. The `[VAL]` line is unchanged. The new line
is covered by the `text_to_text` element test (see that changelog).

**Not yet verified on a real run**: the `[POS0-ELEM]` output has not yet come
from a harness job. It needs the next submitted run.

## Round 14 — review of `slurm-4830128` (det_b) and `slurm-4830129` (det_c), 600 steps

**Setup**: both jobs ran 600 steps (`HARNESS_TARGET_STEPS=600`, eval every 100,
4000-row pool, real d_model 1024 with the frozen text encoder). Same seed, same
config. They differ only in `run_tag`.

**1. Determinism is confirmed end to end.** Every `[VAL]` line matches between
det_b and det_c through step 600: `val_loss`, `unique_pred_fraction`,
`state_sim_*`, all `pos0_*` fields, and `xattn_ratio`. Earlier, only the first
300 steps were confirmed. This settles the open `det_c` status.

**2. Collapse is not fixed, and it is not an upstream state problem.**
- `unique_pred_fraction` trajectory 0.12 → 0.01 → 0.005 → 0.005 → 0.005 → 0.005.
  Pass criterion (>0.02 for consecutive checkpoints) not reached.
- `most_common_pred_fraction` 1.000 from step 300 on. Generations are one token
  repeated to max length: `Fort Fort …` (step 300), empty / EOS (step 400),
  `Monument …` (step 500), `Business …` (step 600).
- The attractor token changes at every checkpoint: 14826, 17069, 3097, 3 (EOS),
  15159, 8368. The decoder keeps finding a new single-token attractor rather than
  settling on one.
- Encoder side is healthy. `koleo` −0.18 to −0.27 and `encoder_koleo` likewise
  (the healthy range; the collapsed range was +3 to +18). Cross-source state
  similarity falls from 0.27 (step 100) to 0.04 (step 300) and 0.007 (step 500).
  The states stay differentiated by source. The decoder ignores them.

**3. The loss is dominated by confident errors.** `ce_avg50` is 48 at step 300,
97 at step 350, 110 at step 400, 87 at step 500, and 87 at step 600. Uniform CE
over the 32k vocabulary is ln 32000 ≈ 10.4, so these values mean the decoder is
confidently wrong by a large margin. `pos0_margin` rises to 76.4 at step 500,
which matches a logit-scale blow-up. `val_loss` reaches 146 at step 500.

**4. The two diversity terms are at their floors, and their gradient is zero there.**
- `decoder_div = 9.2103` at steps 400 and 500. That is `-log(dist)` with
  `dist = sqrt(eps) = 1e-4` (eps = 1e-8), which is `decoder_diversity_loss`'s floor
  when the new first-token distribution is identical to its nearest buffer entry.
- `contrastive = 1.0000` at steps 400–500. With all rows identical, every pairwise
  cosine is 1, and the no-positive branch returns the mean cosine, which is 1.0.
- At both floors the gradient is zero, because `d(cos)/dx` and `d(dist)/dx` both
  vanish when the two vectors coincide. So the repulsion cannot act once outputs
  have fully collapsed to the same distribution. This explains why the terms
  never moved the floor. It is a property of the loss form, not of the weights.

**5. ReZero gates are still near zero.** `gate_lin_attn` 0.0014–0.0021,
`gate_lin_ffn` 0.0014–0.0028, `gate_full_attn` 0.0021–0.0037, `gate_pool_ffn`
0.0018–0.0076 throughout 600 steps. The combine path stays close to its zero-init
state. The frozen encoder's pooled state therefore passes through almost
unchanged. This matters for reading the bench result (see
`CHANGELOG_text_to_text.md`).

**Status**: determinism is closed. Collapse is not. The decoder is the
remaining problem, and the evidence points at (a) logit scale and (b) the
diversity-loss form. No decoder change has been made. Those changes need a
decision (see the chat summary).

## Round 15 -- local offline arms for the decoder directions

**Change** (harness, `collapse_fix_harness.py`):
- `mode_mass_coef` added to the batch-boundary term, mirrored from
  `text_to_text.py` (same call site, same structure).
- `HARNESS_DEVICE` (env override) chooses cuda, mps, or cpu. The default still
  auto-detects, so cluster runs are unchanged.
- `T2T_SCRATCH_DIR` and `HARNESS_RESULTS_DIR` let a Mac run read the scratch mount
  and write its results locally, so no local run writes into cluster scratch.
  The cluster default is unchanged. The comment that claimed "no override needed"
  was wrong for the Mac and has been replaced.
- A `[variant]` log line at startup records `T2T_DECODER_FFN_GATE`,
  `T2T_DECODER_LOGIT_CAP` and `mode_mass_coef`, so each results file says what
  produced it.

**Findings while setting this up**:
- The harness trains the combine, router and decoder from fresh initialization.
  Only the frozen text encoder is real, so local and cluster runs are comparable.
- MPS: 48 minutes passed without reaching step 50. That rate is too slow for
  the arms, so the arms run on CPU. CPU measured 2 steps plus one validation in
  2.0 minutes, including the variant code paths.
- The first smoke attempt wrote nothing on the Mac: the harness hard-coded
  `/gpfs` for its results directory, which is read-only here. Fixed by
  `HARNESS_RESULTS_DIR`.

**Local arms** (600 steps each, same seed, eval every 100, 4000-row pool, 200
val rows, CPU, 3 threads per arm, run in parallel):

| tag | variant |
|---|---|
| `local_base` | none (default architecture, mode-mass off) |
| `local_ffn` | `T2T_DECODER_FFN_GATE=1` |
| `local_cap` | `T2T_DECODER_LOGIT_CAP=30` |
| `local_mode` | `T2T_MODE_MASS_COEF=1.0` |

Results: `~/t2t_local_results/collapse_fix_harness_results_<tag>.jsonl`,
logs: `~/t2t_local_results/logs/<tag>.log`. Results are compared against each other
and against the cluster det_c run. They are not expected to match it, because
the hardware differs.

**Status**: stopped (SIGTERM) for machine sleep, at about 1 h 50 min of run time, before any arm reached its first eval (step 100). No results were written, and the harness keeps no checkpoints, so the arms restart from step 0. Logs remain in `~/t2t_local_results/logs/`. Cluster route (current): `decoder_arms.sh`, a single sbatch job (1 node, 4 GPUs, 48 h, qos dcs-48hr) that runs the four arms in parallel, each pinned to its own GPU with `CUDA_VISIBLE_DEVICES`, and waits for all four. It preflights the variant markers and the frozen encoder checkpoint, and it logs each arm to `decoder_arms_<jobid>_<tag>.log`. It contains no tokens; set `HF_TOKEN` in the environment if needed. It supersedes the earlier four-job submitter `submit_decoder_arms.sh` (kept for reference). The earlier design: `submit_decoder_arms.sh` submits the same four variants as four GPU jobs via `collapse_fix_harness.sh`, with the det_c config (600 steps, eval every 100). It checks the variant markers exist before submitting, and `DRY_RUN=1` prints the commands without submitting. Run it on the cluster login node; the Mac can be off. Results land as `collapse_fix_harness_results_decoder_{base,ffn,cap,mode}.jsonl`. Restarting the local launcher is the fallback. Each arm's JSONL is appended per eval, so partial runs leave data behind once step 100 is reached.

## Round 15 results -- cluster job `decoder_arms` (4830467), 600 steps each

All four arms completed 600 steps (base 108 min, ffn 124, cap 90, mode 149). No arm
escaped the collapse. `unique_pred_fraction` at steps 100 / 200 / 300 / 400 / 500 / 600:

| arm | 100 | 200 | 300 | 400 | 500 | 600 | step-600 pos0 top token |
|---|---|---|---|---|---|---|---|
| base | 0.005 | 0.015 | 0.005 | 0.010 | 0.005 | 0.005 | 1417 (100 of 100 rows) |
| ffn (`T2T_DECODER_FFN_GATE=1`) | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 17540 (100 of 100) |
| cap (`T2T_DECODER_LOGIT_CAP=30`) | 0.005 | 0.010 | 0.005 | 0.005 | 0.005 | 0.005 | id 3 (100 of 100) |
| mode (`T2T_MODE_MASS_COEF=1.0`) | 0.010 | **0.590** | 0.005 | 0.015 | 0.005 | 0.005 | id 3 (100 of 100) |

Points for reading these:
- The `mode` arm's step-200 spike (0.59) is one transient checkpoint. Step 300 is back at the
  floor. The step-200 pos0 is still a single token for all 100 rows, so the 0.59 came from a
  spread of free-run generations, not from the first token. It is not a pass.
- At step 600, `xattn` stays large in every arm (0.19 to 2.07), but the spread falls after it
  (`norm3` 0.003 to 0.13). This matches the earlier downstream-dilution reading. The `cap`
  arm shows the lowest final `norm3` spread, but also the lowest CE. The CE drop is the cap
  bounding the loss, not evidence of a fix.
- Neither the FFN gate nor the logit cap changes the outcome by step 600. The mode penalty
  moves the collapse token but does not remove it.

## Round 23 -- decoder arm: scaled embedding init

`decoder_arms.sh` now lists `decoder_embinit1500_su` (GPU 0, `T2T_DECODER_EMB_INIT=scaled`, 1500 steps) first, then base and lowlr.
Run only the new one: `ONLY_ARMS=decoder_embinit1500_su sbatch --gres=gpu:1 decoder_arms.sh`. Compare against `decoder_base1500_su`
(Round 22): CE should start near 20 rather than 100, and a pass needs five consecutive evals with gap above 0 and agreement below 0.8.
Two env assignments in one arm do not parse (`read` splits one field), so combining with the logit cap needs a wrapper change.

## Round 24 -- decoder job 4832231 (`decoder_embinit1500_su`)

Scaled embedding init fixes the scale: CE starts near 8 (was 100), val loss 6.6 to 4.6, no logit blow-up. It does not fix input dependence.
The state-use gap is 0.43 (agreement 0.42) at step 100, 0.001 at 200, then exactly 0 with agreement 1.0 from step 400 to 1500: the decoder learns the
marginal answer distribution and ignores the state. Unique fraction 0.005 from step 400 on; rewards 0.0 except 0.03 logi_glue at step 100.
So the earlier huge CE hid the real failure. The remaining problem is the decoder not reading the state, not the logit scale.

## Round 25 -- decoder arms with combined flags

`decoder_arms.sh`: an arm's env field may now hold several assignments joined by `+` (`A=1+B=2`); the empty-array expansion is guarded for older bash.
New arms, all 1500 steps with the scaled embedding init: `decoder_embinit_ffn1500_su` (FFN gate), `decoder_embinit_xs4_1500_su` and
`decoder_embinit_xs16_1500_su` (cross-attention output x4 and x16). `decoder_embinit1500_su` (already run) is the control. `--gres` is 4.
Run: `ONLY_ARMS=decoder_embinit_ffn1500_su,decoder_embinit_xs4_1500_su,decoder_embinit_xs16_1500_su sbatch --gres=gpu:3 decoder_arms.sh`
Pass: five consecutive evals with gap above 0 and argmax agreement below 0.8, with rewards above the majority-class prior on logi_glue and above 0 on the QA sources.

## Round 26 -- decoder job 4834596 (embinit + FFN gate / cross-attention x4 / x16, 1500 steps)

No arm passes; the longest run of evals with gap > 0 and agreement < 0.8 is 2 in all three (and in the embinit control).
- Same shape in every arm: the decoder reads the state for the first ~200 steps (gap 0.3 to 1.5, agreement 0.2 to 0.5, unique fraction up to 0.09), then the gap goes to
  about 0 with agreement 1.0 from step 300 to 500 on. CE settles at 7 to 10 and unique fraction at 0.005.
- Cross-attention gain (x4, x16) and the FFN gate change when the gap dies a little, not whether. FFN-gate arm had one CE spike (22 at step 400) and recovered.
- Rewards: trivia_qa and nq_open at most 0.02 everywhere; logi_glue 0.3 to 0.5 only at single-token evals (the majority-class prior).
- The state degrades over the same period: cross-source state similarity goes from -0.03 / 0.08 at step 100 to 0.37 to 0.62 by step 600 to 1000 (within-source 0.7). The
  decoder stops reading the state, and nothing keeps the state informative.
- Reading: the architecture flags do not fix it. The open question is whether the data gives a learnable conditional signal at all (QA answers cannot be predicted from a frozen
  encoder state; logi_glue needs reasoning). Needs a state-to-answer probe on the frozen encoder before more decoder arms.

## Round 27 -- is there any learnable input to first-answer-token signal? (`probe_state_signal.py`)

New script. For 400 stage-1 training rows per source (70/30 split, seed 0) it fits a softmax regression from (a) the frozen text encoder's mean-pooled memory and (b) a hashed
bag of words over the raw input to the first target token, on a closed label set (tokens seen at least 3 times in the training split; the rest share an 'other' class). The
majority baseline is computed in the same class space. (An earlier version compared against a raw-token majority and reported 0.88 for QA; that was the 'other' class, not signal. Fixed.)

| source | classes | 'other' share | majority | frozen encoder | bag of words |
|---|---|---|---|---|---|
| logi_glue | 8 | 0.07 | 0.342 | 0.425 | 0.358 |
| nq_open | 13 | 0.85 | 0.917 | 0.883 | 0.908 |
| trivia_qa | 13 | 0.84 | 0.883 | 0.858 | 0.883 |

Reading: for nq_open and trivia_qa, 84 to 85% of first tokens are rare, and no classifier beats the majority class: there is no first-token signal a decoder can learn from this
state, so a decoder that ignores the state on those sources is behaving correctly. logi_glue has a small signal (encoder 0.425 against 0.342; +8 points on 120 test rows, about 1.8
standard errors; one seed). So the only conditional gain available in this mix is a few points of logi_glue accuracy. The pass criterion (diverse output, state-use gap) applied to
the whole mix asks for something the data mostly cannot give. Decoder arms should be judged on logi_glue accuracy above the prior (about 0.34 here, 0.42 reachable), with the QA sources
excluded or replaced.

## Round 28 -- larger-sample probe job (`probe_state_signal.sh`)

`probe_state_signal.py` now averages `--splits` random 70/30 splits (mean +/- sd), takes `--device`, and reads its feature-cache path from `STATE_SIGNAL_CACHE`.
Same 400-row cache, 5 splits: logi_glue frozen encoder 0.450 +/- 0.044 against majority 0.373 (bag of words 0.415 +/- 0.043); nq_open 0.892 vs 0.920 and trivia_qa 0.850 vs 0.872
(both below majority). `probe_state_signal.sh` runs it on 1 GPU with up to 2000 rows per source and 10 splits, cache on scratch (home is over quota). Submit: `sbatch probe_state_signal.sh`.
Decision rule: if logi_glue stays above its majority baseline by more than 2 sd, redesign the decoder test around logi_glue accuracy; if not, the mix needs a source with a learnable mapping.
Not run on the cluster yet.

## Round 29 -- larger probe (4840086); logi_glue-only test

**Probe, 2000 rows per source, 10 splits (mean +/- sd; 600 test rows):**

| source | classes | 'other' share | majority | frozen encoder | bag of words |
|---|---|---|---|---|---|
| logi_glue | 16 | 0.05 | 0.380 | 0.467 +/- 0.019 | 0.467 +/- 0.012 |
| nq_open | 94 | 0.66 | 0.694 | 0.644 +/- 0.017 | 0.631 +/- 0.022 |
| trivia_qa | 80 | 0.62 | 0.649 | 0.578 +/- 0.020 | 0.595 +/- 0.020 |

logi_glue is +8.7 points over the majority baseline (about 4.5 sd), so the signal is real, and the decision rule from Round 28 applies. The bag of words gets the same 0.467, so the
signal is surface vocabulary that the frozen state already carries: a decoder can reach about 0.47 on logi_glue first-token accuracy, not more, from this state. The QA sources are below majority
(overfitting a closed label set): no first-token signal.

**Changes** (`text_to_text.py`, `collapse_fix_harness.py`):
- `first_token_accuracy(expert, states, rows, codec, device)`: greedy first-token accuracy, majority baseline over the same rows, and margin.
- At every eval the harness computes it, and the state-use gap, per source on up to 100 val rows per source: `[PER-SOURCE]` line and `per_source` in the JSONL.
- `[LOGI PASS SIGNAL]` prints when logi_glue accuracy is at least 5 points above its majority baseline for 5 consecutive evals.
- `HARNESS_LOGI_ONLY=1`: pool of logi_glue rows only (the QA rows reward the unconditional answer).
- Tests: `test_decoder_variants.py` 34 of 34 OK. A 2-step CPU smoke with the logi-only pool prints `[PER-SOURCE]` (val majority 0.44 on 50 rows, so very noisy at that size).

**Arms** (`decoder_arms.sh`, 3 GPUs, 1500 steps): `decoder_la_embinit_1500` (logi-only, scaled embedding init), `decoder_la_default_1500` (logi-only, default init),
`decoder_la_embinit_big_1500` (as the first, pool 20000). Read the `[PER-SOURCE]` lines: pass is margin of 0.05 or more over the majority for 5 consecutive evals. The reachable ceiling is about
0.47 on the whole set, and val majority on a small val set is noisy, so compare with the 0.38 training-set baseline too.

## Round 30 -- logi-only decoder job 4846508; gradient norm and clipping

**Results** (`decoder_la_embinit_1500`, `decoder_la_default_1500`, `decoder_la_embinit_big_1500`; logi_glue-only pool, 1500 steps; 100 val rows per eval for `[PER-SOURCE]`):
- No arm beats the majority baseline. Margin at or above 0.05: 0 of 15 evals in every arm; best margin 0.000 (accuracy equal to the majority).
- Accuracy flips between the majority (0.35 to 0.43) and exactly 0.0 from eval to eval. At the 0.0 evals the decoder's first token is EOS (`</s>`, id 3, empty output); at others it is
  `▁True` or `▁Fal`. Gold first tokens are `▁Fal` 0.379 and `▁True` 0.371, then four tokens near 0.04 each (3000 rows), so a correct majority predictor scores about 0.38 to 0.43.
- Training shows the same instability. Window-mean EOS probability at position 0 (`eos0`) in the embedding-init arm: 0.27, 0.21, 0.16, 0.28, 0.44, 0.14, 0.18, 0.60, 0.08 across steps 100 to 1500, while the gold first token is never EOS.
  The default-init arm drives `eos0` to 0.008 by step 1000 but its accuracy still never exceeds the majority; its CE is 15 to 48 throughout (the embedding-init problem of Round 23).
- State-use gap on logi_glue: 0.4 to 1.5 in the first 200 steps of the embedding-init arms, about 0 from step 400 on. A 20,000-row pool does not change this.
- Reading: the decoder cannot hold even the answer prior steadily. It oscillates between answers batch by batch, which points at optimization (learning rate, no gradient clipping, batch of 8) before
  it points at the data or the architecture. The earlier lowlr and flag arms were all run on the mixed pool, so none has been judged on logi_glue.

**Findings in the code**: `collapse_fix_harness.py` and `text_to_text.py` do no gradient clipping anywhere.

**Changes** (`collapse_fix_harness.py`):
- `HARNESS_GRAD_CLIP` (default 0 = off): clips the global gradient norm before each optimizer step.
- The gradient norm is always measured; the 50-step line prints `gnorm_win50` and `gnorm_max50`. With the default (`max_norm = inf`) gradients are not changed.
- Smoke: a 2-step CPU run with a temporary every-step-logging copy prints the new fields (first steps: gradient norm 162 and 176, unclipped); pyflakes finds no undefined names.

**Arms** (`decoder_arms.sh`, 4 GPUs, 1500 steps, logi-only pool, scaled embedding init): `decoder_lb_lr01_1500` (decoder lr x0.1), `decoder_lb_lr003_1500` (x0.03),
`decoder_lb_lr01_clip1_1500` (x0.1 and clip 1.0), `decoder_lb_clip1_1500` (clip 1.0 only). Pass: margin at least 0.05 over the majority for 5 consecutive evals. Submit: `sbatch decoder_arms.sh`.
Production `train_stage` is unchanged; if clipping or the lower rate wins, port it there with its own entry.

## Round 31 -- logi-only lr / clipping job 4851354 (4 arms, 1500 steps) and the schedule estimate

**Results** (logi_glue-only pool, scaled embedding init; 100 val rows per eval, so accuracy and the majority baseline each carry about +/-5 points of sampling noise per eval):
| arm | evals with margin >= 0.05 | best accuracy | state-use gap at step 1500 | notes |
|---|---|---|---|---|
| `lb_clip1` (clip 1.0) | 1 of 15 | 0.46 | 2.52 | pre-clip gradient norm mean 28 to 118, max 2464 at step 1500 |
| `lb_lr003` (decoder lr x0.03) | 2 of 13 (still running at last read) | 0.47 | 1.02 at step 1200 | |
| `lb_lr01` (decoder lr x0.1) | 1 of 15 | 0.48 | -0.03 | gradient norm mean 2336, max 24,200 at step 1500, accuracy 0.0 |
| `lb_lr01_clip1` | 1 of 15 | 0.48 | 1.74 | |

- **New:** the state-use gap stays positive through the end of training in three of the four arms (0.9 to 3.4 at most evals), where every earlier arm lost it by step 300 to 500. The decoder is now
  reading the state on logi_glue. Best accuracies (0.46 to 0.48) match the reachable ceiling from the probe (about 0.47).
- **Still failing:** no arm holds it. Accuracy swings between about 0.0 and 0.48 from eval to eval (for example 0.01 at steps 600 and 900 in `lb_lr01_clip1`), and no arm reaches 5 consecutive evals.
  The longest run of margin >= 0.05 is 1. `lb_lr01` ends with a gradient blow-up (mean norm 2336 at step 1500) and zero accuracy, so lr x0.1 without clipping is not stable.
- Gradient norms are large and heavy-tailed in every arm (typical 10 to 120, spikes to 2000 and above), so clipping at 1.0 is a large change in effective step; Adam tolerates it, but it is a lot of clipping.

**Schedule estimate** (measured, not guessed, where noted):
- Real stage-1 pace, from checkpoint timestamps in `bench/`: epoch 18 saved 2026-09-15 15:17, epoch 31 saved 2026-09-16 12:01, so 13 epochs in 20.7 h, about 1.6 h per epoch (1,374 steps per epoch per rank at 4.2 s each). Stage 1 is 50 epochs, so about 80 h of compute, about 2 submissions of 48 h. The measurement is from the earlier configuration and run size.
- Stage 2 has the same 50 epochs, but its row count and sequence lengths differ, and it has never been timed. Not estimable until its first epochs run.
- Encoder continuation (job 4851603): about 0.5 iterations per second, measured over 100 s (50 iterations; coarse). Remaining 69,550 iterations to 100,000 is about 39 h (range 39 to 58 h); the original 200,000 target is another 100,000 iterations, about 56 h.

## Round 32 -- final logi-only lr / clipping results; hedge decision

`lb_lr003` finished: 2 of 15 evals with margin >= 0.05, longest run 1, best accuracy 0.47, state-use gap 0.9 to 1.3 at the end. None of the four arms (`lb_clip1`, `lb_lr003`, `lb_lr01`, `lb_lr01_clip1`) passes.
Decision with the user: start stage 1 with the hedge (scaled embedding init, clip 1.0, per-source eval and watchdog) rather than waiting for a perfect decoder recipe; see `CHANGELOG_text_to_text.md`, Round 18.

## Round 33 -- screening hooks in the harness; the earlier decoder arms are void

**Finding that changes how the earlier rounds read**: the decoder leaked the target (CHANGELOG_TextOutput.md, Round 4). Rounds 15 to 32 of this file (every decoder arm, the state-use gap, first-token accuracy against the prior, the learning rate and clipping
arms) ran on the leaky decoder. Their results describe how that model behaved, not how a causal decoder behaves, and should not be used to choose a recipe. Two measurements stand regardless: the logi_glue probe (a property of the data) and the
logit-scale result (a property of the init).

**Changes** (`collapse_fix_harness.py`, for `screen_stage0.py`):
- `HARNESS_SAVE_DIR`, `HARNESS_SAVE_PREFIX` (default `t2t_stage0`): whenever the eval score improves, `t2t.save_checkpoint` writes into that directory (`t2t.WEIGHTS_DIR` is redirected, so `weights/` is never touched).
- `HARNESS_STOP_FILE`: if the file exists the run finishes its step and exits cleanly (reported as "stop file").
- Every eval record now has `score` (logi_glue first-token margin over the majority baseline, minus 1 when the state-use gap is not positive; null when there is no logi_glue row), `gnorm_win50` and `gnorm_max50`.
- `T2T_GRAD_CLIP` is accepted as an alias for `HARNESS_GRAD_CLIP`, so a screening candidate's flags are the same names stage 1 uses.

**Verified**: compiles, no undefined names (pyflakes). A 2-step real harness run with `HARNESS_SAVE_DIR` wrote the four components (best and latest) into that directory only, with a `[save]` line and a record containing `score`.
`gnorm_win50` / `gnorm_max50` are NaN in that record because no 50-step window had completed; the orchestrator treats a NaN window as "no data" (an infinite one is a kill). Real-candidate orchestration: `CHANGELOG_screen_stage0.md`.
**Gate arms** (`decoder_arms.sh`, Round 33): causal, leaky control, causal + clip 1.0; see `CHANGELOG_screen_stage0.md`.

## Round 34 -- gate job 4851790 (causal vs leaky decoder, logi-only, scaled init, 1500 steps)

**Results** (logi_glue first token; 100 validation rows per eval, so accuracy carries about +/-5 points of noise):
| arm | run time | val loss at 1500 | first-token CE, true state, at 1200 / 1500 | evals with margin >= 0.05 and gap > 0 |
|---|---|---|---|---|
| causal (default) | 86.7 min | 1.16 | 2.76 / 2.24 | 0 of 15 |
| leaky (`T2T_DECODER_CAUSAL=0`) | 174.6 min | 2.64 | 4.47 / 3.90 | 0 of 15 |
| causal + clip 1.0 | 114.3 min | 1.14 | 4.35 / 2.68 | 0 of 15 |

- **The gate, as I defined it, did not pass**: no arm kept a positive state-use gap after step 300, and no arm beat the majority baseline.
- **But the criterion was the wrong test for this stage.** The first-token prior entropy of logi_glue is 1.935 nats (510 distinct first tokens; the two dominant ones are about 0.37 and 0.38). No arm's first-token CE with the true state got below that: the best,
  the causal arm at step 1500, is 2.24 and was still falling (5.86 at step 900, 2.76 at 1200, 2.24 at 1500). The decoder had not yet learned the answer prior, so a margin over the majority class and a state-use gap are not reachable yet; "the gap is 0" there
  does not show that the decoder ignores a state that carries signal. The probe's ceiling (+8.7 accuracy points, so a small CE gain) is also below the noise of 100-row evals.
- **What does separate the arms**: the causal decoder trains 2x faster (per-position attention is cheaper than attention over K*S positions), reaches a lower validation loss (1.16 vs 2.64) and a first-token CE that keeps falling, while the leaky control stays at 3.9 to 4.5.
  This is consistent with the leak having corrupted training, but it is not proof that the decoder now uses the input.
- Replaying the screening kill rules on these three runs' real records: the collapse rule would have stopped the causal arm at step 500 and the leaky arm at 600, and the gradient-norm rule the clipped arm at 600 (pre-clip mean norm 1020). Candidates early in stage 0 look like
  these arms, so the stage-0 job as first written would have ended with no winner. Fixed in `CHANGELOG_screen_stage0.md`, Round 2.

**Correction made later the same day (the baseline).** The 1.935 nats above is the in-sample entropy over 20,000 rows, not what a state-independent model scores out of sample. The harness's first baseline (`unigram_prior_ce`, add-0.1 smoothing) gave 2.59 on the real
3,600/400 split, and the causal arm's 2.24 at step 1500 appeared to beat it while its shuffled-state CE was identical (so it was not using the state): the baseline was too weak, because add-0.1 over a 32,000-word vocabulary puts about 47% of the probability on unseen words.
With alpha chosen by leave-one-out on the training rows only, the fair out-of-sample baseline is **2.09 nats** (alpha 0.003 to 0.01 give 2.09 to 2.11). Against that, the causal arm at 1500 steps (2.24) is 0.14 nats above the prior and still falling, the clipped arm (2.68) 0.6 above,
the leaky arm (3.90) 1.8 above. So the original reading stands: no arm had yet learned the answer prior, let alone shown it uses the input. `unigram_prior_ce` now chooses alpha this way by default (`alpha=None`).

**Changes**: `first_token_accuracy` now also returns `ce` (mean cross-entropy of the gold first token); new `unigram_prior_ce(train_rows, eval_rows, codec)` (out-of-sample unigram baseline over the 32,000-word vocabulary, alpha by leave-one-out on the training rows); the harness logs `[prior]` once,
records `prior_ce` and uses `score = prior_ce - ce` (nats; 0 = learned the prior, positive = using the input); `HARNESS_PER_SOURCE_ROWS` (default 100) sets the per-eval sample.
**Verified**: `test_decoder_variants.py` 67 of 67 (prior CE against a hand calculation; rarer answers cost more; alpha chosen from training rows only and tighter than alpha 0.1 on concentrated data; the CE field against a computed value). Real split: train 3600, val 400, baseline 2.09 to 2.11.

## Operational notes picked up along the way

- `--time`/`--gres` in `collapse_fix_harness.sh` were changed to use
  `${VAR:-default}` overrides (matching `test_datasets.sh`'s existing
  convention) so a short diagnostic-only run can override
  `HARNESS_TARGET_STEPS`/`HARNESS_EVAL_EVERY`/`HARNESS_MAX_HOURS` from the
  `sbatch` command line without editing the script.

## Round 16 -- mode-mass and encoder-koleo window averages

**Why**: single-batch `encoder_koleo` is measured on 8 rows, so it is noisy. The mode arm's
late positive values (step 500 to 600) could not be read from one batch.

**Change**: over each 50-step window the harness now collects `mode_mass` and
`encoder_koleo` from every batch, and the 50-step line prints `mode_mass`, `mode_mass_win50` and
`encoder_koleo_win50`. Each log line therefore averages 50 batches, not one. The windows
reset at each print, as the CE window already does.

**Verified**: `py_compile` passes. pyflakes reports no undefined names. Note that the 2-step
smoke run never reaches the 50-step print, so this line is exercised only by a real run.

## Round 17 -- decoder arms: 10x mode penalty, lower decoder learning rate

**Change**:
- `T2T_DECODER_LR_SCALE` (default 1.0). The harness builds its AdamW with
  `t2t.decoder_lr_param_groups`, so only the decoder's rate changes. The `[variant]` line logs the
  decoder and the rest rates.
- `decoder_arms.sh` now has six arms, one GPU each (`--gres=gpu:6`): the four from Round 15, plus
  `decoder_mode10` (`T2T_MODE_MASS_COEF=10.0`) and `decoder_lowlr` (`T2T_DECODER_LR_SCALE=0.1`).
- `ONLY_ARMS` (optional, env through `sbatch --export`) runs a subset. The harness is deterministic,
  and the four earlier arms already have results, so only the two new ones need a run:
  `sbatch --export=ALL,ONLY_ARMS=decoder_mode10,decoder_lowlr decoder_arms.sh`
- The preflight also checks for `T2T_DECODER_LR_SCALE`.

**Verified**: a 2-step CPU smoke run with both new switches on (`T2T_DECODER_LR_SCALE=0.1`,
`T2T_MODE_MASS_COEF=10.0`) completes: both variant lines print and the run finishes. The 50-step
print with the new window fields is still only exercised by a real run. The `ONLY_ARMS` matching
logic was checked on a sample list.

**Read these arms against** the Round 15 table: a result that moves `unique_pred_fraction` off
0.005, and holds past step 300, is the signal. A transient spike does not count, as with the mode
arm at step 200.

## Round 18 -- decoder jobs 4831312: mode10 result; lowlr did not run

**mode10** (`T2T_MODE_MASS_COEF=10.0`, 600 steps, 54 min): no escape. `unique_pred_fraction`
stays at 0.005 to 0.010 at every eval. Its step-600 spreads are close to zero: `xattn` 0.003,
`ffn_in` 0.0002, `norm3` 0.0, `text_out` 0.0 (round 15's base arm was 0.13 at `norm3`). The
decoder has stopped responding to the state. The windowed encoder koleo (the new Round 16 fields)
is the key signal: `encoder_koleo_win50` is about 0.02 before step 150, 0.60 at step 200,
1.31 at 250 to 300, 1.85 to 2.35 at 400 to 500, and 1.11 at 600. Window averages over 50 batches,
so this is not batch noise. The encoder states are collapsing. The mode penalty swings from
0.13 to 7.6, and at 10x it contributes up to about 76 to the loss.

**Decision**: the 10x coefficient is harmful. Do not pursue larger mode-penalty coefficients.
Keep 1.0 as the strongest arm to report, or drop the term.

**lowlr did not run**. `decoder_arms.sh` launched only `decoder_mode10`. The cause is that
`sbatch --export=ALL,ONLY_ARMS=decoder_mode10,decoder_lowlr` splits `--export` on commas, so
`ONLY_ARMS` became `decoder_mode10` alone. The fix is to set the variable in the environment:
`ONLY_ARMS=decoder_mode10,decoder_lowlr sbatch decoder_arms.sh`. The summary line also said "All
four arms finished" regardless of how many ran. It now counts the arms launched.

## Round 19 -- decoder job 4831400 (base, mode 1.0, lowlr)

**Results** (600 steps each; `ONLY_ARMS` worked this time):
- **base**: no escape. The windowed encoder koleo goes negative from step 350 (about -0.18 to -0.22).
  The CE falls to 13 by step 550 even though the output is still one token, so CE alone does not
  show collapse.
- **mode 1.0**: no escape. The windowed encoder koleo rises to 1.06 at step 550, against -0.22 for
  base. The penalty is part of the late encoder drift even at its default strength, so it should be
  dropped from future arms.
- **lowlr** (decoder learning rate x0.1): the only arm with a real signal. `unique_pred_fraction`
  is 0.145 at step 100 and 0.120 at step 500, against the 0.005 floor. Its step-600 `norm3` spread
  is 0.28, against 0.13 for base, so the decoder keeps more of the state. The windowed encoder koleo
  stays near zero (0.03 to 0.08) throughout. Slowing the decoder keeps the encoder from drifting. It
  is not a pass: the criterion needs five consecutive checkpoints above 0.02, and only the two
  above were. At step 600 the output is 87% EOS, which is a new failure mode to watch.

**Decision for the next decoder run**: keep `T2T_DECODER_LR_SCALE` as the main candidate. Test a
longer run (1,500 steps) and a second scale (0.03). Drop the mode penalty from future arms. Keep
the flag off by default.

## Round 20 -- decoder arms: 1500 steps, mode penalty dropped

**Changes** (`decoder_arms.sh`):
- Each arm may set its own step count (fourth field, default 600). The env var
  `HARNESS_TARGET_STEPS` is set per arm.
- Arms: `decoder_base1500` (control), `decoder_lowlr1500` (`T2T_DECODER_LR_SCALE=0.1`),
  `decoder_lowlr03_1500` (`T2T_DECODER_LR_SCALE=0.03`). All 1500 steps, one GPU each.
- The mode-penalty arms are removed from the list. The flag stays in the code, default off.
- `--gres` is now 3 GPUs. The earlier arm tags are not reused, so the 1500-step results do
  not append to the 600-step JSONL files.

**Submit**:
```
ONLY_ARMS=decoder_base1500,decoder_lowlr1500,decoder_lowlr03_1500 sbatch decoder_arms.sh
```
Set `ONLY_ARMS` in the environment, not inside `--export` (commas).

**Read these against**: `decoder_base1500` at 1500 steps, and the 600-step lowlr result from job
4831400. Pass: `unique_pred_fraction` above 0.02 for five consecutive evals, with no EOS fraction
above about 0.5 (the lowlr arm reached 87% EOS at step 600). Watch the windowed encoder koleo as
well.

**Verified**: `bash -n` and the per-arm parsing (`read -r tag gpu extra steps`) on the new lines.
Not yet run on the cluster.

## Round 21 -- decoder job 4831557 (1500 steps): no input-dependence; new metric

**Results** (`decoder_base1500`, `decoder_lowlr1500` at x0.1, `decoder_lowlr03_1500` at x0.03):
- the first 600 steps of `decoder_base1500` match the 600-step base arm exactly (determinism again);
- `decoder_lowlr1500` fired the harness PASS SIGNAL once (steps 700 to 1100, all above 0.02) and then
  collapsed again to a single token (21840, 100 of 100 rows) for steps 1200 to 1500;
- `decoder_lowlr03_1500` reached 0.125 at step 1000 and 0.115 at 1300, with no five-in-a-row run;
- `decoder_base1500` reached 0.05 at step 1000 and 0.04 at step 1400, with no five-in-a-row run;
- per-source rewards: trivia_qa and nq_open are 0.0 at every eval of every arm; logi_glue is nonzero
  only where the output is one token at 100% (for example 0.459 at base step 900, top token `True`),
  which is the majority-class prior, not input-dependence. The diverse outputs in the lowlr arms all
  scored 0.0.
- the windowed encoder koleo stays near zero for the lowlr arms, as in Round 19.

**Retraction**: Round 19 called lowlr "the only real signal" and chose it as the main candidate. The
1500-step runs do not support that. The lowlr arms have a higher mean unique fraction after step 700
(0.041 against 0.019), but the diversity is wrong output, and it does not hold.

**The pass criterion is too weak.** `unique_pred_fraction` above 0.02 counts diverse-but-wrong output as
success and does not ask whether the output follows the input.

**Change** (`text_to_text.py`, `collapse_fix_harness.py`): `state_use_gap(expert, states, rows, codec,
device)`. For each validation row it computes the first-token cross-entropy of the gold token with the
row's own state and with another row's state (cyclic shift by half the list), and reports `ce_true`,
`ce_shuf`, `gap` and `argmax_agree`. If the decoder follows the input, the shuffled state is worse
(gap above 0). If it ignores the input, both are the same (gap about 0, agreement 1.0). The harness
prints `[STATE-USE]` at each eval and stores `state_use` in the JSONL.

**Verified** (`test_decoder_variants.py`, 25 of 25 OK): exactly zero gap and agreement 1.0 for an expert
whose cross-attention output is zeroed; nonzero gap for an expert that uses the state; zero gap with
identical states; NaN for fewer than two rows.

**Wrapper**: `decoder_arms.sh` now runs `decoder_base1500_su` and `decoder_lowlr1500_su` (2 GPUs, 1500 steps). The `_su` tags are new, because the harness appends to its JSONL by tag and the older runs have no `state_use` field. Submit with `sbatch decoder_arms.sh`.

**Next decoder criterion**: five consecutive evals with `gap` above 0 and `argmax_agree` below 0.8, on top
of the existing diversity check. Re-evaluate the base and lowlr arms with it before choosing any arm.

## Round 22 -- decoder job 4832068 (state-use metric, 1500 steps)

- `base1500_su` uses the state intermittently. Gap (shuffled minus true first-token CE) is about 0 until step 500, then 1.1 (600), 3.0 (800),
  11.5 (1000), -0.08 (1200, one-token collapse), 6.9 (1400), 5.6 (1500), with argmax agreement 0.5 to 0.6 when it does. Evals with
  gap > 0 and agreement < 0.8: 700, 800, 1000, 1100, 1300, 1400, 1500. The longest run of consecutive evals is 3, so no pass.
- `lowlr1500_su` has smaller gaps (0.2 to 1.5), a higher CE (50 to 100) and collapses to one token from step 1200 (agreement 1.0). It is
  not better than base on this metric. The lowlr hypothesis is closed.
- CE is 35 to 100 nats against 10.4 for a uniform guess in every arm and eval, so the decoder is confidently wrong even when it uses the state.

## Status as of this writing

Rounds 1-6 all ran on the cluster and produced real results. Round 6's
`pool_koleo_loss` regressed (`slurm-4829741`), and the A/B in Round 9
confirmed it is the cause, so the term stays disabled (Round 7). Round 7's
`cm_memory`/`cm_state` diagnostics have now run in the A/B (`slurm-4829831`/
`slurm-4829832`), and their values are in the logs. Round 8's seeding,
per-run results file, and A/B override are in use. Round 9's blank-penalty
fix (PAD/BOS/EOS) and `pos0` diagnostic are implemented, verified locally,
and not yet run on the cluster. Next run: 1000 steps with the recommended
3.5-hour budget, reading `pos0_top` to decide whether the penalty fix is the
right lever.

Round 10 (`slurm-4829926` review) is done: the EOS-start output is confirmed,
PAD/BOS mass is zero at trained checkpoints, and the dominant failure is a
constant first content token that ignores state. Step 300 collapsed with the
widened penalty but not with EOS-only (one seed, so not yet causal). The
`HARNESS_BLANK_IDS=eos|all` switch and windowed logging are in place, and the
controlled `eos`-vs-`all` A/B is recommended. Not yet run.

## Round 35 -- refine-round hooks: warm start, pinned validation size, best-only saves

For the second stage-0 round (`CHANGELOG_screen_stage0.md` Round 7). All three are off unless their environment variable is set.
- `HARNESS_INIT_PREFIX=<prefix>`: `build_model` warm-starts `combine`, `router` and `expert_registry` (which holds `text_output`) from `<prefix>_*_best_*` in the project's `weights/`; before this the harness always passed a throwaway prefix and trained from a fresh model.
  `require_init_weights(prefix)` raises first if any of the three is missing, because `build_model` would otherwise print "no checkpoint found" and train from scratch while the job still exits 0. Note that `build_model` also deletes a checkpoint it cannot read, so the launcher points this at a copy (`t2t_s0init_*`), not at the promoted set.
  `weights/` must stay the real directory when `build_model` runs: it also finds the frozen text encoder there (the save redirect to `HARNESS_SAVE_DIR` happens only after the model is built).
- `HARNESS_VAL_ROWS=<n>`: validation size for the logi-only pool (default a tenth of the pool). The pool is a seed-0 shuffle with the validation rows at its front, so pinning `n` keeps them identical to an earlier round whatever the pool size, and out of the training rows.
  Without it, growing the pool from 4,000 to 48,400 would have made the validation set the first 4,840 rows, which include the 3,600 rows the round-1 winner trained on.
- `HARNESS_SAVE_BEST_ONLY=1`: passes `write_latest=False` to `save_checkpoint` (`CHANGELOG_text_to_text.md` Round 20).
Verified: `test_screen_stage0.py::TestHarnessInitCheck` (subprocess: refuses with no files, passes once the three exist). Local CPU smoke test: see `CHANGELOG_screen_stage0.md` Round 7.

## Round 36 -- refuse to screen on a partial logi_glue load

**Found in the refine round's log (job 4858787)**: `t2t.load_logi_glue` catches the exception of any sub-dataset it cannot fetch, prints `[data] SKIP logi_glue config '<name>' (...)` and carries on. With 60 candidates fetching at launch, 15 loaded 102,899 rows instead of 120,899 (`logicNLI`, 18,000 rows, missing). The pool is a seed-0 shuffle of what loaded, so those candidates trained on a different pool, validated on different rows and measured against a different
answer prior (1.723 against 2.037 nats); their scores could not be compared with the other 45. Round 1 (job 4852431) had the same fault in two of 24 candidates (`c04` 31,027 rows, `c01` 51,085). The log said so (the SKIP lines), but nothing stopped the run or flagged the scores.
**Change** (`collapse_fix_harness.py`): `load_logi_rows(cfg)` replaces both direct calls of the loader. It retries a short load (`HARNESS_DATA_RETRIES`, default 3, `HARNESS_DATA_RETRY_SLEEP`, default 30 s) and raises `RuntimeError` when fewer than `HARNESS_EXPECT_LOGI_ROWS` (default 120,899) rows load, unless `HARNESS_ALLOW_PARTIAL_DATA=1`. The orchestrator records a refused candidate as crashed, so it is visible instead of silently mis-scored.
`t2t.load_logi_glue` itself is unchanged (the production dataset builder uses it once; `train.csv` was checked and holds all 120,899 rows: 114,855 train and 6,044 validation).
**Verified** (`test_screen_stage0.py::TestHarnessPartialDataGuard`, stubbed loader in a subprocess): three attempts and a refusal naming "3 of 5"; a retry that recovers is accepted after two attempts; a full load takes one; the override accepts a short pool.
**Not verified**: a cluster run. Note that a transient Hugging Face outage at launch would now crash that candidate instead of mis-scoring it; the fix for the cause (a thundering herd on the Hub, and a missing local cache of `logicNLI`) is to stagger the launches or to build the pool once per node, not done.
