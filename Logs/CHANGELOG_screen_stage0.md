# Changelog: screen_stage0.py / screen_stage0.sh (text_to_text stage 0)

## Round 1 -- parallel screening with automatic elimination

**Why**: stage 1 costs about 80 GPU-hours, and the decoder recipe was unsettled. Stage 0 trades a small, cheap, logi_glue-only run for an early answer: many configurations in parallel, bad ones stopped as soon as the
evidence says so, the best survivor's weights and configuration handed to stage 1. It is the Optuna idea spread across training stages: successive halving over short runs.

**Design**:
- Candidate runner: `collapse_fix_harness.py` (single GPU, deterministic, per-eval JSONL). New there: `HARNESS_SAVE_DIR` / `HARNESS_SAVE_PREFIX` (saves weights into the candidate's own directory whenever its score improves, never into
  `weights/`), `HARNESS_STOP_FILE` (clean exit), per-eval `score`, `gnorm_win50`, `gnorm_max50`, `T2T_GRAD_CLIP`.
- Search space (`OVERRIDE_SPACE`, `ENV_SPACE` in `screen_stage0.py`), seeded: `T2T_OVERRIDES` keys (learning rate, weight decay, warm-up, label smoothing, batch size, ponder / diversity / blank / scheduled-sampling / entropy coefficients) and
  architecture/training flags (recursion steps 1, 2, 4, 6; embedding init; decoder lr scale; grad clip; dropout; ACT epsilon; FFN gate; cross-attention gain; logit cap). Six anchors always run (defaults; scaled init; with clipping; with lr scale;
  recursion 1; recursion 2), then random draws. Every override key is checked against the real `HYPERPARAMS` in a test, so a typo cannot hide.
- Sharding: one orchestrator process per node (`srun --ntasks-per-node=1`), 12 candidates each on 6 GPUs (second wave queued); nodes never communicate. `select` runs once afterwards.
- Elimination, evaluated every `--poll` seconds from each candidate's JSONL: hard kill on a non-finite metric, a mean gradient norm above 1000, or three consecutive evals with `unique_pred_fraction` under 0.03 and a state-use gap of at most 0.05;
  asynchronous successive halving at rungs 600 and 1000 (top half of the scores recorded so far at that rung survives; a candidate alone at a rung survives). Disqualified candidates (hard kill, crash) are removed from the rung tables so they
  do not set the bar. Score = mean of the last three per-eval scores; per-eval score = logi_glue first-token margin over the majority baseline, minus 1 whenever the state-use gap is not positive.
- Winner: best completed candidate by score (ties: last state-use gap), required to reach `--min-margin` (0.02), otherwise no winner is promoted and nothing is marked. Promotion copies the `t2t_stage0_*_best_*` files into `weights/` through `.partial`,
  size check and byte comparison, refuses to overwrite existing stage-0 weights without `--overwrite`, writes `stage0_winner.json` (candidate id, score, gap, `config_env`, `overrides`), and marks `screen` complete in `text_to_text_progress.json`.
- Stage 1 (`run_stages` in `text_to_text.py`): waits for `screen` unless `T2T_SKIP_SCREEN=1`; applies the winner's `config_env` and `overrides` for stages 1 and 2 (`apply_stage0_winner`; `T2T_IGNORE_STAGE0_CONFIG=1` skips it); warm-starts stage 1
  from `t2t_stage0` through the existing `fallback_prefix` mechanism. Stage 2 still warm-starts from stage 1.
- Sizing (the user's choice): 24 candidates, 2 nodes x 6 GPUs. A candidate is capped at 1500 steps on a 4000-row logi_glue pool (earlier arms took 90 to 145 minutes for that), so two waves per node should take about 5 to 6 hours before halving.

**Verified** (`test_screen_stage0.py`, 28 tests, `~/t2tenv/bin/python test_screen_stage0.py`):
- decision functions: healthy run kept; NaN, gradient blow-up and a full window of collapse killed; low unique output while still using the state is not collapse; score window; halving; sampling is deterministic, anchors first, every key valid;
- the orchestrator against a fake runner with scripted results: collapse, NaN, blow-up, crash and slow-bad candidates are stopped or recorded for the right reason, a mediocre candidate is halved (top half survives), the good candidate completes,
  concurrency is bounded by the slots, state is persisted; `select` picks the best, promotes four files with no `.partial` left over, writes the winner file and marks progress; it refuses to promote anything when no candidate clears the bar;
  promotion refuses to overwrite without the flag; progress marking is idempotent;
- stage-1 integration with stubs: stage 1 stops until `screen` completes, warm-starts from `t2t_stage0` afterwards, `T2T_SKIP_SCREEN=1` runs it from scratch, stage 2 is unchanged.
- A bug found while testing and fixed: a candidate killed for NaN or blow-up still left its score in the rung table, which made a healthy candidate look worse and get halved. Disqualified candidates are now removed.

**Not verified**: `srun` with two nodes and per-candidate `CUDA_VISIBLE_DEVICES` on the real cluster; full-length runs; wall-clock per candidate with the per-position BAR; that any candidate actually beats the majority baseline.

## Round 1 addendum -- end-to-end check with real harness candidates (local CPU)

Two real candidates (`c00` defaults, `c01` scaled embedding init) were run by `screen_stage0.py run` on a 200-row logi_glue-only pool, 4 steps, eval every 2, into a temporary run directory (no cluster, no project paths):
- both completed; each saved `t2t_stage0_{combine,router,expert_registry,text_output}_{best,latest}_*` into its own directory; nothing was written to `weights/`;
- `select` (temporary weights / winner / progress paths, `--min-margin -5` because 4 untrained steps score about -0.4 to -1.4) chose `c00` (score -0.44, state-use gap +0.35) over `c01` (score -1.44, gap not positive): the gap rule decided it as designed;
  4 files promoted, no `.partial` left, winner file and progress marker written;
- `build_model(checkpoint_prefix="t2t_stage1", fallback_prefix="t2t_stage0")` pointed at the promoted directory printed "warm-started combine / router / expert_registry from t2t_stage0_..." and the loaded text_output tensors were
  bit-identical to the promoted file (42 tensors, strict load). The promoted files are therefore exactly what stage 1 starts from.
Still untested: multi-node `srun`, GPU pinning, full-length candidates, and any quality claim (4 untrained steps prove the plumbing, not the recipe).

## Gate before the 2-node job (`decoder_arms.sh`, 3 GPUs, 1500 steps, logi-only, scaled embedding init)
`decoder_cz_causal_1500` (causal decoder, the new default), `decoder_cz_leaky_1500` (`T2T_DECODER_CAUSAL=0`, the control), `decoder_cz_causal_clip_1500` (causal + clip 1.0).
Submit: `sbatch decoder_arms.sh`. Read `[PER-SOURCE]` and `[STATE-USE]`. It also measures the speed and memory of the per-position BAR at full size. Pass for the gate: the causal arm keeps a positive state-use gap and reaches a
first-token margin of at least 0.05 over the majority baseline for several evals while the leaky control does not. If the causal fix alone passes, stage 0 becomes a smaller confirmation run (fewer candidates); if neither passes, stage 0 is the search.

## Round 2 -- redesign after the gate job (4851790): the first rules would have found no winner

**Problem found in review** (before the 2-node job was submitted): replaying the Round-1 rules on the gate job's real records, the collapse kill (3 evals with under 3% unique output and a state-use gap of at most 0.05) stopped the causal arm at step 500 and the leaky arm at
600, and the gradient-norm kill (1000) stopped the clipped arm at 600, reading a pre-clip norm that clipping makes harmless. Those runs were still learning the answer prior (first-token CE falling toward 1.935 nats). Early candidates look like them, so almost every candidate would have
been killed and `select` would have reported no winner. The accuracy score was also unusable: at 100 rows it has about +/-5 points of noise against a ceiling of +8.7. Both came from setting thresholds before having seen what these runs look like at this stage.

**Changes** (`screen_stage0.py`, `collapse_fix_harness.py`, `text_to_text.py`, `screen_stage0.sh`):
- No collapse kill by default (`--collapse-window N` restores it). A decoder stuck on one token scores badly anyway: its first-token CE stays far above the prior.
- The gradient-norm kill is 5000 (was 1000) and is not applied to candidates that clip (`is_clipped`); an infinite norm still kills.
- Score = first-token CE gain over the answer prior, `prior_ce - ce` in nats, averaged over the last 3 evals. Continuous, so it separates candidates long before 0/1 accuracy can; 200 validation rows per eval (`--per-source-rows`).
- The winner bar is `--min-score` (default -1.5, within 1.5 nats of the prior: a sane, stable decoder to warm-start stage 1, not a finished one); it replaces `--min-margin`. At least the top half survives every halving rung, so only crashes and non-finite runs can leave nobody.
- Longer runs: rungs 500 / 1000 / 2000 / 3000, halving at 1000 and 2000 (the gate showed 1500 steps is too short to reach the prior). At about 3.5 s/step for the causal decoder, a full candidate is about 3 hours; halving cuts that to roughly 4 to 5 hours per node.

**Verified** (`test_screen_stage0.py`, 32 of 32): collapse rule off by default and correct when enabled; clipped candidates survive a norm spike and an infinite norm still kills; a replay of records shaped like the gate arms (one token, no state use, a norm of 1020 at step 600) is never killed;
the fake-runner orchestrator tests under the new rules; `--min-score` blocks promotion when the best candidate is too weak.
**Not verified**: the stage-0 job itself on the cluster; whether any candidate reaches the prior within 3000 steps (the causal arm was at 2.24 vs 1.935 at 1500 and falling).

## Round 2 correction -- the baseline the score uses
`score = prior_ce - ce`, where `prior_ce` is the out-of-sample unigram first-token CE with alpha chosen by leave-one-out on the training rows (about 2.09 nats on the real 4000-row split; the first version used alpha 0.1 and read 2.59, which let a decoder
that ignored its input look like it beat the prior). Reference points from the gate arms at step 1500, as scores: causal -0.14, clipped -0.6, leaky -1.8. So the `--min-score -1.5` bar admits the causal and clipped arms and rejects the leaky one.
Run `python screen_stage0.py list` to preview candidates; stage 0 prints `[prior]` for each candidate.

## Round 3 -- scaling to more nodes

The user can realistically request 5 nodes. The orchestrator already shards by node (`--shard $SLURM_PROCID --n-shards $SLURM_NNODES`, round robin over the candidate list rebuilt from `(n, seed)` on every shard), so the only fixed number was the default candidate count.
`screen_stage0.sh` now defaults `N_CANDIDATES` to 12 per node (`24` on 2 nodes as before, `60` on 5); `sbatch --nodes=5 screen_stage0.sh` is the whole change. Halving is per shard (each shard ranks its own 12 candidates), and `select` merges every shard's state, so more nodes give more
independent halving pools and a wider search, not a different algorithm.
**Verified**: sharding 60 candidates over 5 shards gives 12 each, disjoint and complete; the candidate list is deterministic in `(n, seed)`; `test_screen_stage0.py` 34 of 34. **Not verified**: a 5-node `srun` on the cluster (a 2-node run, job 4852431, launched both shards and started six candidates on each node's six slots).

## Round 4 -- operational finding: barn disk quota hit during job 4852431 (no code change yet)

**What happened**: from about 17:49 on 2026-10-13 writes to barn failed with `OSError: [Errno 122] Disk quota exceeded`. Checkpoint writes surfaced as `inline_container.cc:337 unexpected pos X vs Y` (X - Y of 112 to 172 bytes), failing at the same
byte offset on every retry of a candidate; the 4851603 encoder run died of the same error at about iteration 46000. By 18:57, 13 candidate logs showed failed saves. `save_checkpoint` swallows a failed save, so training continued, but:
- Only `c04`, `c05`, `c08`, `c10` had any checkpoint on disk, all from the first save (step 100 or 200); every later save failed. `c08` completed at step 3000 with score +0.57 (best logged +0.86 at step 1100) but its weights on disk are the step-100 set
  (valLoss tag 3.9233 = 1 - (-2.9233); the tag is `1 - score`).
- `c09` and `c16` crashed when the results-file append hit the quota (`f.write(json.dumps(result))`, `collapse_fix_harness.py` line 473); `c02` crashed at its first eval with an empty traceback. None of the three was ever scored (`c02` is the "scaled init + clip 1.0" anchor).
- The results files themselves are intact: all 19 files parse with no truncated rows (checked 19:58), so the rung decisions and scores are valid.

**Why it was bound to happen**: each saving candidate keeps a best and a latest set, about 4 GB (the `latest` expert-registry file carries about 2 GB of optimizer state). 24 candidates is up to about 96 GB, on a barn quota that was already close to full
(`runs/` alone was 24 GB with old arms).

**Done**: 16.2 GB of stale weights removed (`CLEANUP_LOG.md`), including the killed candidates `c04` and `c10`. No code changed.

**Open, needs a decision**:
1. `promote` has no staleness check. If `c08` wins, `select` (run automatically at the end of the job) promotes the step-100 set into `weights/` and marks `screen` complete, which opens the stage-1 gate on junk. A guard comparing the `best` file's valLoss tag with `1 - best score`
   would refuse it. A cheaper stop-gap is to move or delete `weights/c08`, which makes `promote` raise `FileNotFoundError` before anything is marked.
2. The winner's weights have to be regenerated: rerun its exact config (`config_env` and `overrides` from the state file / `[screen] started` line) on one GPU with the save directory pointed at a location with space. The harness is deterministic, so this reproduces the trajectory.
3. Future screening runs should point `HARNESS_SAVE_DIR` at scratch, or save only the `best` set, and the harness should not let a failed results append crash a candidate.

## Round 5 -- a killed candidate's checkpoints are deleted

**Why**: Round 4. Each candidate keeps up to about 4 GB of checkpoints under the shared quota, and only a completed candidate can ever be promoted, so the files of a candidate that has been killed (hard kill or halved) are dead weight.

**Change** (`screen_stage0.py`):
- New `delete_candidate_weights(run_dir, cid)`: deletes every regular file named `t2t_stage0_*` in `<run_dir>/weights/<cid>` (this includes a half-written temp file from a save that was cut off) and returns `(files, bytes)`. It leaves the directory, subdirectories, symlinked entries and any
  other file alone. The directory may itself be a symlink to scratch; the link stays and the files behind it go.
- `kill()` calls it right after `stop_process()` has waited for the process to exit (SIGTERM, then SIGKILL after 10 s, then `wait`), so nothing is still writing. Applies to every kill: hard kills and halving. It records `weights_deleted` in the candidate's state and prints
  `[screen] shard N: deleted K checkpoint file(s) of cXX (M MB)`.
- `--keep-killed-weights` turns it off. Crashed candidates are not touched (their partial files stay; say if they should go too). Completed candidates are never touched.
- `STAGE0_PREFIX` constant replaces the literal `"t2t_stage0"` in `build_env`.

**Verified** (`test_screen_stage0.py`, 40 of 40; 6 new): a nan-killed and a blow-up-killed candidate lose all four checkpoint files while a non-checkpoint file in the same directory stays; a completed candidate keeps its four and a crashed one keeps its four; a halved candidate is cleaned up; the flag keeps them;
a symlinked weights directory keeps its link and loses the files behind it; the function skips non-prefixed files, subdirectories and symlinks, removes `.tmp` and `.partial` leftovers, is idempotent, and does nothing for a missing directory. The fake runner now writes its checkpoints at the first eval so a killed candidate really has files.

**Not in effect for job 4852431**: its two orchestrator processes loaded the old code at 17:40, so its kills still leave files. At 20:05 no killed candidate held any (`c04` and `c10` were deleted by hand, the rest never saved), so there is nothing to sweep. The change applies to the next submission.

## Round 6 -- `select` skips candidates whose saved weights are stale

**Why**: Round 4. After the quota outage, `c08` (the best completed candidate, +0.57) had only its step-100 checkpoint on disk. `select` runs by itself when the job ends, ranked by score alone, and would have copied that set into `weights/` and marked `screen` complete.

**How staleness is detected**: the harness saves `best` whenever a per-eval score improves and passes `val_loss = 1 - score`, so the file name carries `valLoss<1 - score>`. A set is **fresh** when all four components (`combine`, `router`, `expert_registry`, `text_output`) are present, share one tag, and that tag equals `1 - max(per-eval score in the candidate's results)`
within 1e-3. A failed later save leaves an older, lower-scoring tag on disk, which shows up as the mismatch.

**Changes** (`screen_stage0.py`):
- `ranked_candidates(run_dir)` (every completed candidate, best first; `pick_winner` is now its first element, same result as before), `weights_freshness(run_dir, cid)` returning `(ok, reason)`.
- `run_select` walks the ranking from the top, stops at the bar (`--min-score`), prints `[screen] SKIPPING cXX (score ...): <reason>` for each stale one, and promotes the first fresh candidate. If every candidate above the bar is stale or incomplete it prints `NO WINNER`, writes nothing, marks nothing, and returns 4 (3 is still "nothing clears the bar").
- `promote` itself is unchanged.

**Verified** (`test_screen_stage0.py`, 43 of 43; 3 new): fresh vs stale vs incomplete (a missing component) vs absent directory; a stale first and second choice are skipped and the third is promoted, and with the best candidate's set made fresh again it is chosen; all stale gives return code 4 with no winner file, no progress mark and nothing copied.
On the live job's real data (read-only, 22:28): `c08` STALE (saved score -2.923, best eval +0.856), `c05` fresh (-0.389), `c14`, `c15`, `c17`, `c18`, `c19`, `c20` to `c23` fresh. Had `select` run then it would have skipped `c08` and promoted `c05` (-0.88, above the -1.5 bar but weak); `c15` (+0.54) and `c18` (+0.69) were still running and are expected to outrank it.
**This applies to job 4852431**: `select` is a fresh `python screen_stage0.py select` at the end of `screen_stage0.sh`, so it loads this file, not the one its orchestrators loaded.
**Not verified**: a real `select` on the cluster.

**What the symlink redirect achieved** (22:27): seven candidates (`c14`, `c15`, `c17`, `c18`, `c19`, `c21`, `c23`, about 28.7 GB) wrote their checkpoints to `scratch/stage0_4852431_weights/`, and for each the tag on disk equals its last logged `[save]` score, so their saves succeeded. Their earlier failed saves (2 to 4 per candidate) all predate the redirect.
Through the Mac mount a symlinked directory looks like a real one (the mount follows links), so `du` over `runs/` counts those 28.7 GB as barn usage; they are on scratch.

## Round 7 -- refine round: 60 candidates around the round-1 winner, all warm-started from its weights

**Why**: round 1 (job 4852431) picked `c18` (score +0.45; shuffling its state costs 3.1 nats, so it uses the input; first-token accuracy 0.41 against a 0.435 majority baseline, so it does not yet convert that into answers). Its score peaked at +0.85 at step 1100 and settled near +0.45: a 4,000-row pool trained for 12 passes. The plan is a second screening round with 5 nodes in which
every candidate starts from `c18`'s weights, and whose winner is what stage 1 warm-starts from.

**Design** (`screen_stage0_refine.sh` is the launcher; everything new is opt-in, so round-1 style runs are unchanged):
- **Candidates** (`screen_stage0.py --around stage0_winner.json`, `sample_around`): `c00` is the winner's own config (the control); then 21 one-factor changes (learning rate x0.5 and x2, decoder lr scale, gradient clip, dropout, label smoothing, weight decay, batch size, scheduled sampling, recursion depth 2 and 4, ponder cost, entropy, blank-penalty end, warm-up);
  then random candidates that change two to four settings at once, always to a value different from the base, the learning rate by a log-uniform factor of 0.4 to 2.5. 60 unique candidates, 12 per shard. The FFN gate and embedding init are never changed: the gate is an extra parameter, so flipping it changes the tensor set (checked by building the expert under each flag and comparing
  names and shapes; recursion depth, cross-attention gain, logit cap, dropout and ACT epsilon leave the tensors alone).
- **Warm start** (`--init-prefix t2t_s0init`, harness `HARNESS_INIT_PREFIX`): the launcher first copies `weights/t2t_stage0_*_best_*` to `weights/t2t_s0init_*` (`.partial`, byte comparison, rename), and the candidates read the copy. Reason: `build_model` deletes a checkpoint it cannot read, and the final promotion overwrites `t2t_stage0_*`.
  The harness refuses to start when the init files are missing instead of silently training from scratch.
- **Data**: 48,400 logi_glue rows, `--val-rows 400`: validation is the first 400 rows of the seed-0 shuffle, the same rows as round 1, and the training rows are the other 48,000 (3,000 steps of 16 = one pass). Without pinning, validation would have grown to the first 4,840 rows and contained 3,600 rows `c18` trained on. About 7.5% of the training rows are ones `c18` has already seen.
- **Evaluation**: `--per-source-rows 400` = the whole validation set every eval (round 1 drew a different 200 rows each time), score window 5 evals (was 3).
- **Disk**: only the `best` set is saved (`--save-latest` restores the old behaviour), about 1.2 GB per candidate instead of 4 GB, and `runs/<run>/weights` is a symlink to scratch created by the launcher; killed candidates' files are deleted (Round 5).
- **Promotion**: `select --overwrite` takes the best candidate with fresh weights (Round 6). `promote` now copies and verifies every new file before it removes the old set, so a failed copy leaves the previous winner in place. The previous `stage0_winner.json` is kept as `stage0_winner.json.prev-<time>` and the launcher also keeps `stage0_winner_round1.json`.

**Verified**:
- `test_screen_stage0.py`, 11 new tests (TestRefineRound, TestSaveCheckpointWriteLatest, TestHarnessInitCheck): control equals the base; 60 unique candidates for several seeds; deterministic; anchors change exactly one thing and random ones two to four; FFN gate and embedding init never change; all override keys accepted by the real `HYPERPARAMS`; learning rates in range; 5 shards of 12; `--around`
  switches the generator; `build_env` carries the init prefix, validation size and best-only flag; `promote --overwrite` keeps the old set when verification fails; `select` keeps the previous winner file; `save_checkpoint(write_latest=False)` writes four `best` files and no `latest`; `require_init_weights` refuses with files missing and passes with them.
- **End-to-end smoke test on CPU** (local copy of the project, because the barn mount was too slow to read the real 1.2 GB set): init weights generated through the new best-only save (four files, 563.1 / 241.2 / 114.6 / 241.2 MB, the same sizes as the real `c18` set), then the harness with `c18`'s config, `HARNESS_INIT_PREFIX`, a 200-row pool and `HARNESS_VAL_ROWS=48`.
  It printed `train=152 val=48`, `[init] warm start from t2t_s0init_*`, `warm-started combine / router / expert_registry`, ran two steps, evaluated, saved, exit 0. After two steps the saved token embedding differs from the init tensor by at most 2.3e-6 (an unrelated random init would differ by about 0.25), and the save directory holds only the four `best` files.
  The scores there are about -23 because the generated init is a random model; the plumbing is what was tested, not the quality.
**Not verified**: a cluster run (5-node `srun`, the launcher's staging step, scratch symlink); loading the real `c18` set through the harness; wall-clock time. My estimate is 6 to 10 hours (60 candidates on 30 slots, about 4.6 s per step as measured in round 1, plus a 400-row eval every 100 steps and halving at 1000 and 2000 steps); the job asks for 24.

**Caveats**:
- The control is `c00`. Candidates are close to one another, so a winner that beats the control by less than the evaluation noise (about 0.05 to 0.1 nats here) is not clearly better than `c18`; with 60 candidates the best of them is partly luck.
- The learning-rate and reward schedules start again at step 0 for a warm-started model (they are pinned to the real total of 68,700 steps), as they would at the start of stage 1.
- If no candidate improves on the control, the promoted winner will usually be the control or a close variant, which is an acceptable outcome: stage 1 then starts from essentially the same weights.

## Round 8 -- refine round result (job 4858787) and a data fault found in it

Full detail and the table of all 60 candidates: `RUNS_CATALOG.md` section 3. Summary:
- 40 completed, 20 killed, 0 crashed, about 12 hours. `select` promoted `c48` (+0.674; `c18` plus logit cap 30, batch size 32, entropy 0.02, ponder cost 0) over `weights/t2t_stage0_*`; the previous winner file was kept (`stage0_winner.json.prev-*`, `stage0_winner_round1.json`) and `weights/t2t_s0init_*` still holds round 1's winner.
- **15 of the 60 candidates loaded a partial pool** (no `logicNLI`, 102,899 rows), so their scores are not comparable; round 1 had two such candidates (`c01`, `c04`). Cause and fix: `CHANGELOG_collapse_fix_harness.md` Round 36.
- Among the 45 full-data candidates (31 completed): mean +0.624, standard deviation 0.026, control +0.613 (rank 25 of 31), winner +0.674 (the maximum, 0.011 above `c13`). The winner is about where the maximum of 31 noisy draws would be; the round shows a flat neighbourhood, not a measurable improvement over `c18`. Hints only: batch size 32 and label smoothing 0.
- The candidates' checkpoints were deleted except `c48` (the winner's source, a backup of the promoted set) and `c00` (the control): 38 sets, 43.0 GB.
Throughput measured in this round: 3.4 to 3.7 rows/s per GPU (400-row eval every 100 steps included), the figure used to estimate stage 1: about 49 to 54 minutes per epoch on 5 nodes, 41 to 45 hours for 50 epochs before eval and checkpoint time (343 steps per epoch of 960 rows, 17,150 steps in all).
