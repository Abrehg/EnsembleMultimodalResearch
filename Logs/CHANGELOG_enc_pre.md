# Changelog: enc_pre.py

Covers the vision SSL pretraining (`vision_ssl_pretrain` stage) and
dataset-loading logging fixes made during this investigation. This is a
separate thread from the `text_to_text.py` collapse investigation (see
`CHANGELOG_text_to_text.md`/`CHANGELOG_EncCombine.md`/
`CHANGELOG_Logic.md`) — unrelated code path, unrelated failure mode, just
discovered in the same conversation while reviewing a concurrently-running
`enc_pre.sh` job. Dataset-provenance work on this file (GeoQA/CLEVR/GQA
source replacements, proxy-blocking workarounds) predates this changelog
and is already documented in `DATASET_LOADERS.md`/`GQA_IMAGES_SETUP.md` —
not duplicated here.

## Round 1 — logging clarity: silent cache hits looked like network fallback

**Why**: reviewing `enc_pre_slurm-4795027.out` (mid `vision_ssl_pretrain`),
the log's first visible SSL-data line was `imagenet21k`'s "no local pool
yet -- materializing from zeyuanyin/imagenet-21k-p now" — with *nothing*
printed for `imagenet1k` first, even though `SSLImageStream` processes
sources in order (`imagenet1k` before `imagenet21k`) and `imagenet1k`'s
large pool had deliberately been pre-extracted onto `scratch` ahead of
time specifically to avoid a live download. The actual data routing was
correct the whole time; the "already cached" fast path in
`_materialize_image_pool`/`_materialize_inaturalist_pool`/`Task.build()`
simply had zero print statements, so a cache hit and "did nothing" looked
identical in the log, while a live download printed several lines —
making a run that mixed both (some sources pre-cached, some intentionally
left to materialize live, e.g. `imagenet21k`'s own ~15-minute cost was
always meant to be paid inline) look like *everything* was hitting the
network.

**Change**: added a `[ssl-data] <pool_name>: found existing local pool ->
<path> (skipping <source>)` print to `_materialize_image_pool`'s and
`_materialize_inaturalist_pool`'s cache-hit fast paths, and a `[data]
<name>: found existing local cache -> <path>, skipping download()` print
to `Task.build()`'s equivalent (used later by `image_tune`/`image_train`'s
`recon`/`depth`/`instance`/`vrd`/`semseg` tasks — same ambiguity existed
there, just not yet visibly triggered since that stage hadn't run yet).

**Verified**: compiled clean; no behavior change (purely additive
logging) confirmed by inspection — the cache-hit `return` paths themselves
are untouched, just preceded by a `print`.

## Round 2 — `dino_sharpness_loss`: DINO loss stuck at the uniform-distribution ceiling

**Evidence**: the same `enc_pre_slurm-4795027.out` review showed `dino`
pinned at 9.0107-9.0110 from roughly iteration 25,000 onward, still pinned
at iteration 89,100 (out of a 200,000-iteration target) when checked.
`log(dino_out_dim) = log(8192) = 9.0109` — an exact match. That's not a
coincidence: `dino_loss`'s cross-entropy
`-(tp.detach() * log_p).sum(dim=-1)` reduces to exactly `log(K)`
*regardless of the teacher's target `tp`* once the student's own
`log_p = log_softmax(sl / student_temp)` is uniform — so a value pinned
at exactly that number is a direct signature of the student's distribution
having gone uniform, for every sample, independent of what the teacher
says. `ibot_loss` — same `ProjectionHead` architecture, same `cfg`
(`student_temp`/`sinkhorn_iters`/`sinkhorn_epsilon` all shared) — was
*not* stuck (dropped to 4.22 at one point, later drifted back up to
~4.8-4.9), ruling out a shared hyperparameter typo and pointing
specifically at the DINO/CLS-token path.

**The subtlety that made this non-obvious**: `koleo_loss` is computed on
this exact same tensor (`student_cls_logits[0]`, the DINO head's raw
output) and stayed healthy (-0.28ish) the whole time — which looks like
it should rule out "the head's output is degenerate," but doesn't.
`koleo_loss` only measures whether *different samples'* logit vectors
point in different directions after L2 normalization (inter-sample
diversity). It says nothing about whether *one sample's own* 8192 logit
values have enough spread across themselves to produce a non-uniform
softmax (intra-sample sharpness) — an entirely independent property, and
one nothing in this file was previously instrumenting or regularizing.
Working hypothesis for the mechanism: `ProjectionHead.last_layer` (a
`Linear(256, 8192, bias=False)` applied to an L2-normalized bottleneck)
has likely collapsed to low effective rank — its 8192 output rows close
enough together that any input produces nearly the same value across all
8192 dimensions, even though different inputs still land in different
enough *directions* to pass koleo's check.

**Change**: added `dino_sharpness_loss(student_logits, cfg)` — mean
per-sample entropy of `softmax(logits / student_temp)` across every crop,
the direct within-sample counterpart to koleo's between-sample repulsion.
Minimizing (not maximizing) entropy, scoped to the DINO/CLS path only
(ibot never showed this plateau, so nothing points at it needing the same
treatment). Wired into `ssl_train_step` via a new
`HYPERPARAMS["ssl"]["sharpness_weight"] = 0.5` (entropy is on the same
0..log(K) scale as `dino_loss`/`ibot_loss` themselves, unlike `koleo_weight`
which needed its 0.1 down-weight for a different-scale term — no prior
tuning data for this exact term, revisit once a verification run's own
`sharpness` metric comes back). Added to `ssl_train_step`'s `metrics`
dict, which automatically flows into the existing generic per-iteration
print/wandb_log loop (`msg = " ".join(f"{k}={v:.4f}" for k, v in
metrics.items())`) with no further wiring needed there.

**Verified**: locally, with a synthetic test (no project dependencies
needed, just torch) — near-uniform logits (std 0.001, simulating the
hypothesized collapsed `last_layer` rows) give entropy 9.0108, matching
the observed plateau almost exactly; genuinely spread-out logits give
0.22; a near-uniform input still has a small but nonzero gradient
(0.00055 norm), confirming the degenerate point isn't an exact
zero-gradient trap this term can't escape.

**Not yet verified on a real training run** (would need a real GPU +
real ImageNet-scale data; no cheap CPU-only harness equivalent exists yet
for this pipeline the way `collapse_fix_harness.py` exists for
`text_to_text.py`). The `vision_ssl_pretrain` job keeps running toward its
200k-iteration auto-review point regardless of this fix landing or not;
`ibot`/`koleo`/`gram` likely still contribute useful learning even with
`dino` stuck, so the run isn't pure waste either way.

## Round 3 — imagenet21k pool materialized locally (cluster stream unreliable)

**Why**: `enc_pre_slurm-4829151` failed to build the imagenet21k pool on the
cluster twice: first `unexpected end of data` mid-stream, then HTTP 429 from
`zeyuanyin/imagenet-21k-p`. Round 2's run therefore trained without that
source, and the `[ssl-data]` log showed it dropped rather than failing the job
(the per-source try/except in `SSLImageStream`). The same stream works from the
laptop, so the pool is now produced locally and copied to scratch like the other
precomputed pools.

**Change** (new file, does not touch `enc_pre.py`): `materialize_imagenet21k_local.py`.
- Writes `ssl_pool_imagenet21k`, a `datasets.save_to_disk()` directory with one
  `image` column. This is the same format `_materialize_image_pool` writes and
  loads, so the cluster's cache-hit path picks it up unchanged.
- Keeps raw JPEG bytes (`Image(decode=False)` on read, `{"bytes": ..., "path": None}`
  on write) instead of decode-and-re-encode. Pool stays ~13 GB rather than several
  times that, and decoding happens on access exactly as it does for the other pools.
- Chunked: 20k rows per chunk, each saved to `ssl_pool_imagenet21k_chunks/chunk_NNNN`.
  Completed chunks are skipped on re-run. Concatenated and saved as
  `ssl_pool_imagenet21k` at the end; that step is skipped if the final directory
  already exists.
- One stream is held open across chunks. It is re-opened at the chunk's start
  offset only after an exception, with up to 5 retries and a 30 s backoff.
- Cap defaults to 500,000 to match `imagenet21k_pool_cap`.

**Verified**:
- Small test (`--cap 1000 --chunk 500`, scratchpad output): 2 chunks written,
  concatenated, reloaded. Row count 1000, first image decodes to RGB 224×224.
- Full run: `--cap 500000 --chunk 20000`, output under `~/local_pools/`, log at
  `~/local_pools/materialize_imagenet21k.log`. Result and measured throughput are
  recorded in the status note below once it finishes.

**Throughput note**: an earlier 300-image probe measured ~171 img/s, which
turned out not to hold. The 1000-image test ran at ~19–20 img/s, and the first
full 20k-row chunk took 11.1 min (~30 img/s sustained). At that rate the 25-chunk
run takes ~4.6 h, not the ~1 h the probe suggested. The probe was too small to
show the sustained rate.

**Not yet done**: copying the pool to cluster scratch (`enc_pre_data`). The
transfer method is still to be confirmed; `DATASET_LOADERS.md` is updated to
match.

## Round 6 — DINO normalized head: checkpoint check says the premise is wrong (held)

**Plan**: normalize the prototype rows of `ProjectionHead.last_layer` (cosine
logits in [-1, 1]) and resume from batch 92000, provided the change does not
invalidate progress.

**Check on the batch-92000 checkpoint** (`weights/vision_ssl_pretrain_wrapper_latest_epoch_0000_batch_0092000.pt`,
read with `torch.load(mmap=True)`; `student_state` holds 130 tensors):

| head | rows | row norm mean | row norm std | CV | mean pairwise row cos (512 rows) | raw logit std over prototypes (random unit x) |
|---|---|---|---|---|---|---|
| `dino_head.last_layer` | 8192×256 | 1.392 | 0.058 | 0.042 | 0.009 | 0.087 |
| `ibot_head.last_layer` | 8192×256 | 1.964 | 0.240 | 0.122 | 0.024 | 0.118 |

**What this says**:
- **The weight-decay premise is wrong.** The plan assumed weight decay (0.04)
  shrank the prototypes, flattening the teacher target. Row norms are 1.39, up
  from the ~0.58 a `Linear(256, 8192)` starts at (uniform init, std 1/sqrt(3·256)
  per entry). The prototypes grew, not shrank.
- **Normalizing would be almost a pure rescale.** Row-norm CV is 4%, so
  dividing by the norm multiplies logits by ~1/1.39 and changes per-row
  ordering only slightly. Progress is not invalidated, since the prototype
  directions are kept (mean pairwise cosine 0.009, i.e. nearly orthogonal).
- **But it would shrink the logit spread, not widen it.** For random directions a
  unit-norm prototype has logit std ≈ 1/sqrt(256) ≈ 0.0625, below the current
  0.087. Normalization does not create spread on its own. Spread comes from the
  encoder aligning CLS features with prototypes, and that is what has not happened.
- **The actual mechanism is logit scale against epsilon.** The teacher's
  Sinkhorn target is `exp(logits / 0.05)`. With logit std ~0.087 that is ~1.7
  units of ε, so the target stays close to uniform. That is consistent with the
  pinned `dino` value and points at logit scale, not at shrinkage.

**Decision**: the normalized-head change is **not applied** here. Its premise
was refuted by the check, and the expected effect is not clearly positive (it
reduces the spread). It needs a decision from you. The options are:
1. Keep the raw head and treat the teacher-target spread as the thing to fix
   (for example, a larger teacher temperature or an ε tuned to the current logit scale).
2. Normalize prototypes with a fixed logit scale (DINO-v2-style, `s·cos`, with s
   chosen to match the target spread), which changes the function more and
   would need a restart rather than a clean resume.
3. Resume unchanged, and let the logging below show whether `dino` moves.

**Logging added** (no behavior change, `ssl_train_step`): `teacher_ent` (entropy
of the Sinkhorn target for the first global crop; a uniform target gives log K =
9.011), `teacher_logit_std` (mean std of teacher logits across prototypes, to
compare with `sinkhorn_epsilon` = 0.05), and `head_row_norm` (mean
`dino_head.last_layer` row norm). They print through the existing metrics loop.

**Verified**: `py_compile` passes. Not yet seen on a real run.

## Round 7 — DINO head restart on normalized prototypes (option 2), override hooks, sharpness A/B

**Decision** (you approved option 2 and a complete restart): the DINO head uses
cosine prototypes, and the vision SSL stage restarts from scratch. The old
batch-92000 checkpoint is not resumed.

**Change**:
- `ProjectionHead(..., normalize_prototypes, logit_scale)`. When
  `normalize_prototypes` is on, the forward pass L2-normalizes each prototype row
  and returns `F.linear(normalized_feature, normalized_prototypes) * logit_scale`.
  The logits are cosines in [-1, 1] (for `logit_scale` 1). They are scale-invariant
  in each prototype's norm. Both `dino_head` and `ibot_head` are built from the
  same class, but only the DINO head sets the flag. iBOT keeps the raw linear
  head, since it never plateaued.
- `HYPERPARAMS["ssl"]`: `dino_normalize_prototypes` = True, `dino_logit_scale` =
  1.0. Scale 1.0 is the DINO-v2 setup: student temperature 0.1 and Sinkhorn ε 0.05
  then act on cosines. `dino_logit_scale` is kept as a knob if the target spread is
  too small.
- `ENC_PRE_SHARPNESS_WEIGHT` overrides `sharpness_weight` (default 0.5).
- `ENC_PRE_TARGET_ITERS` overrides `target_iters` (default 200,000).
- `ENC_PRE_RUN_DIR` isolates a run. Weights, `enc_pre_progress.json` and
  `vision_ssl_progress.json` all live under it. The main progress file is copied in
  once, so the arm starts from the completed text and OCR stages. Without this, a
  short arm could write into the main run's checkpoints, or mark the shared vision
  stage complete.
- `test_sharpness_weight.sh`: sbatch wrapper for one A/B arm.
  `sbatch --export=ALL,ARM_SHARPNESS=0 test_sharpness_weight.sh` and the same with
  `ARM_SHARPNESS=0.5`. Each arm runs 5 nodes × 6 GPUs on `dcs-48hr`, and writes only
  under `runs/sharpness_ab_w<weight>/`. The token comes from `HF_TOKEN` in the
  environment. The script never writes a token to disk.

**Why the A/B is 30,000 iterations, not 3,000**: the plateau began at about iteration
25,000. A 3,000-iteration arm stays in the lr warm-up (10k steps) and never reaches
the regime where the plateau appeared, so it can't show whether sharpness breaks it.
30,000 is the shortest length that reaches the plateau. Each arm stops for review at
the target (`proceed_to_gram_anchoring` is False), so it exits cleanly.

**Archive, not delete**: the two batch-92000 vision checkpoints moved to
`weights/archive_pre_normalized_head/`. No `vision_ssl_progress.json` existed to
archive. The main `enc_pre_progress.json` still lists `text_tune`, `text_train`,
`ocr_tune`, `ocr_train` as complete, so the restart reruns only the vision stage.
`--reset_progress` was deliberately not used, since it would also reset the completed
text stages.

**Verified**:
- `py_compile` passes.
- `test_dino_head.py` (MLenv): 13/13 OK. Covers logits bounded by `logit_scale`,
  scale invariance in prototype norm, match to the cosine definition, gradient to
  the prototypes, raw iBOT head unchanged, and subprocess checks that the two env
  overrides (`ENC_PRE_SHARPNESS_WEIGHT`, `ENC_PRE_RUN_DIR`) reach the module globals
  and that the progress file is seeded.
- `test_sharpness_weight.py` still 7/7; `test_ssl_pool_setup.py` still 5/5.

**Not verified**:
- The new head has never trained. Whether `dino` leaves the log(K) plateau is the
  open question the restart and A/B answer. The risk: with cosine logits the
  Sinkhorn target at init is close to uniform (cosine std at random init is about
  0.06, against ε 0.05). The head only sharpens once features align with prototypes.
  `teacher_ent` and `teacher_logit_std` (added in Round 6) show this in the first
  few thousand iterations.
- The arm's `WEIGHTS_DIR` starts empty. I believe the vision stage reads no text
  encoder weights, but a real arm should confirm it. A failure would show as a
  missing-file error in the first minute.
- The arm reads the imagenet21k pool from scratch. Until the local pool is copied,
  the arm drops that source with a warning and renormalizes the mix.

## Round 8 -- sharpness arms: source preflight; imagenet21k pool on scratch

**Why**: the first A/B pair (`sharpness_ab_slurm-4830354` / `-4830355`) ran with
imagenet21k missing. enc_pre drops a failed source and renormalizes the mix over the
rest, so both arms were training on a mix without the 70% source, and nothing failed.
That is a silent failure, and it is the reason for the preflight below.

**Change** (`test_sharpness_weight.sh`, not `enc_pre.py`): a source preflight, run before
the arm starts. It checks that these exist on scratch before the job runs:
- `ssl_pool_imagenet1k`, `ssl_pool_pass` and `ssl_pool_imagenet21k` (each with
  `dataset_info.json`);
- the imagenet21k pool has all 22 Arrow shards. A partial copy would still load, so the
  count catches it;
- if `ssl_pool_inaturalist` is not built yet, its source tree
  `scratch/inaturalist/train_mini` must exist. Rank 0 builds the pool from it.
Any failure exits with an error before training. Nothing is silently dropped.

**Verified**: `bash -n` passes. Every path the preflight checks exists on the mount, and
the imagenet21k shard count is 22.

**Run directories**: `runs/sharpness_ab_w0` and `runs/sharpness_ab_w0.5` hold only seeded
`enc_pre_progress.json` files. Those list `text_tune`, `text_train`, `ocr_tune` and
`ocr_train` as complete. They have no checkpoints and no vision progress, so the old arms
cannot leak into the new ones. The old jobs must still be cancelled before the new ones
start, since they would write into the same directories.

**iNaturalist pool build job**: `build_inaturalist_pool.sh` (CPU only, 1 node, 4 CPUs,
16 GB, 12 h). It builds `scratch/enc_pre_data/ssl_pool_inaturalist` once, before the sharpness
arms, by calling `enc_pre._materialize_inaturalist_pool` with the training cap (500,000). Two
reasons for the job rather than a build from the Mac: the source is 44.6 GB across many small
files, which is too slow over the mount, and the Mac has to stay awake for it. The sharpness
arms must start after this job, since two jobs building the same pool path at once would race.

**Pool fault log**: see `POOL_FAULT_LOG.md` for the faulty shards (three copy-side,
resolved; rows 480,000 to 500,000 at source, open).

## Round 9 -- iNaturalist pool build: intermediate cache on home, quota failure

**Failure**: `build_inat_pool_slurm-4830464` failed on all three attempts with
`OSError: [Errno 122] Disk quota exceeded`. The pool never reached its save step, so
nothing was written to scratch. The `.err` shows the write failing inside
`Dataset.from_generator`.

**Cause**: `_materialize_inaturalist_pool` called `Dataset.from_generator(...)` with no
`cache_dir`. Its intermediate Arrow cache therefore went to the default
`~/.cache/huggingface/datasets` on the home filesystem, not to scratch. Home is over quota.
The build job also did not set `HF_HOME` or `HF_DATASETS_CACHE`, so nothing else redirected
it. The three retries hit the same wall, since a full filesystem does not recover on retry.

**Fix** (`enc_pre.py`, `_materialize_inaturalist_pool` only):
- `from_generator(..., cache_dir=HF_CACHE)`, so the intermediate cache is on scratch
  (`HF_CACHE` = `enc_pre_data/hf_cache`).
- After `save_to_disk`, the intermediate Arrow file is removed. `cleanup_cache_files()` was
  tried first, but it keeps the file the dataset is still using, so it removed nothing. The
  file is now removed directly after releasing the dataset.
- A quota or "No space left" error stops the retry loop with a clear message, instead of
  repeating the same failure with backoff.

**Peak scratch use**: about twice the pool (intermediate cache plus saved copy), about 90 GB
for the full 500k, dropping to one copy after the cleanup. Check scratch quota before the
build.

**Build job** (`build_inaturalist_pool.sh`): sets `HF_HOME` and `HF_DATASETS_CACHE` to
scratch, and logs the home and scratch quota state at the start.

**Verified**: `test_inat_pool_cache.py` (venv, datasets 2.19.2), 4/4 OK on a synthetic tree:
- the pool is built with the expected rows and an RGB image decodes;
- the intermediate Arrow file lands under `HF_CACHE` and is gone after the build;
- the default `~/.cache` generator directory gains no entries;
- a quota error is raised once, not retried.

Not verified on the cluster. The first real check is the next build job.

**Home cache cleared before the rerun**: `~/.cache/huggingface/datasets/downloads` (680 MB),
`~/.cache/huggingface/modules` (296 MB) and the stale `datasets/*.lock` files, all on home. The
HF token files were kept. The scratch caches (`enc_pre_data/hf_cache`, 1.3 GB, and
`text_to_text_data/hf_cache`, 928 MB) were not touched: they are the offline copies the arms read,
and deleting them could leave a rerun unable to fetch its datasets.

**Cleanup of the failed attempts**: the three empty generator directories left under home
(`datasets/generator/default-*`, each holding only a zero-byte lock file) were removed by
literal path with `rm` and `rmdir`. The Arrow data had never been written.

## Round 10 -- teacher-scale test arm; patch maps per run

**Why**: the sharpness arms (Round 7 follow-up, `sharpness_ab_slurm-4830495` / `-4830496`)
showed the teacher stays uniform. Teacher logit std is 0.01 to 0.06, against a Sinkhorn
epsilon of 0.05, so the target is flat. Without a sharp target nothing pulls the features
apart. Sharpness 0.5 drives DINO above the ceiling (10.5), because the sharp student is
penalized against a uniform teacher. Sharpness 0.5 is also the only arm where iBOT learned.

**Changes**:
- `enc_pre.py`: `sinkhorn_epsilon` reads `ENC_PRE_SINKHORN_EPS` (default 0.05, unchanged).
- `enc_pre.py`: patch-similarity maps are written to the run directory when `ENC_PRE_RUN_DIR`
  is set. The shared `DATA_DIR` was used before, and both sharpness arms wrote the same
  filenames there, so each overwrote the other. The `iter20000` and `iter30000` maps on scratch
  came from whichever arm wrote last, and I can't tell which, so they are not reliable evidence.
- `test_sinkhorn_eps.sh` (new): one epsilon arm per job, sharpness fixed at 0.5, 5,000
  iterations, output under `runs/eps_ab_e<eps>/`. Submit with
  `sbatch --export=ALL,ARM_EPS=0.02 test_sinkhorn_eps.sh`, then with `ARM_EPS=0.01`. The
  script reads the HF token from the environment and writes none to disk. It runs the same
  source preflight as the sharpness arms.
- Pass criteria, read at iteration 5000: `teacher_ent` below 9.0 (uniform is 9.011),
  `teacher_logit_std` growing above about 0.01, and DINO below the 10.5 seen with sharpness 0.5.

**Verified**: `test_dino_head.py` (now also covers the epsilon override and its default),
`test_sharpness_weight.py`, `test_ssl_pool_setup.py` all OK. `bash -n` passes on the new script,
and no token string appears in it.

**Not verified**: the epsilon arms themselves. They have not run.

## Round 11 -- epsilon test result; NaN divergence; non-finite guard; feature-collapse metric

**Result** (jobs `4831310` eps 0.02, `4831311` eps 0.01; 5,000 iterations, sharpness 0.5):
- **eps 0.02**: the teacher is uniform at the start, with `teacher_ent` 8.84 at iteration 50,
  then 9.00 by iteration 1,000 and 9.007 at 5,000. `teacher_logit_std` falls from 0.060 to
  0.013 over the same span. DINO sits at 10.51 from iteration 2,000 onward, the same plateau
  as eps 0.05. Lowering epsilon does not hold the target sharp. The teacher flattens anyway
  as the CLS logit spread falls, so the cause is the shrinking feature spread, not the
  temperature.
- **eps 0.01**: diverged. The first non-finite value is at iteration ~650 to 750. From
  iteration 750 to 5,000 every metric is NaN, and the run still finished and saved checkpoints.
  The iteration-5,000 encoder has 80 of 116 tensors non-finite.
- Checks on the other arms' final encoder checkpoints (eps 0.02 at 5,000; sharpness 0 and 0.5
  at 30,000): all tensors finite.

**Fixes**:
- `enc_pre.py`, `run_ssl_training`: a non-finite loss now raises before the backward pass,
  optimizer step, and checkpoint. The eps 0.01 run would have stopped near iteration 700, and
  the job would have failed instead of reporting success.
- The eps 0.01 checkpoints were moved, not deleted, to
  `runs/eps_ab_e0.01/weights/quarantine_nan_eps0.01/`. Do not resume from them.
- `enc_pre.py`, `ssl_train_step`: new `cls_cos` metric, the mean pairwise cosine of the batch's
  teacher CLS features (first global crop), from a helper `batch_pairwise_cosine`. Near 1 means
  the representation is collapsing. This is the feature-level test the epsilon result calls for.
  The helper is tested: identical rows give 1, independent rows give about 0, and a brute-force
  match. `test_dino_head.py` now runs 19 tests, all OK.

**Not yet seen on a real run**: `cls_cos`. The next encoder arm will show it.

## Round 12 -- representation collapse: the CLS features are the same for every image

**Trial results** (job `4831401`, epsilon 0.05 reference, 5,000 iterations, sharpness 0.5):
- `cls_cos` (mean pairwise cosine of the batch's teacher CLS features) is 0.956 at iteration 50,
  0.98 at 1,000, and 0.99 at 5,000. Every image's CLS vector points the same way. This is the
  feature-level collapse the epsilon result pointed to.
- DINO sits at 10.51 and teacher entropy at 9.010, the same as the epsilon-0.02 and -0.01 arms.
  The teacher is flat because the CLS features don't differ across images, not because of epsilon.
  Lowering epsilon cannot fix a flat teacher, and the epsilon arms are closed.

**Where the collapse enters** (scratch checks on 16 real images from the local 480k pool copy;
scripts in the session scratchpad, not in the project):
- deep stem: image-mean cosine 0.34. Images are distinct at this stage.
- after `spatial_contextualizer` (3 RoPE transformer blocks): 0.82. The random blocks mix tokens
  across the image, so every image comes out alike. This is rank collapse at initialization.
- after `global_norm` and `output_proj`: 0.83. The norm and projection do not add it.
- zero-initialized vs normal(0.02) CLS and register tokens: 0.96 vs 0.96 on synthetic inputs.
  The CLS initialization is not the cause.

**ReZero-style check** (zero the output projection of each block's attention and MLP, so each
block starts as the identity): patch diversity recovers (image-mean patch cosine 0.61, from 0.83),
but the CLS cosine goes to 1.0. At initialization the CLS token only sees the image through
attention, so with the attention outputs zeroed it is the same constant vector for every image.
A full ReZero start fixes the patches and makes the CLS worse. It is not the answer on its own.

**Next change** (proposed, not yet implemented):
1. Add a residual scale `gamma` to the blocks of `RoPETransformerEncoder`
   (`models/Encoders/VisionEncoder.py`), so `x = x + gamma * attn(...)` and likewise for the MLP.
   Read it from an environment variable (`ENC_PRE_CONTEXT_RESID_SCALE`, default 1.0, which leaves the
   current architecture unchanged). Values between 0 and 1 let the CLS see the image while limiting
   the mixing collapse.
2. Log `cls_cos` at iteration 0 (before any update), so the initial value is on record.
3. Short arm (5,000 iterations, sharpness 0.5, epsilon 0.05) at `gamma` 0.1 and 0.3. Success: `cls_cos`
   falls below about 0.9 and stays there, and DINO moves below 10.5. Only then restart the main run.

## Round 13 -- residual-scale arms, start-of-run cls_cos, run-directory naming

**Changes**:
- `models/Encoders/VisionEncoder.py` (see `CHANGELOG_VisionEncoder.md`): residual scale
  `ENC_PRE_CONTEXT_RESID_SCALE`, default 1.0 (unchanged architecture).
- `enc_pre.py`, `run_ssl_training`: before the loop, one read-only batch logs
  `[ssl] <phase> cls_cos at start (iter N): X`. It runs no update and touches no optimizer
  state. It is on the main process only.
- `test_sinkhorn_eps.sh`: the run directory is now `runs/eps_ab_e<eps>_g<scale>`, and the scale is
  exported to `enc_pre.py`. The earlier reference arm's directory (`eps_ab_e0.05`) is the same run
  as `eps_ab_e0.05_g1.0`. The scale is passed in the environment, not inside `--export`, since
  `sbatch` splits `--export` on commas.

**Arms to submit** (each 5,000 iterations, sharpness 0.5, epsilon 0.05):
```
ENC_PRE_CONTEXT_RESID_SCALE=1.0 sbatch --export=ALL,ARM_EPS=0.05 test_sinkhorn_eps.sh   (control)
ENC_PRE_CONTEXT_RESID_SCALE=0.3 sbatch --export=ALL,ARM_EPS=0.05 test_sinkhorn_eps.sh
ENC_PRE_CONTEXT_RESID_SCALE=0.1 sbatch --export=ALL,ARM_EPS=0.05 test_sinkhorn_eps.sh
```
Success for a gamma arm: `cls_cos` falls below about 0.9 and stays there, and DINO moves below
10.5. The control should reproduce the earlier reference arm.

**Verified**: `py_compile` on both files, pyflakes with no undefined names, and `test_vision_resid.py`
(7 of 7). Not yet run in `enc_pre`: the start-of-run log line, and the residual-scale arms.

## Round 14 -- root cause of the flat teacher: EMATeacher never synced BatchNorm statistics

**Trial results** (jobs `4831554` g1.0, `4831555` g0.3, `4831556` g0.1; 5,000 iterations each,
sharpness 0.5, epsilon 0.05): all three arms behave the same as each other and as the earlier
reference. `cls_cos` 0.95 to 0.97 at the start and 0.99 at 5,000, DINO 10.51, iBOT 9.011.
The residual scale had no effect, so that hypothesis (Round 12) is refuted. The scale code stays,
default 1.0, but nothing needs it.

**Correction to Rounds 11 and 12**: the 5,000-iteration arms could not have separated hypotheses.
The warm-up is 10,000 iterations, and in the 30k sharpness arm iBOT started learning only near
iteration 24,000. "Epsilon arms are closed" and "unnormalized input is the cause" overstated what
was measured. Both are replaced by the finding below.

**The finding**. `EMATeacher.update` averaged only `parameters()`. The vision stem contains
`BatchNorm2d` layers, which also have buffers (`running_mean`, `running_var`). The teacher runs in
eval mode and so uses those buffers. They were never updated, because the teacher is never run in
train mode and update() did not copy them. The student runs in train mode and uses batch statistics.
So the teacher and the student computed different functions for the whole run:
- saved 30k teacher encoders (`sharpness_ab_w0`, `sharpness_ab_w0.5`): every stem BatchNorm layer is
  at its init, `running_mean` 0, `running_var` 1, `num_batches_tracked` 0;
- at random init on the same 64 real crops: student-style `cls_cos` 0.31, teacher-style 0.96;
- the same image's student CLS and teacher CLS have cosine 0.196.
The DINO loss asked the student to match a teacher that was a different function, and the teacher's
Sinkhorn target was uniform because its CLS features were nearly identical (0.96).
That is why teacher entropy sat at log K in every run, and why epsilon, sharpness, head
normalization and the residual scale all failed the same way.

**Probe on the saved encoders** (`probe_cls_retrieval.py`, 64 real images, two crops each,
retrieval@1 chance 0.016, eval-mode BatchNorm, so these are the exported teachers with the broken
statistics): random init cls_cos 0.963 / retrieval 0.578; control at 5k 0.989 / 0.391; sharpness 0
at 30k 1.000 / 0.328; sharpness 0.5 at 30k 0.949 / 0.016. These measure the exported teacher in eval
mode with unsynced statistics, so they describe the broken export, not the student. Do not read them
as "training degrades the features".

**Mechanism checks** (scratch scripts, not in the project): at random init the Sinkhorn target
entropy is 8.99, matching the run's 8.98. Sinkhorn removes what all samples share, so the target is
set by the across-sample logit spread (0.0101 with the broken teacher; 0.0322 with ImageNet-style
normalization). The [0,1]-versus-normalized difference (0.963 vs 0.657) exists only in the broken
eval-mode path, since the student's BatchNorm removes the offset. So input normalization is not needed
and was not added.

**Fix test**: copy the student's buffers into the teacher after letting the running statistics
converge (momentum 0.5, 40 forward passes): teacher `cls_cos` 0.3074 against the student's 0.3109,
same-image cosine 0.9977 (was 0.1957). With the default momentum and only 20 passes the match was
partial (0.8484 and 0.4419), because about 1.5% of the (0, 1) init was still in the running statistics.
In real training the statistics converge within a few dozen iterations.

**Change** (`enc_pre.py`): `EMATeacher.update` now also copies the student's buffers into the teacher,
for the encoder and both heads. `ENC_PRE_TEACHER_BN_SYNC=0` restores the old behavior, for comparison
only. It defaults to synced, since the old behavior is demonstrably broken. The start-of-run
`cls_cos` log now says it is read before the first sync, so it will still show about 0.95 and is not a
bug. The exported encoders now carry meaningful BatchNorm statistics too.

**Tests** (`test_dino_head.py`, 24 of 24 OK): buffers copied on update, parameters still follow the EMA,
the switch off keeps the old behavior, the teacher's eval-mode output matches the student's train-mode
output after the sync (4096 rows, atol 1e-2), and without the sync the outputs differ by more than 0.5.

**Real-model check** (16 real images, CPU, the project's own `ssl_train_step` and `EMATeacher`, lr 2e-6 to mimic
warm-up, 20 iterations; scratch script):
- synced: teacher `cls_cos` 0.959 at iter 1, 0.786 at iter 5, 0.208 at iter 8, about 0.2 to 0.23 through iter 20;
  teacher entropy 8.63 (was 8.98); DINO 8.92 at iter 20, **below log K = 9.011**, which no earlier run reached;
  at the end the student and teacher agree on the same image (cosine 0.84), student `cls_cos` 0.229, teacher 0.288.
- unsynced (`ENC_PRE_TEACHER_BN_SYNC=0`), 5 iterations at lr 1e-4: `cls_cos` stays at 0.952 to 0.959, teacher entropy at
  8.98, as in every cluster run.
- the first few synced iterations are a transient: the running statistics start at (0, 1) and take about 5 to 8
  iterations to converge, so `cls_cos` first reads about 1.0 at iter 2. Expect the same in the first lines of a cluster log.

**Not yet seen on the cluster.** The old 5k and 30k encoders and their checkpoints came from a broken
teacher. Treat every `vision_ssl_pretrain` checkpoint written before this round as unusable for
resuming. Nothing needs deleting yet; new arms use new run directories.

## Round 15 -- results with the teacher BatchNorm sync (jobs 4832066 sharpness 0, 4832067 sharpness 0.5; 5,000 iterations)

- **sharpness 0**: learns for the first time. DINO 8.95 at iter 50 to 7.94 at 5000 (below log K = 9.011 from the start), iBOT 9.02 to 7.72,
  teacher entropy 7.51 and still falling, teacher logit std 0.063 to 0.122, teacher `cls_cos` 0.39 to 0.76. Koleo stays negative.
- **sharpness 0.5**: still stuck. DINO 10.47, teacher entropy 8.96 to 9.00, `cls_cos` 0.54 to 0.98. iBOT only drifts to 8.19.
  The sharpness term was added for a plateau that was this BatchNorm bug, and it now fights the learning. Set its default to 0.
- Not yet checked: retrieval probe on the new encoders; a 30,000-iteration run.

## Round 16 -- 30k sharpness-0 run (4832229) and CLS probes (4832232, 4832233)

- 30,000 iterations, sharpness 0, epsilon 0.05, teacher BatchNorm synced: DINO 8.95 to 6.69, iBOT 9.01 to 3.63, teacher entropy 5.85,
  teacher logit std 0.062 to 0.173, teacher `cls_cos` 0.17, koleo about -0.1, no NaN. iBOT passes 5.0 by iter 12,000 (earlier arms: never).
  DINO flattens from about iter 18,000 (6.89 to 6.69); iBOT from about iter 21,000 (3.69 to 3.63). Learning has not stopped, but it is slowing.
- Probe (128 real images, retrieval@1 chance 0.008): random init 0.539; 5k sharpness 0: 0.977; 5k sharpness 0.5: 0.922; 30k sharpness 0: **0.992**,
  `cls_cos` 0.204. Instance retrieval is near perfect, so the CLS now separates images and is crop-invariant.
- Retrieval is an easy test (instance identity, not class). It shows the collapse is gone; it does not show the features are good for downstream tasks.

## Round 17 -- sharpness default 0; patch-map review

- `HYPERPARAMS["ssl"]["sharpness_weight"]` default is now 0.0 (was 0.5), still overridable by `ENC_PRE_SHARPNESS_WEIGHT`. With the teacher fix,
  0.5 stalls learning (5k iterations: DINO 10.47 against 7.94). `test_dino_head.py` updated to expect 0.0 (24 of 24 OK).
- The main run now trains with sharpness 0 unless overridden. Earlier arms' directories are unaffected.
- Patch-similarity map at iteration 30,000 (`runs/eps_ab_e0.05_g1.0_w0_bnfix30k`): localized, object-shaped regions, not a flat field. Looks clean.

## Round 18 -- downstream probe on CIFAR-10 (`probe_linear.py`, `probe_linear.sh`)

**Why**: instance retrieval (Round 14/16) is an easy test. The ImageNet pools carry no labels, so the downstream check uses CIFAR-10.

**New files**: `probe_linear.py` (frozen features for N_train / N_test CIFAR-10 images, resized to 224 in training's [0,1] convention; cosine kNN, k=20, similarity-weighted,
and L2-regularized softmax regression, each on the CLS token and on the mean patch token; `init` = random-init floor; chance 0.100) and `probe_linear.sh` (1 GPU, 10,000 train / 2,000 test,
default encoders: init and the 30k run). CIFAR-10 was downloaded on the Mac (`~/local_pools/cifar10`), copied to `enc_pre_data/cifar10` on scratch through a `.partial` directory, and byte-compared
with the source (the first copy was cut short by a mount outage, leaving only an empty `dataset_dict.json`; the retry synced all 7 files and passed `cmp`).

**Local result** (Mac CPU, 2,000 train / 500 test, one seed):

| encoder | CLS kNN | CLS linear | patch kNN | patch linear |
|---|---|---|---|---|
| random init | 0.256 | 0.372 | 0.256 | 0.372 |
| 30k, sharpness 0 (`eps_ab_e0.05_g1.0_w0_bnfix30k`) | 0.414 | 0.520 | 0.390 | 0.520 |

The trained encoder is +16 points (kNN) and +15 (linear) over random init, so the features carry class information they were not trained on. It is a real gain but a modest absolute
number; 2,000 training rows and one seed leave about +/-2 points of noise on 500 test images (chance 0.10). Caveats: CLS and patch linear accuracies are identical (0.520 and 0.520) for the
trained encoder, which may be a coincidence at this test size and should be checked at 10,000/2,000 on the cluster; at init the columns match because the CLS is nearly the patch mean.
**Cluster result** (job 4851601, 10,000 train / 2,000 test, one seed):

| encoder | CLS kNN | CLS linear | patch kNN | patch linear |
|---|---|---|---|---|
| random init | 0.267 | 0.396 | 0.266 | 0.398 |
| 30k, sharpness 0 | 0.472 | 0.631 | 0.440 | 0.618 |

The gain over random init holds at full size: +20.5 points (CLS kNN) and +23.5 (CLS linear), against chance 0.10. The earlier caveat is resolved: CLS and patch linear now differ (0.631 vs 0.618), so the
identical 0.520 on the 500-image local test was a coincidence. CLS is slightly better than the patch mean, as expected for a DINO-trained CLS. The absolute level (63% linear on CIFAR-10 from 32 pixel
images upscaled to 224) is moderate; this encoder has had 30k of a planned 200k iterations, and DINO flattening was visible at 18k to 21k (6.89 to 6.69). No code change made; the encoder is learning
transferable features, so the long run is justified. Use this table as the baseline when probing the continued run.

## Status as of this writing

Round 1 (logging) is low-risk and confirmed correct by inspection. Round 2
(`dino_sharpness_loss`) is a reasoned, evidence-based hypothesis fix,
verified only via synthetic unit test — the real test is whether `dino`
actually breaks away from the `log(8192)` ceiling on the next real
`vision_ssl_pretrain` run (or resubmission) that picks up this code
change.

## Round 4 — sharpness-weight unit tests (`test_sharpness_weight.py`)

**Why**: Round 2 added `dino_sharpness_loss` (weight 0.5) and verified it only
on a synthetic check. It has never been measured on a real run, and nothing
checked that its behaviour at the uniform plateau is what the fix assumes.

**Change** (new file, no change to `enc_pre.py`): `test_sharpness_weight.py`,
seven pure-torch tests, CPU only, no dataset or checkpoint:
- uniform logits give `log(K)` (the plateau value `dino` sat at);
- peaked logits give near-zero entropy (the target state);
- the value equals a direct entropy computed at `student_temp`;
- the gradient at the uniform point is nonzero;
- one descent step lowers the loss from the uniform point;
- crops are averaged, not summed, so `sharpness_weight` keeps its scale;
- weight 0 contributes zero gradient.

**Found while writing the tests**: the uniform-point gradient is small in
absolute terms. For logits with std 1e-3 over 16×8192 entries the gradient norm
is ~2.8e-4, and one unit-lr step lowers the entropy by ~8e-8. That is below
float32 resolution near 9.01, so a float32 descent check reads rounding noise.
The descent test therefore runs in float64 with std 1e-2 and lr 100. For that
input the drop is ~8e-4, which is measurable. float32 and float64 agree on the
values once the step is large enough to measure.

Consequence for the sharpness decision: with Adam the per-parameter update is
normalized, so a small gradient scale does not by itself stop the term from
acting. The real test is the cluster A/B, not this file.

**Verified**: `python test_sharpness_weight.py` (MLenv, torch 2.6.0): 7/7 OK.

**Not yet done**: the cluster A/B (resume from batch 92000, `sharpness_weight` 0
vs 0.5, ~3000 iterations). It needs an override hook and an isolated output
directory so a short A/B cannot overwrite the main run's "latest" checkpoints.
See the status note below.

## Round 5 — SSL pool setup: rank 0 builds, other ranks read cache only

**Why**: two separate problems from `enc_pre_slurm-4829151`.
1. `_materialize_inaturalist_pool` built `[PILImage.open(p) for p in paths]`
   in one list. Each lazy PIL handle holds an open file descriptor, so the list
   exhausted the process fd limit (`OSError: [Errno 24] Too many open files`).
2. `SSLImageStream` was built with `rank0_first`, which calls the constructor
   on every rank, not just rank 0. A source that rank 0 failed to materialize
   wrote no cache, so every other rank retried the same live HF stream (with its
   own 3-try backoff). That is N-fold load on an endpoint that was already
   returning HTTP 429. Each rank also printed the full `[ssl-data]` log.

**Change** (`enc_pre.py`):
- `_inat_image_rows(paths)` (new, module level): yields one
  `{"image": {"bytes": ..., "path": None}}` row per file. Each file is read to
  bytes and closed before the next. `_materialize_inaturalist_pool` now calls
  `Dataset.from_generator(..., features=Features({"image": Image()}))`. Raw bytes
  go into the `Image` feature, so there is no decode/re-encode. This matches the
  imagenet21k materializer.
- `run_ssl_training`'s call site: rank 0 builds `SSLImageStream(ssl_cfg)`
  first; a barrier; then every other rank builds
  `SSLImageStream(ssl_cfg, cache_only=True, quiet=True)`; a final barrier.
  `rank0_first` is no longer used here (its import was removed). Single-process
  runs build the stream directly.
- `cache_only=True` threads through `SSLImageStream` and both materializers. On
  a cache miss it raises instead of downloading. The source is then dropped on
  that rank. Because the cache is the only source of truth and the barrier runs
  after rank 0 finishes, every rank keeps the same set of sources.
- `_ssl_data_print(*args, **kwargs)` (new) replaces all 12 `print(f"[ssl-data]`
  calls. It is silent when `_SSL_DATA_QUIET` is set. `SSLImageStream(quiet=True)`
  sets it on non-zero ranks, so each pool step is logged once, from rank 0.

**Verified**:
- `py_compile` passes. pyflakes reports no undefined names. It reports two
  pre-existing style findings (`ps` unused at ~line 1720; an f-string with no
  placeholders at ~2744), neither introduced here.
- `test_ssl_pool_setup.py` (MLenv, `datasets` stubbed): 5/5 OK. Covers
  cache-only raising without any download (both loaders), cache-hit returning
  before the cache-only check, and quiet vs loud printing.
- The iNaturalist generator, using real `datasets` 2.19.2 (hfdl env), with 3000
  JPEGs: 3000 rows, first row RGB 32×32, open-fd count flat at 4→6 across the
  build. The old list version would have held 3000 handles open at once.

**Not verified**: the rank-0/cache-only split itself has not run under
`torch.distributed` (no multi-process test here). It needs a short multi-rank
launch on the cluster before relying on it.

## Round 19 -- opt-in lr decay and appearance augmentation, after job 4851603

**What the logs showed** (`sinkhorn_eps_slurm-4851603`, the continuation of the 30k run, resumed from iteration 30,000): it died at about iteration 46,000 on failed checkpoint writes (the barn disk quota, see `CHANGELOG_screen_stage0.md` Round 4; the training itself was fine). The last good
checkpoint is batch 44,000. From 30k to 46k the loss was flat at the constant lr of 4e-4: `dino` 6.82 to 6.76 (step noise about +/-0.08), `ibot` 3.62 to 3.58, `teacher_ent` about 5.9 to 6.0, `cls_cos` 0.17 to 0.25, `koleo` -0.11 to -0.15. The local CIFAR-10 probe (2000 train / 500 test, so about
+/-2.2 points of noise) agrees: CLS kNN 0.414 (30k) to 0.396 (44k), CLS linear 0.520 to 0.544, patch kNN / linear 0.378 / 0.506 at 44k. Another 14,000 iterations bought nothing measurable.

**Changes** (`enc_pre.py`, `test_sinkhorn_eps.sh`; both flags default to off, so a run with neither set is bit-for-bit what it was):
- `ENC_PRE_LR_DECAY=cosine` with `ENC_PRE_LR_DECAY_START=<iteration>`: the lr multiplier stays exactly 1.0 up to the start, then a half cosine down to `ENC_PRE_LR_MIN_SCALE` (default 0.025, so 1e-5 from 4e-4) at `ENC_PRE_LR_DECAY_END` (default: the phase's `target_iters`), held after.
  Warmup and decay multiply. New pure functions `ssl_lr_scale` and `check_lr_decay`; `run_ssl_training` uses them for the first SSL phase only (`vision_ssl_pretrain`). The start is required (a cosine decay with no start raises, in `enc_pre.py` and in the sbatch preflight), because the scheduler
  is advanced to the resumed iteration and a start left at a default would drop the lr discontinuously on a resume. Set it to the iteration you resume from. The run now prints `[ssl] vision_ssl_pretrain: lr_decay=..., augment=...; lr scale at iteration N = ...` at the start, which should read 1.0000 on the first resume.
- `ENC_PRE_AUGMENT=crop|light|dino` (default `crop`): `augment_view` applies PIL-only appearance augmentation to every crop after the random-resized crop (torchvision is not a dependency). `light`: horizontal flip (p 0.5), brightness / contrast / saturation jitter 0.6 to 1.4 in random order (p 0.8), grayscale (p 0.2).
  `dino`: `light` + hue shift up to +/-0.1 inside the jitter, Gaussian blur (radius 0.1 to 2.0; p 1.0 on the first global crop, 0.1 on the second, 0.5 on local crops), solarization (threshold 128, p 0.2) on the second global crop only. `crop` returns the view untouched and draws no random numbers.
  `make_multicrop_batch` has a new `augment=None` argument (None = the config). The start-of-run `cls_cos` reading is forced to `crop`, so it stays comparable to the earlier series; the periodic training-loop metrics are measured on whatever crops the step uses.

**Why these two**: a loss that stops moving at a constant lr is the standard case for a decay, and nothing here ever decayed it. The only augmentation was random-resized crops; DINO-style methods lean on colour and blur invariance, and the teacher can match the student on crops through low-level colour and texture statistics. **This second cause is a hypothesis; no run has tested it.**
Expect the loss to jump when augmentation is switched on mid-run (the task got harder); that is not divergence. Because both flags change at once in the intended resume, a result cannot be attributed to one of them.

**Cost** (measured on a Mac, single thread, per view): `light` 0.25 ms (224 px) / 0.07 ms (96 px); `dino` 2.4 ms first global, 1.5 ms second global, 0.4 ms local. One image yields 2 global + 8 local views, so `dino` is about 7.1 ms per image and `light` about 1.1 ms. The batch is 64 per rank and the crops are made in the training process, so `dino` adds roughly 0.45 s and `light`
roughly 0.07 s per step per rank, against about 1.8 s per step for the run so far (iteration 40,000 to 44,000 took about 2 h). The cluster CPU (ppc64le) was not timed and may be slower.

**Verified** (`test_enc_pre_flags.py`, 18 of 18; `test_dino_head`, `test_sharpness_weight`, `test_vision_resid`, `test_ssl_pool_setup`, `test_inat_pool_cache` still pass): `ssl_lr_scale` equals the old constant schedule at every tested step when decay is off; the multiplier is exactly 1.0 through the start, monotone down to the floor at the end, and held; warmup and decay multiply;
`check_lr_decay` rejects a missing start, an end before the start and an unknown mode. `crop` mode returns the same object and leaves the random stream untouched; `make_multicrop_batch` with no `augment` key equals explicit `crop` tensor for tensor under the same seed, and an explicit argument overrides the config; every mode and slot keeps size and RGB; with every probability check forced to fail
nothing changes; with every check forced to pass the output is gray and `dino` differs from `light`; the first global view is always blurred in `dino` and never in `light`; solarize runs only on the second global view in `dino`; the hue shift leaves gray alone and changes colour; seeded runs repeat; the environment variables reach `HYPERPARAMS["ssl"]` (checked in a subprocess).
**Not verified**: a cluster run (multi-rank, `ppc64le` Pillow, the real step-time cost), and whether either flag improves the features; the first answer is the CIFAR probe on a checkpoint a few thousand iterations after the resume (checkpoints land every 2,000 iterations, `checkpoint_every`; the latest one overwrites the previous).

**Resume command** (same run directory, so it loads the batch-44000 checkpoint; any change to `ARM_EPS`, `ARM_SHARPNESS` or `ARM_TAG` would start from scratch):
`ENC_PRE_LR_DECAY=cosine ENC_PRE_LR_DECAY_START=44000 ENC_PRE_AUGMENT=dino ARM_TAG=bnfix30k ARM_SHARPNESS=0 ENC_PRE_TARGET_ITERS=100000 sbatch --export=ALL,ARM_EPS=0.05 test_sinkhorn_eps.sh`

## Round 20 -- job 4855210 (cosine decay + dino augmentation) timed out at 99,050; gram / hires switches

**Result** (`sinkhorn_eps_slurm-4855210`): resumed at 44,000 with `lr_decay=cosine`, `augment=dino`, ran 55,050 iterations in 48 hours (3.13 s per iteration against 1.8 without the augmentation) and hit the time limit at iteration 99,050 of 100,000, so 950 iterations short; the last checkpoint is batch 98,000. Metrics by 1,000-iteration windows: DINO 8.29 (44k, just after the augmentation switch) -> 6.83 (84k, best) -> 6.98 (99k); iBOT 4.03 -> 3.60 (49k) -> 3.85 (89k) -> 3.73; teacher entropy 6.68 -> 5.91 -> 6.03; `cls_cos` 0.35 -> 0.24 to 0.27 (54k to 90k) -> 0.38 (94k) -> 0.46 (99k) as the lr fell below 4e-5 to 1.0e-05. Not collapse, but a late drift; no probe has been run on these weights yet.
**Changes** (`enc_pre.py`, `test_enc_pre_flags.py`; defaults unchanged): `ENC_PRE_PROCEED_GRAM=1` sets `proceed_to_gram_anchoring` (it was hard-coded False and needed a file edit to start Gram anchoring), `ENC_PRE_GRAM_ITERS` and `ENC_PRE_HIRES_ITERS` set the iteration counts of the Gram-anchoring (50,000) and high-resolution (10,000) phases so each can be smoke-tested for a few hundred iterations before committing a multi-day job. Only the literal `1` turns the gate on.
**Verified**: 2 new tests in `test_enc_pre_flags.py` (defaults unchanged: False, 50,000, 10,000; the environment variables reach `HYPERPARAMS["ssl"]`; `true` and `0` leave the gate off), 20 of 20 there, `test_dino_head.py` 24 of 24.
**Not verified**: neither later phase has ever run on the cluster, and a smoke recipe for them (seeding a separate run directory with the finished pre-training checkpoint and progress file) is not written yet; high-resolution adaptation (512 / 768 px global crops, 5 to 12 times the tokens) may run out of memory at batch 64 per rank.
**Recommended before any of that**: back up the 98k checkpoint, CIFAR-10 probe (`probe_linear.sh`) of init, the 44k backup and the 98k encoder against the 30k baseline (CLS kNN 0.472, linear 0.631), then finish the 100,000 target with a short-limit resubmission. Timeline estimate and reasoning: `RUNS_CATALOG.md` section 7b.

## Round 21 -- stop-after switch, probe gate, one-command job chain, exit status

**Why**: after job 4855210 the follow-up was five manual steps (back up, probe, decide, finish 100,000, then Gram anchoring and high-resolution adaptation in separate 48-hour jobs), each needing a manual submission and a decision in between. The aim is to submit once, with the one decision (is the 98k encoder at least as good as the 44k one) made by a rule that fails closed.
**Changes** (defaults unchanged; every new switch is opt-in):
- `enc_pre.py`: `ENC_PRE_STOP_AFTER=<stage>` ends the staged run after that stage has completed (`stop_before_stage`, checked in `run_stages`); unset = the previous behaviour; an unknown stage name raises before any work starts. An arm's run directory has no text-encoder weights, so continuing into `image_tune` (an Optuna study that folds in the frozen text encoder) would only fail. With `ENC_PRE_PROCEED_GRAM=1 ENC_PRE_STOP_AFTER=vision_hires_adapt` one submission covers the finish of 100,000, Gram anchoring and high-resolution adaptation and does not start `image_tune`.
- `enc_probe_gate.py` / `enc_probe_gate.sh` (new): reads the `probe_linear.sh` table (`name knn lin pknn plin`) and passes (exit 0) only when the 98k CLS linear accuracy is at least 0.62 and no more than 0.02 below the 44k one (`GATE_MIN_LINEAR`, `GATE_MAX_DROP`); exit 1 on a fail and exit 2 on an unreadable table, so a missing or malformed probe can never let the chain through. `enc_probe_gate.sh` is a CPU-only 10-minute job that takes the probe job id.
- `submit_encoder_chain.sh` (new, run on the login node, not with sbatch): `finish` = back up the 98k pair (cp + cmp to `scratch/enc_pre_backup_98k`), probe, and a 4-hour job that finishes 100,000 and stops; `full` = probe, then the gate (`afterok:probe`), then `chain_1` (`afterok:gate`: finish 100,000, Gram anchoring, high-resolution adaptation), then `chain_2..N` with `afterany:` the previous job (default `CHAIN_JOBS=4`; **Round 22 adds `afterok:` the gate to these as well**), each of which resumes from the latest checkpoint if its predecessor timed out or failed and exits within seconds when the stage is already complete. It refuses to run while a `sinkhorn_eps` or `enc_chain_*` job is queued (two jobs on one run directory corrupt it), writes the job ids to `encoder_chain_<time>.jobs` and prints the one `scancel` line that cancels everything. `DRY_RUN=1` prints every command and submits and copies nothing.
- `test_sinkhorn_eps.sh`: exits at once when `ENC_PRE_STOP_AFTER` names a stage the run directory already completed (no five-node data load just to find that out); header documents the Round 19/20 flags.
- Exit status: `test_sinkhorn_eps.sh`, `enc_pre.sh` and `text_to_text.sh` now end with `exit $EXIT_CODE`. Before, a crashed training run ended with the status of the final `echo`, so SLURM reported COMPLETED and any `afterok` dependency would have continued after a failure.
**Verified**: `test_enc_pre_flags.py` 24 tests (new `TestStopAfter`, the gram / hires switches), `test_enc_probe_gate.py` 9 tests; `submit_encoder_chain.sh` dry runs of `finish` and `full` print the expected dependency graph, and an unknown mode exits 2. `bash -n` on the changed launchers.
**Not verified**: a real submission (the SLURM `--dependency` / `--kill-on-invalid-dep` behaviour on this cluster); Gram anchoring and high-resolution adaptation have never run on the cluster, so `chain_1` may fail there (out of memory at the 512 / 768 px crops is the likeliest) and `afterany` will then retry the same stage up to `CHAIN_JOBS` times; the 0.62 / 0.02 gate thresholds are judgement calls against the 30k baseline (CLS linear 0.631).
**Usage**: `DRY_RUN=1 ./submit_encoder_chain.sh full`, then `./submit_encoder_chain.sh full` (or `finish` to stop for review after 100,000).

## Round 22 -- chain script: a failed gate could not stop chain_2..4 (fixed); sandbox tests of the real submission path

**Found** (2026-10-17, reviewing the dry run before submission): `chain_1` depends on `afterok:gate` with `--kill-on-invalid-dep=yes`, so when the gate fails `chain_1` is cancelled. But `chain_2..4` depended only on `afterany:<previous job>`, and a job cancelled for an unsatisfiable dependency has terminated, so `afterany` would be met and `chain_2` would start the 100k finish, Gram anchoring and high-resolution adaptation anyway. The gate would have stopped nothing past `chain_1`. (SLURM semantics, not tested on the cluster; the fix does not depend on the answer.)
**Fix** (`submit_encoder_chain.sh`): `chain_2..N` now use `--dependency=afterok:<gate>,afterany:<previous>` (comma = all must hold). A failed gate makes `afterok` unsatisfiable for every one of them, so each is cancelled; on the normal path the gate has succeeded and `afterany:<previous>` still lets each job resume after a timeout or a failure. Header comment and printed lines updated.
**Also** (`probe_linear.py`): the row-label rule moved into `row_name(path)` with identical behaviour (a path under `.../weights/` is labelled by its run directory, any other path by its file name). The gate finds its rows by the batch number in the label, which works for the scratch backup paths the chain passes and would not for a path under `weights/`; the helper lets a test pin that.
**New** `test_submit_encoder_chain.py`, 18 tests, run in a sandbox (temporary project and scratch directories with tiny fake checkpoints, and stand-ins for `sbatch`, `squeue` and `scancel` that only record their arguments; nothing real is touched): the exact dependency strings of the six jobs (including that every job after the gate waits on it), the Gram / hires switches reaching the chain jobs and not the probe or gate, `finish` mode, the job file, the backup copy and its idempotence, `CHAIN_JOBS`, gate thresholds passed through, dry run submits and copies nothing, refusal while a `sinkhorn_eps` or `enc_chain_*` job is queued (and that the text job does not block), cancellation of already-submitted jobs when a later `sbatch` fails, bad mode, missing 44k backup, missing 98k pair (and reuse of an existing backup), a launcher that hides failures is rejected, the gate reads the probe's real output file name, and the labels `probe_linear.py` prints for the chain's paths make the gate pass or fail correctly. Reverting the fix makes `test_dependency_graph` and `test_every_later_job_depends_on_the_gate` fail.
**Verified**: 18 of 18, plus `test_enc_probe_gate.py` 9 and `test_enc_pre_flags.py` 24; a dry run against the real mount prints the new dependency strings.
**Not verified**: real SLURM behaviour of the dependencies on this cluster; Gram anchoring and high-resolution adaptation on the cluster (unchanged from Round 21).
**Observed in the first real run (2026-10-17)**: the chain worked end to end. probe 4874499 and gate 4874500 completed, the gate read the probe's table by the file-name labels as predicted and passed (CLS linear 0.729 against 0.656 at 44k; kNN 0.566 against 0.468), and `chain_1` 4874501 started on its own on 5 nodes, resumed at iteration 98,000 and applied the Gram / hires switches. The SLURM dependency behaviour of the chain jobs on this cluster is therefore confirmed for the success path; the failure path (gate fails, `chain_2..4` cancelled) has not been exercised. Details: `RUNS_CATALOG.md` section 9.


## Finding 2026-10-19 (no code change yet): a phase's resumable wrapper is deleted before the next phase reads it

Read from `sinkhorn_eps_slurm-4874501.out` (chain_1). `run_ssl_pretrain_phase` calls `_drop_wrapper_files("vision_ssl_pretrain_wrapper")` when the pipeline proceeds (ENC_PRE_PROCEED_GRAM=1), and `run_ssl_training` for `vision_gram_anchor` then looks for `find_weights("vision_ssl_pretrain_wrapper", "latest")` to initialise the student and teacher; it finds nothing, prints a WARNING and starts from random weights. `run_gram_anchoring_phase` does the same to `vision_hires_adapt`. The same two lines exist in the committed file (HEAD); the chain was the first run to proceed past pretraining. Consequence for chain_1: about 46 h on random-init Gram anchoring and 1,250 iterations of random-init high-res adaptation (details and numbers in `RUNS_CATALOG.md` section 12c).

Proposed (needs approval): (1) delete a predecessor's wrapper only after the successor has loaded it (or never in the proceed path), and make a missing predecessor an error when proceeding instead of a warning; (2) a test that runs the three phase handoffs with tiny stubs and checks that each phase reports `initialised from`; (3) recovery: copy `scratch/enc_pre_backup_98k/vision_ssl_pretrain_wrapper_latest_epoch_0000_batch_0098000.pt` into the run's weights folder, move (not delete) the from-scratch Gram-anchor encoder to an archive folder, remove `vision_ssl_pretrain` and `vision_gram_anchor` from the run's `enc_pre_progress.json` (backup first), and resubmit the chain: about 1.8 h to 100,000, about 45 h of Gram anchoring and about 9 h of high-res adaptation, i.e. two 48-hour jobs.


## Round 26 -- the phase handoff is fixed; recovery of the run directory and a `resume` mode of the chain (2026-10-19)

Fixes the finding above (chain_1, job 4874501: Gram anchoring and the start of high-resolution adaptation ran from random weights). Backups of the files before the change were kept in the session scratchpad.

- `enc_pre.py`:
  - New `SSL_PREDECESSOR` and `init_ssl_phase_from_predecessor(phase_name, student, teacher, device, main)`; `run_ssl_training` calls it in place of the inline block. A phase with a predecessor loads the predecessor's `<phase>_wrapper` `latest` checkpoint (student and teacher state; the optimizer starts fresh, as before). **A missing checkpoint is now a `RuntimeError`** naming the phase and the file, raised on every rank (they read the same shared file). `ENC_PRE_ALLOW_RANDOM_INIT=1` restores the old warning-and-random-start for experiments that want it.
  - **Wrapper lifetime:** `run_ssl_pretrain_phase` no longer deletes the pretraining wrapper. `run_gram_anchoring_phase` deletes the pretraining wrapper when Gram anchoring has finished (it was the one that read it) and keeps its own for high-resolution adaptation; `run_hires_adaptation_phase` deletes the Gram-anchoring wrapper and its own at the end. The files left at the end are the same as before (the `*_encoder_*` results); a stopped chain now keeps the wrapper it can restart from. The defaults of every other behaviour are unchanged.
- `submit_encoder_chain.sh resume` (new mode): only the chain, no backup, probe or gate. chain_1 has no dependency and chain_2..N `afterany:` the previous job (`--kill-on-invalid-dep`), all with `ENC_PRE_PROCEED_GRAM=1 ENC_PRE_STOP_AFTER=vision_hires_adapt` and the same learning-rate and augmentation settings as before. The preflight refuses to submit when `enc_pre.py` lacks the fix, when the run directory has no `vision_ssl_pretrain_wrapper_latest_*` (nothing for Gram anchoring to start from) or when `enc_pre_progress.json` already lists `vision_gram_anchor`. The modes `finish` and `full` are unchanged.
- `recover_encoder_chain.sh` (new; `DRY_RUN=1` first): checks that no `sinkhorn_eps` / `enc_chain_*` job is queued and that the backup wrapper exists; moves the files of the random-weights phases (`vision_gram_anchor_*`, `vision_hires_adapt_*`) into `<run>/archive_random_init_<date>/` (moved, not deleted) and copies the good 100,000 pretraining encoder there as insurance; copies `scratch/enc_pre_backup_98k/vision_ssl_pretrain_wrapper_latest_epoch_0000_batch_0098000.pt` back into the run's `weights/` (`.partial`, `cmp`, rename); backs up `enc_pre_progress.json` (`.bak_<timestamp>`) and removes `vision_ssl_pretrain`, `vision_gram_anchor` and `vision_hires_adapt` from its `completed` list; leaves `vision_ssl_progress.json` (the valid Gram-teacher candidate) alone. A second run reports that there is nothing to recover.
- Tests: `test_enc_pre_handoff.py` (9: real `save_ssl_checkpoint` / `EMATeacher` round trip proving the successor gets the predecessor's weights, encoder-only files are not enough, the error and the opt-out, and the wrapper lifetime across the three phase functions with a stand-in trainer); `test_recover_encoder_chain.py` (15: recovery dry run, archive, restore, progress edit, nothing deleted, second run, queue refusal, missing backup, failed copy; `resume` dependency graph and refusals; recover then resume); `test_submit_encoder_chain.py` (18, unchanged and passing).
- **Not verified:** a real run of the three SSL phases on the cluster (the unit tests use tiny stand-ins; the earlier chain is the only full-size run). The first thing to read in the rerun's log is `[resume] vision_ssl_pretrain: ...batch_0098000.pt -> iteration 98000`, then `[ssl] vision_gram_anchor initialised from 'vision_ssl_pretrain' checkpoint ...`, and at its start the dino loss, which must be near the end-of-pretraining level (about 7.0), not 9.0. The Gram-anchoring phase runs at a constant learning rate of 4e-4 after the pretraining decayed it to 1e-5, which has never been run from a trained start; if its loss jumps up early, that is a separate question from this fix.
- Time of the rerun: 98,000 to 100,000 about 1.8 h; Gram anchoring 50,000 iterations about 45 h; high-resolution adaptation 10,000 iterations about 9 h (measured 0.31 iterations per second): two 48-hour jobs.
- **Recovery executed (2026-10-19 23:04, by the user on the login node; read back by Claude at 23:25):** `recover_encoder_chain.sh` ran for real with the output of its dry run. State afterwards: `weights/` holds the restored `vision_ssl_pretrain_wrapper_latest_epoch_0000_batch_0098000.pt` (644,924,570 bytes, same size as the backup; the script verified it with `cmp`), the good 100,000 encoder and the Gram candidate; `archive_random_init_20261019/` holds the moved from-scratch `vision_gram_anchor_encoder_latest_epoch_0000_batch_0050000.pt` and a copy of the 100,000 encoder; `enc_pre_progress.json` lists `text_tune, text_train, ocr_tune, ocr_train` (backup `enc_pre_progress.json.bak_20261019_230431`). `DRY_RUN=1 ./submit_encoder_chain.sh resume` against that state passes the preflight and plans chain_1 (no dependency) and chain_2..4 (`afterany` the previous); no `resume` jobs file existed yet at 23:25, so the chain had not been submitted by then.
- (2026-10-22) `probe_linear.row_name`: a path under `<run>/weights/` is now labelled `<run>/<file name>` instead of the run directory alone, because probing the 100k, Gram-anchoring and high-resolution encoders of one run printed three rows with the same label (job 4884325). Paths elsewhere keep their file-name label, `init` is unchanged, and `enc_probe_gate.py` still finds rows by a batch-number or stage substring (tests in `test_enc_probe_gate.py`). Results: `RUNS_CATALOG.md` section 18 (Gram anchoring +3 points on the linear probes, high-resolution within noise of it; no retry needed).

## Round 27 -- starting the image stages from the finished vision encoders (2026-10-22)
Request: run `image_tune` on the new encoders. Backups of the files before the change were kept in the session scratchpad.
Findings that shaped the change:
- `image_tune` and `image_train` read the SSL encoder (`vision_hires_adapt`, else `vision_gram_anchor`, else `vision_ssl_pretrain`) AND the frozen text encoder from `WEIGHTS_DIR`, and write `image_encoder_*` there. The chain ran in its own run directory (`ENC_PRE_RUN_DIR`), whose `weights/` holds the three SSL encoders but no text encoder; a job there would not fail, it would print `WARNING: no trained text encoder found; using random init` and train the image tasks against a RANDOM frozen text encoder (the same silent-random-weights class as the Round 26 handoff bug). The main run (project `weights/`, `enc_pre_progress.json`) has the text and OCR encoders but lists only `text_tune, text_train, ocr_tune, ocr_train`, so a main-run job would restart the SSL pretraining from scratch.
- No image study exists yet (`studies/enc_pre/` holds `text.db`, `ocr.db` and the dimension study only), so image_tune is a first run, not a rerun. The five image tasks (recon and instance from ImageNet streaming, depth from NYU, vrd from GQA, semseg from ADE20K) are built lazily when the tuning stage starts; `depth` and the GQA zips are already on scratch, the others are downloaded then (can take hours; a task that cannot be prepared is skipped with a message and the stage goes on with fewer tasks).
Changes:
- `adopt_encoder_run.sh` (new; `DRY_RUN=1` first): checks that the chain's run lists the three vision stages and holds exactly one encoder file for each, that the main `weights/` has the text encoder, and that no encoder job is queued; copies the three encoders into `weights/` (cp to `.partial`, cmp, rename; identical files skipped, differing ones refused unless FORCE=1); backs up `enc_pre_progress.json` and adds the three stages to its `completed` list in pipeline order. Nothing is deleted, the chain's run directory stays as it is, a second run says there is nothing to do.
- `enc_pre.py`: `find_ssl_init_checkpoint()` (the lookup that was inline in `ImagePretrainWrapper`) and `strict_init()` / `ENC_PRE_STRICT_INIT=1` (default off = unchanged): with it set, a missing text encoder (`load_frozen_text_encoder`) or a missing SSL encoder (`ImagePretrainWrapper`) raises an error naming the folder instead of printing a warning and continuing on random weights.
- `enc_pre.sh` header: the commands (comment only; credentials untouched).
- Tests: `test_adopt_encoder_run.py` (14: dry run, copy and cmp, progress order and backup, nothing deleted, second run, unfinished chain, missing text encoder, missing encoder file, queue refusal, a different file of the same name, identical files; the SSL lookup order, strict off by default, strict errors for the text encoder and the SSL encoder). Dry run of the script against the real project state lists the three copies and the progress edit.
- Commands (cluster): `DRY_RUN=1 ./adopt_encoder_run.sh`, `./adopt_encoder_run.sh`, then `ENC_PRE_STRICT_INIT=1 sbatch --nodes=1 --gres=gpu:1 --time=12:00:00 enc_pre.sh` (image_tune; the Optuna search is single-process, so one GPU instead of the launcher's 5 nodes), and after reviewing the result `ENC_PRE_STRICT_INIT=1 sbatch enc_pre.sh` (image_train on 5 nodes).
- Not verified: the data builds of the five image tasks and a real tuning trial (nothing here can run them); GPU memory of the trials (batch sizes up to 32 are pruned on out-of-memory by the stage itself).

## Round 28 -- image_tune failed on a segmentation label out of range (job 4884329, 2026-10-22); fixed (2026-10-23)
What the log showed: the stage built its five tasks (recon 29,800 train, depth, instance 29,800, vrd 29,800 after extracting the GQA images in 2.6 min, semseg 20,010; 200 validation rows each), the encoder initialised from `vision_hires_adapt_encoder_latest_..._0010000.pt` and the text encoder loaded (the strict initialisation and the adoption worked), and trial 0 died after 2 minutes with a CUDA device-side assertion `nll_loss_forward_reduce_cuda_kernel_2d: t >= 0 && t < n_classes` that surfaced in `validate` -> `loss_acc` -> `acc.item()` (CUDA reports such faults asynchronously, so the line is not the cause). The Optuna study `image.db` holds one failed trial, which does not count towards the 12 and does not block a rerun.
Diagnosis (read-only, on the cached data): instance labels are 0 to 999 (1,000 classes) and the relation task's `pred_id` 0 to 196 (500 allowed): both fine. The segmentation labels are made by `annotation.convert("L").resize((g, g))` with g = 8: the default resample for mode L is bicubic, which interpolates CLASS IDS, so boundary pixels get ids that name no region and overshoot at sharp boundaries: 12 of 3,200 checked ADE20K rows came out with a label of 152 to 160 for a 151-class head, one of them (row 91) inside the 200 validation rows that every trial validates on. So every trial would have failed, and the same smoothing had also been corrupting the labels of every boundary patch, not only the rare overshoots.
Changes in `enc_pre.py`: `SemSegTask.collate` resizes with nearest-neighbour (`resample=0`), so labels are the original ids; new `check_labels(task, labels, num_classes)` raises a ValueError naming the task and the offending values on the CPU, used in the segmentation, instance and relation collates (an out-of-range label now fails with a clear Python error instead of a delayed CUDA assertion). `smoke_image_tune.py` (new): the image tasks on the real caches and real encoders for one training step and the validation rows of each task, nothing written (CPU or GPU); strict initialisation on by default. Tests: `test_enc_pre_image_tasks.py` (8: the range check, ids stay original and inside the range on a hard-edged annotation, the old resize really overshot, an impossible id fails on the CPU, instance and relation checks). No weights or progress were affected: the stage never trained.
- (2026-10-23) Verification of Round 28: `smoke_image_tune.sh` (new; 1 GPU, 1 h; `sbatch smoke_image_tune.sh [--tasks ...]`) runs `smoke_image_tune.py` on the cluster; a local run on the real caches was abandoned because reading the arrow caches over the network mount took more than 30 minutes for the first two tasks (and the mount dropped soon after, "Device not configured", until it was remounted; nothing had been written). `test_smoke_image_tune.py` (3) runs the script end to end on tiny synthetic caches of the five tasks with random encoders on the CPU: all five tasks run and the last line says ALL TASKS OK; a segmentation annotation with the impossible id 200 fails only the semseg line with the clear ValueError and exit status 1; a task subset can be chosen. All test files pass except the known `test_inat_pool_cache.py` environment errors. The local pandas overlay under the session scratchpad had lost files (temporary-folder cleaning) and was recreated.

## Round 29 -- image_tune and image_train finished; a domain probe for the vision encoders (2026-10-27)
**Results read first.** `image_tune` (job 4885907) finished all 12 trials after the segmentation-label fix: best trial 5, validation loss 2.5865 (batch 32, learning rate 1.25e-4, weight decay 0.0225, warmup 50, 2 decoder layers, 8 heads, dropout 0.1), saved to `studies/enc_pre/image_best_hparams.json`; the three best trials (2.59, 2.61, 2.80) share 2 layers, batch 32, dropout 0.1, learning rate about 1e-4 (the bottom of the search range, 1e-4 to 1e-3), while 3 to 4 layers with dropout 0 gave 3.5 to 4.2. `image_train` (job 4886674, `ENC_PRE_STRICT_INIT=1 sbatch --nodes=1 --gres=gpu:6 --time=12:00:00 enc_pre.sh`: 6 ranks, 725 steps per epoch, 2,175 in all) started from `vision_hires_adapt_encoder_latest_epoch_0000_batch_0010000.pt`, trained the five tasks (recon, depth, instance, vrd, semseg) at 128 pixels for 3 epochs and ended with validation loss 1.9361, 1.5955, **1.4979** (best = last, still falling by about 0.1 in the last epoch); per task at the end: recon accuracy about 0.96, depth about 0.997, semseg 0.6 to 0.69, instance and vrd noisy at 0.3 to 0.5 on small batches. Weights: `image_encoder_best_epoch_0002_complete_valLoss1.4979.pt` (and `latest`); `enc_pre_progress.json` lists every stage. No error in either log.

**Why a new probe.** The only quality measure of the vision encoders so far is CIFAR-10 at 32 pixels (`probe_linear.py`: hires encoder cls kNN 0.595, linear 0.752). Everything the encoder is pretrained on is natural-image data (SSL pools ImageNet-1k/21k, PASS, iNaturalist; the five `image_train` tasks), while the images the model has to read later are charts, diagrams, geometry figures and synthetic scenes (ChartQA, AI2D, ScienceQA, Geometry3K, CLEVR). Two further facts found while reading the code: `image_train` fine-tunes at `image_size` 128 while `image_to_text.py` feeds 224, and `image_to_text.py` has not been run (and still has the hazards fixed in the OCR stage: random start of combine / router / decoder, weight files deleted on any load error, no stage-0 decoder configuration, no smoke test; to be handled before it runs, after the OCR stage).

New `probe_domain.py` (+ `probe_domain.sh`, `test_probe_domain.py`, 21 tests): the same two readouts as `probe_linear.py` (cosine kNN k=20; L2 softmax regression on standardized features, L-BFGS; CLS token and mean patch token) on
- `charts`: six chart types drawn with PIL (bar, horizontal bar, line, area, scatter, pie) with random colours, sizes, grids and point counts;
- `geometry`: six line-drawn shapes (triangle, square, pentagon, hexagon, circle, trapezoid) with random rotation, size, stroke and optional vertex letters (both drawn at 256 pixels, no fonts or matplotlib, deterministic in the seed, balanced classes, train and test disjoint; I looked at a contact sheet of both);
- `scienceqa`: the real diagram / figure images of `derek-thomas/ScienceQA` (card license CC BY-SA 4.0) with the labels subject, topic and category (classes with under 30 training images dropped);
- `cifar10`: the natural-image control, built with `probe_linear.load_split` (same subset and seed), so the rows at `--sizes 224` must reproduce RUNS_CATALOG section 18 (hires 0.595 / 0.752 / 0.507 / 0.728); if they do not the pipeline differs.
`--sizes 128,224` evaluates every encoder at both resolutions; `--shots 10,50` adds few-shot rows (that many training images per class, mean of 3 draws), because with thousands of training images the synthetic tasks are easy even for a random encoder; the last table is each encoder's gain over `init` per task. The launcher's default encoders: `init`, the 100k, Gram-anchored and high-resolution SSL encoders and `image_encoder_best`. Reading: a large gain on cifar10 and a small one on charts / geometry / ScienceQA is a domain gap.
Verified locally (CPU, nothing written outside temporary folders): tests; the real entry point on random weights, on the real hires and `image_encoder_best` files (both load), on real ScienceQA rows from the hub and on the real CIFAR-10 copy, at 64 pixels with tiny sets (the numbers of those runs, test sets of 30 to 60 images, mean nothing). Not run on the cluster.
- (2026-10-27, Round 29 addendum) **The domain probe job 4888859 was cancelled by its 4-hour limit with no result** (it printed the dataset sizes and `===== input resolution 128 =====` and nothing more; the output of a size is printed only when all its encoders are done). My estimate of the run time (about 1 to 2 hours) was wrong and I could not tell from the log where the time went. Changes to `probe_domain.py`: every image is decoded and resized once per resolution and shared by all encoders (uint8 cache, exactly the float pipeline: test), the features and the kNN / linear readouts run on the GPU (device-aware copies of `probe_linear`'s two readouts, equal to the originals on the CPU: test; the first version ran 800 or so L-BFGS fits on the CPU), the log prints the time of every step and encoder, the JSON is rewritten after every encoder, and `--max-minutes` (the launcher passes 200) stops starting new encoders and writes what is done. `probe_domain.sh` runs 224 first, then 128. Not run on the cluster again yet; the cause of the slowness is not proven (the new timings will show it).
- (2026-10-27, Round 29 addendum 2) **The rewritten domain probe finished (job 4889070, 38 minutes: 21 at 224 px, 17 at 128 px; `probe_domain_results.json`, 180 rows, `partial: false`).** Pipeline check passed: the cifar10 rows at 224 reproduce `RUNS_CATALOG.md` section 18 (hires 0.595 / 0.753 / 0.508 / 0.728 against 0.595 / 0.752 / 0.507 / 0.728; Gram cls linear 0.762, patch linear 0.715). Why the first job (4888859) took more than 4 hours is still not established; the second ran in 38 minutes with the changes listed above. Reading and numbers: `RUNS_CATALOG.md` section 22. No code change.


## 2026-12-01 (no behaviour change): the default scratch root no longer names a cluster path
The module constant has no stage override, so it follows the environment variable `CLUSTER_SCRATCH` (set by `secrets.env` through the launchers), then a `scratch/` folder inside the project; the trailing slash is kept. See `CLEANUP_LOG.md` (2026-12-01, third pass).
