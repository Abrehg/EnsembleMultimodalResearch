"""
Text-to-text tuning/training for the ensemble multimodal research model.

Overview
--------
This script builds a text-in / text-out version of the project's
``MultimodalModel`` (models/OverallModel.py), similar in spirit to
dim_tune.py: the text encoder is a *frozen* copy of the encoder trained by
enc_pre.py, and only the trainable pipeline downstream of it (encoder
combination -> router -> text-output expert) is optimised. ``text_only=True``
already strips the vision/memory/reasoning/search branches out of the model,
leaving exactly encode -> combine -> router -> {eos, text_output}.

Pipeline (staged; stops for review after tune and after train_stage1, like
enc_pre.py):

    1. tune         -> Optuna search for training hyperparameters (on a
                       small subset of the compiled data, mixing every
                       source), then exit(0) for review. One shared search
                       used by both training stages below -- not split per
                       stage.
    2. train_stage1 -> full resumable training run restricted to
                       STAGE1_SOURCES (logi_glue/trivia_qa/nq_open --
                       short/closed-form answers), with checkpoints after
                       every optimizer step and after every completed
                       epoch. Stops for review once finished.
    3. train_stage2 -> full resumable training run restricted to
                       STAGE2_SOURCES (asqa/deepmind_math/minerva_math --
                       longer/harder generation), warm-started from
                       train_stage1's finished weights (see build_model's
                       fallback_prefix). Independently resumable and
                       independently epoch-counted from stage 1 (see
                       HYPERPARAMS["epochs_stage1"]/["epochs_stage2"]).

Data pipeline (CSV based, on scratch)
--------------------------------------
Every source task is normalised into rows of
``{input, target, source, aux}`` and written to a single compiled CSV, which
is shuffled once in full (interleaving every source) before being written to
disk -- this is the "inbuilt shuffling of the entire dataset" the rest of the
pipeline relies on. The compiled CSV is then split (stratified per source)
into train.csv / val.csv; the tuning stage further samples small subsets out
of those two files. Downloads are defensive: a source that cannot be
prepared is skipped with a warning, mirroring enc_pre.py.

``source`` drives which reward/metric function scores a prediction at
evaluation time (exact match for most tasks; ROUGE-L + short-answer
containment for ASQA -- see ``compute_reward_metric``).

Training objective ("reward")
------------------------------
Autoregressive generation in ``TextOutputExpert.forward`` samples tokens
(multinomial), which is not differentiable end-to-end. Exactly as dim_tune.py
already decided for this codebase, the trainable signal is therefore a
*teacher-forced* cross-entropy loss (a proxy for the exact-match / ROUGE
reward, which are informative metrics but not usable gradients from
scratch), computed via the expert's own recursive decoder
(``teacher_forced_forward``). Three small auxiliary terms are added on top,
each with a small coefficient (``HYPERPARAMS["reward"]``):

    * length penalty   -- proportional to target-token count. Proxied by the
      *teacher-forced target length* rather than an actual generated length,
      to stay cheap on every step (a free-run generation every step would be
      far too slow); this still shapes the training distribution toward
      concise answers over the course of training.
    * ponder-cost penalty -- the ACT halting module's accumulated recursive
      iterations for the forced pass (``expert._recursive_decode``'s second
      return value), normalised by the per-call recursion budget. This is
      the differentiable "number of iterations" signal.
    * Brier calibration loss -- ``((confidence - correctness) ** 2).mean()``
      computed *per token* (confidence = max softmax prob, correctness =
      detached argmax-vs-target match) rather than per sequence, so it stays
      differentiable and cheap every step. Sequence-level exact-match /
      ROUGE reward is tracked separately (non-differentiably) via periodic
      free-run generation in ``evaluate_rewards``, purely for logging.

Self-correction ("catch its own mistakes")
-------------------------------------------
With probability ``HYPERPARAMS["reward"]["self_correct_prob"]`` per training
row, ``self_correct_step`` lets the *current* model free-run generate its own
candidate answer (no_grad; sampling isn't differentiable), optionally
corrupts it with a single injected error (``corrupt_answer``), then trains
the model -- via a fresh, ordinary differentiable teacher-forced pass -- to
answer "yes"/"no" to "Is the proposed answer correct?". This is added to the
step loss with its own small coefficient.

Frozen encoder / half precision
--------------------------------
The frozen text encoder is loaded from enc_pre.py's best checkpoint (found
via ``find_weights("text_encoder", "best")``) and never receives gradients.
"Half quantized" is implemented as fp16 autocast around the encoder's forward
call (not a literal ``.half()`` weight conversion): TextEncoder's sinusoidal
position embedding is hardcoded fp32, so a real ``.half()`` would crash with
a dtype mismatch the first time it adds fp16 token embeddings to that fp32
tensor. Autocast gets the same reduced-precision compute/memory benefit on
CUDA without touching TextEncoder's internals, and the output is cast back
to fp32 before being handed to the (fp32) trainable pipeline.

Weights & greppability
-----------------------
enc_pre.py and this script share one project-level ``weights/`` directory
(not scratch) so both scripts' artifacts are retrievable from the same
place. Filenames follow enc_pre.py's convention exactly:

    {component}__{tag}__epoch{E}_batch{B}[_valloss{L}].pt
        component in {t2t_stage1_combine, t2t_stage1_router,
                      t2t_stage1_expert_registry, t2t_stage1_text_output,
                      t2t_stage2_combine, t2t_stage2_router,
                      t2t_stage2_expert_registry, t2t_stage2_text_output}
                     -- each training stage gets its own checkpoint
                     namespace (see STAGE1_SOURCES/STAGE2_SOURCES/
                     train_stage); stage 2 warm-starts from stage 1's
                     finished files but writes its own progress separately.
        tag       in {latest, best}

Every trainable component -- ``combine``, ``router``, ``expert_registry``,
``text_output`` -- gets its own standalone file via that module's own
``store_weights``/``load_weights``, directly loadable by another script the
same way ``text_encoder``/``text_output`` already are; there is no separate
resumable-wrapper file. Mid-run resume state (optimizer state, RNG,
epoch/batch/step counters) is instead an optional ``extra`` payload
embedded in ``t2t_expert_registry``'s *'latest' tag only* (see
ExpertRegistry.store_weights) -- 'best' always stays a clean, minimal
weights-only file. ``find_weights(component, tag)`` locates any of them by
glob + regex on the filename (mirrors enc_pre.py). At the end of training
the script prints the located best ``t2t_text_output`` file explicitly.

Both this script and enc_pre.py use the same warmup-then-cosine-decay LR
schedule (``make_lr_lambda``) so later optimizer steps make progressively
smaller changes as training approaches convergence.
"""

import argparse
import ast
import csv
import glob
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# This script lives in <project>/training_scripts/ (moved there on 2026-11-03, CHANGELOG_text_to_text.md Round 45); the project root, with models/, weights/, the progress files and
# stage0_winner.json, is its parent. The root modules it imports (dist_utils, text_escape, t2t_replay, ...) are found because the root is put on sys.path below.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
import text_escape       # the reversible unknown-token layer (CHANGELOG_text_escape.md); opt-in, see text_escape_settings()

# Bulk, regenerable data (compiled CSVs, HF cache) lives on scratch; small
# but load-bearing state for a multi-day staged run -- tuned hyperparameters,
# the Optuna study DB, stage progress, trained weights -- lives under the
# project directory on barn instead, since scratch filesystems are
# periodically purged and losing any of these would silently reset an
# in-progress pipeline (weights were already here; STUDY_DIR/PROGRESS_PATH
# moved off scratch for the same reason).
# T2T_SCRATCH_DIR points local (Mac) runs at the scratch mount. The default is the
# cluster path, which is unchanged for SLURM runs.
SCRATCH_DIR = os.environ.get("T2T_SCRATCH_DIR") or os.path.join(os.environ.get("CLUSTER_SCRATCH") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scratch"), "")
DATA_DIR = os.path.join(SCRATCH_DIR, "text_to_text_data")
# T2T_STATE_DIR / T2T_WEIGHTS_DIR move the progress files, the Optuna study and the weights (mock runs and tests use temporary folders;
# the defaults are the project folder and are unchanged).
STATE_DIR = os.environ.get("T2T_STATE_DIR", PROJECT_DIR)
STUDY_DIR = os.path.join(STATE_DIR, "studies", "text_to_text")
# All weight files live here on barn, never on scratch -- scratch is
# reserved strictly for datasets/HF cache (regenerable, and periodically
# purged). Every trainable component (combine/router/expert_registry/
# text_output) gets its own standalone file here; there is no separate
# resumable-wrapper file to go missing or land in the wrong place (see
# save_checkpoint's docstring for how mid-run resume state is carried
# instead).
WEIGHTS_DIR = os.environ.get("T2T_WEIGHTS_DIR", os.path.join(PROJECT_DIR, "weights"))
HF_CACHE = os.path.join(DATA_DIR, "hf_cache")

def parse_run_tag(raw):
    """T2T_RUN_TAG: '' (the default, nothing changes) or a short name like 'long'. A tag gives a run its own CSVs, progress file and
    stage-1/2 checkpoint prefixes, so a second run on regenerated data cannot overwrite the first run's data or weights.
    Returns the suffix ('' or '_long')."""
    tag = (raw or "").strip()
    if not tag:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9-]{1,24}", tag):
        raise ValueError(f"T2T_RUN_TAG={raw!r}: use 1 to 24 letters, digits or '-' (no underscore, so it cannot be confused with a file part)")
    return "_" + tag


RUN_SUFFIX = parse_run_tag(os.environ.get("T2T_RUN_TAG", ""))
# T2T_STAGE2_TAG: a branch of stage 2 only. Stage 2 trains and writes its own `t2t_stage2<run tag><stage-2 tag>` weights and progress
# file, warm-starting from the run's shared stage-1 weights, so several stage-2 variants (for example T2T_DECODER_LAYERS=1, 2 and 4)
# can run from one stage-1 result without resuming from or overwriting each other.
STAGE2_SUFFIX = parse_run_tag(os.environ.get("T2T_STAGE2_TAG", ""))
# T2T_STAGE1_TAG: a branch of stage 1 (for example a continuation of a finished stage 1 with its own checkpoint selection): it writes
# `t2t_stage1<run tag><stage-1 tag>` weights and its own progress file, and starts from T2T_STAGE1_INIT_PREFIX instead of stage 0. A
# stage 2 run with the same T2T_STAGE1_TAG warm-starts from that branch (its own weights are `t2t_stage2<run tag><stage-1 tag><stage-2 tag>`).
STAGE1_SUFFIX = parse_run_tag(os.environ.get("T2T_STAGE1_TAG", ""))
STAGE1_INIT_PREFIX = os.environ.get("T2T_STAGE1_INIT_PREFIX") or None
# T2T_STAGE2_INIT_PREFIX: start stage 2 from another stage-2 run's weights (for example t2t_stage2_long_p1) instead of from the stage-1 weights.
# For extending a finished stage 2 as a branch (T2T_STAGE2_TAG=<new tag>): the branch writes its own weights and progress, measures the starting
# weights first (T2T_EARLY_STOP_PATIENCE or T2T_VAL_BASELINE) and only keeps a 'best' that beats them. A missing file stops the run.
STAGE2_INIT_PREFIX = os.environ.get("T2T_STAGE2_INIT_PREFIX") or None
# --- Wider stage 2 (CHANGELOG_text_to_text.md, Round 28). Every variable is opt-in; with none set nothing below changes anything. ---
# T2T_EXTEND_FROM=<tag>: build the tagged dataset (T2T_RUN_TAG) as an EXTENSION of another tagged dataset: its train/val rows are copied with their
# split unchanged (so no row the base stage 1 trained on can land in the new validation set) and only the new sources (WIDE_LOADERS) are fetched.
# The extension records "extends" in its .meta.json, and later stages on the tag (no variable typed again) start stage 2 from the base tag's stage-1
# weights and treat the base tag's finished stage 1 as done.
EXTEND_SUFFIX = parse_run_tag(os.environ.get("T2T_EXTEND_FROM", ""))
if EXTEND_SUFFIX and (not RUN_SUFFIX or EXTEND_SUFFIX == RUN_SUFFIX or STAGE1_SUFFIX):
    raise ValueError("T2T_EXTEND_FROM needs T2T_RUN_TAG set to a different tag (the new dataset) and no T2T_STAGE1_TAG")
# T2T_STAGE2_SET=wide: stage 2 trains on STAGE2_SOURCES plus WIDE_SOURCES (also recorded in the dataset's meta and adopted from it when unset).
STAGE2_SET_ENV = os.environ.get("T2T_STAGE2_SET", "").strip()
if STAGE2_SET_ENV not in ("", "wide"):
    raise ValueError(f"T2T_STAGE2_SET must be empty or 'wide', got {STAGE2_SET_ENV!r}")
# T2T_RL_MAX_TARGET_TOKENS=n: training rows whose target is longer than n tokens skip the sampled-generation (REINFORCE) term and train
# supervised only (weight 1.0). Unset = every row gets the term, as before. Long worked-solution targets make that generation the main cost.
def parse_rl_max_target_tokens(raw):
    raw = (raw or "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"T2T_RL_MAX_TARGET_TOKENS must be a positive integer, got {raw!r}")
    return int(raw)


RL_MAX_TARGET_TOKENS = parse_rl_max_target_tokens(os.environ.get("T2T_RL_MAX_TARGET_TOKENS"))


# T2T_CKPT_MAX_FAILS=n (default 0 = off, as before): save_checkpoint swallows a save that fails after its own retries (a flaky GPFS write must not kill a
# job) -- but when the cause is a full disk or an exhausted quota, every later save fails too and the job trains for its whole time limit without writing
# anything (job 4889111, 2026-10-28: 12 epochs, 18 hours, nothing saved after the first checkpoint). With n > 0, the n-th CONSECUTIVE failed save
# raises instead, so the job ends within n checkpoint intervals and the log says why.
# T2T_CKPT_PREFLIGHT_GB=g (default 0 = off): before training, rank 0 writes and fsyncs g gigabytes into the weights folder and removes them again, so a quota
# that cannot hold a checkpoint stops the job in its first minute (statvfs does not show a GPFS quota; writing real bytes does). A stage-2 checkpoint set of a
# 4-layer decoder is about 4 GB and a save needs the old set and the new one, so 12 is a sensible value.
def parse_nonneg_number(name, raw, integer=False):
    raw = (raw or "").strip()
    if not raw:
        return 0
    try:
        val = int(raw) if integer else float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative {'integer' if integer else 'number'}, got {raw!r}")
    if val < 0:
        raise ValueError(f"{name} must be a non-negative {'integer' if integer else 'number'}, got {raw!r}")
    return val


CKPT_MAX_FAILS = parse_nonneg_number("T2T_CKPT_MAX_FAILS", os.environ.get("T2T_CKPT_MAX_FAILS"), integer=True)
CKPT_PREFLIGHT_GB = parse_nonneg_number("T2T_CKPT_PREFLIGHT_GB", os.environ.get("T2T_CKPT_PREFLIGHT_GB"))
# Outcome of this process's save_checkpoint calls (rank 0 only saves): consecutive failures since the last success, and the total.
CKPT_STATE = {"consecutive": 0, "total": 0}
# T2T_WIDE_FULL=1 (with T2T_EXTEND_FROM, at build time only): build the wide dataset from EVERY row of each source that fits, not the capped selection of
# the first build: no row caps (Orca-Math 200k instead of 40k, XSum 204k instead of 10k), longer target caps (FULL_TARGET_CAPS: Orca-Math 512 tokens
# keeps 90% of its rows, 32% at 192) and MATH levels 1 to 5. The caps used are recorded in the dataset's meta ("target_caps") and adopted by every
# later stage, so only the build needs the variable.
WIDE_FULL = os.environ.get("T2T_WIDE_FULL", "").strip() == "1"


def parse_math_levels(raw, default):
    raw = (raw or "").strip()
    levels = [int(x) for x in raw.split(",") if x.strip()] if raw else list(default)
    if not levels or any(l < 1 or l > 5 for l in levels):
        raise ValueError(f"T2T_MATH_LEVELS must list levels between 1 and 5, got {raw!r}")
    return sorted(set(levels))


MATH_LEVELS = parse_math_levels(os.environ.get("T2T_MATH_LEVELS"), (1, 2, 3, 4, 5) if WIDE_FULL else (1, 2, 3))


def parse_epoch_windows(raw):
    """T2T_EPOCH_WINDOWS='{"xsum": 60000}': each epoch trains on a new window of at most that many rows of the named source(s), cycling through the
    whole pool over the epochs (resume-safe: the window is a function of the epoch). {} when unset."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    spec = json.loads(raw)
    if not isinstance(spec, dict) or not spec or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in spec.values()):
        raise ValueError(f"T2T_EPOCH_WINDOWS must be a JSON object {{source: rows per epoch}} with positive integers, got {raw!r}")
    return {str(k): int(v) for k, v in spec.items()}


EPOCH_WINDOWS = parse_epoch_windows(os.environ.get("T2T_EPOCH_WINDOWS"))
PROGRESS_PATH = os.path.join(STATE_DIR, f"text_to_text_progress{RUN_SUFFIX}{STAGE1_SUFFIX}{STAGE2_SUFFIX}.json")
BASE_PROGRESS_PATH = os.path.join(STATE_DIR, "text_to_text_progress.json")   # a tagged run starts from this one's tune / screen marks
RUN_PROGRESS_PATH = os.path.join(STATE_DIR, f"text_to_text_progress{RUN_SUFFIX}.json")   # a stage-1 branch starts from the run's marks
S1_PROGRESS_PATH = os.path.join(STATE_DIR, f"text_to_text_progress{RUN_SUFFIX}{STAGE1_SUFFIX}.json")   # a stage-2 branch starts from this
STAGE1_PREFIX = "t2t_stage1" + RUN_SUFFIX + STAGE1_SUFFIX
STAGE2_PREFIX = "t2t_stage2" + RUN_SUFFIX + STAGE1_SUFFIX + STAGE2_SUFFIX

COMPILED_CSV = os.path.join(DATA_DIR, f"compiled{RUN_SUFFIX}.csv")
COMPILED_META = os.path.join(DATA_DIR, f"compiled{RUN_SUFFIX}.meta.json")
TRAIN_CSV = os.path.join(DATA_DIR, f"train{RUN_SUFFIX}.csv")
VAL_CSV = os.path.join(DATA_DIR, f"val{RUN_SUFFIX}.csv")
CSV_FIELDS = ["input", "target", "source", "aux"]

TOKENIZER_PATH = os.path.join(MODELS_DIR, "Encoders", "multimodal_bpe.model")

# --------------------------------------------------------------------------- #
# What the tagged dataset recorded beside itself (compiled<tag>.meta.json), and the opt-in text layer
# --------------------------------------------------------------------------- #
_MANIFEST = {}


def dataset_manifest():
    """The tagged dataset's .meta.json as a dict ({} when there is none: the untagged and the 'long' datasets record no 'extends',
    'stage2_set' or 'text_escape'). Read once per process; reset_dataset_manifest() after the file is (re)written."""
    if "meta" not in _MANIFEST:
        data = {}
        if os.path.isfile(COMPILED_META):
            try:
                with open(COMPILED_META) as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
        _MANIFEST["meta"] = data
    return _MANIFEST["meta"]


def reset_dataset_manifest():
    _MANIFEST.clear()


def effective_extend_suffix():
    """'_long' when this dataset extends the 'long' one, from T2T_EXTEND_FROM or from the dataset's own meta; '' otherwise."""
    return EXTEND_SUFFIX or parse_run_tag(dataset_manifest().get("extends", ""))


def stage2_set():
    """'wide' when stage 2 trains on WIDE_SOURCES as well (T2T_STAGE2_SET or the dataset's meta), else ''."""
    return STAGE2_SET_ENV or dataset_manifest().get("stage2_set", "") or ""


def stage2_sources():
    return STAGE2_SOURCES | WIDE_SOURCES if stage2_set() == "wide" else STAGE2_SOURCES


def text_escape_settings():
    """None (the layer is off) or {'version': 'v1', 'digits': bool}. T2T_TEXT_ESCAPE=1 turns it on (T2T_TEXT_ESCAPE_DIGITS=1 adds the digit arm),
    =0 forces it off; unset adopts what the dataset's meta recorded, so a stage on a tagged dataset needs no variable typed again."""
    raw = os.environ.get("T2T_TEXT_ESCAPE", "").strip()
    digits = os.environ.get("T2T_TEXT_ESCAPE_DIGITS", "").strip() == "1"
    if raw not in ("", "0", "1"):
        raise ValueError(f"T2T_TEXT_ESCAPE must be 0 or 1, got {raw!r}")
    if digits and raw != "1":
        raise ValueError("T2T_TEXT_ESCAPE_DIGITS=1 needs T2T_TEXT_ESCAPE=1")
    if raw == "1":
        return text_escape.settings_record(digits)
    if raw == "0":
        return None
    return dataset_manifest().get("text_escape") or None


def digit_mode():
    settings = text_escape_settings()
    return bool(settings and settings.get("digits"))


def escape_text(text, settings=None):
    settings = text_escape_settings() if settings is None else settings
    return text_escape.escape(text, digits=settings["digits"]) if settings else text


def escape_aux(aux, settings=None):
    settings = text_escape_settings() if settings is None else settings
    return text_escape.escape_aliases(aux, digits=settings["digits"]) if settings else aux


def display_text(text):
    """Text as a person should read it: the escape layer undone when it is on. Only for logs and user-facing output."""
    return text_escape.unescape(text) if (text and text_escape_settings()) else text


def wide_target_caps():
    """The token caps of the wide sources: the ones recorded in the dataset's meta (a T2T_WIDE_FULL build records its own, and every later stage
    adopts them), else FULL_TARGET_CAPS while building with T2T_WIDE_FULL=1, else WIDE_TARGET_CAPS."""
    recorded = dataset_manifest().get("target_caps")
    if recorded:
        return {**WIDE_TARGET_CAPS, **recorded}
    return FULL_TARGET_CAPS if WIDE_FULL else WIDE_TARGET_CAPS


def text_escape_marker_path(prefix):
    return os.path.join(WEIGHTS_DIR, f"{prefix}_text_escape.json")


def write_text_escape_marker(prefix):
    """Beside a stage's weights: the text-layer setting they were trained under (later stages and the evaluation read it and refuse a mismatch).
    Returns the path, or None when the layer is off (no marker: weights trained without it are the unmarked ones)."""
    settings = text_escape_settings()
    if not settings:
        return None
    path = text_escape_marker_path(prefix)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(settings, f)
    os.replace(tmp, path)
    return path


def read_text_escape_marker(prefix):
    path = text_escape_marker_path(prefix)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


DIGIT_CAP_SCALE = 1.75      # a digit-split number takes up to about 1.7x the tokens (measured on GSM8K); target caps of the wide sources grow with it
DIGIT_CAP_SCALE_OTHER = 1.3  # asqa's long answers hold few numbers: its cap grows less in the digit arm (a cut target teaches a false early stop)


def target_cap_for(source, default=None):
    """The token cap of a source's targets: its entry in max_target_len_overrides (grown for the digit arm), else `default`,
    else the global max_target_len. One place for what used to be four dictionary lookups."""
    cap = HYPERPARAMS["global"]["max_target_len_overrides"].get(source) if source else None
    if cap is None and source in WIDE_TARGET_CAPS:
        cap = wide_target_caps()[source]
    if cap is not None and digit_mode():
        cap = int(math.ceil(cap * (DIGIT_CAP_SCALE if source in WIDE_TARGET_CAPS else DIGIT_CAP_SCALE_OTHER)))
    if cap is not None:
        return cap
    return default if default is not None else HYPERPARAMS["global"]["max_target_len"]

# SentencePiece special ids (see TextEncoder / spm training).
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


# =========================================================================== #
# HYPERPARAMETERS  (everything tunable lives here, for easy visibility)
# =========================================================================== #
HYPERPARAMS = {
    "global": {
        "d_model": 1024,
        "seed": 42,
        "max_input_len": 96,             # word cap applied when compiling CSV rows
        "max_target_len": 32,            # token cap for teacher-forced targets
        # asqa's target is a full long-form paragraph answer (see load_asqa),
        # not a short factoid string like every other source -- capping it at
        # the same 32 tokens as everything else truncates it mid-sentence
        # *and* (via encode_target always appending EOS_ID right after
        # truncating) actively teaches the model to stop there, i.e. a false
        # early-EOS signal, not just lost information. Other sources' true
        # answers are already well under 32 tokens, so this only raises cost
        # for the one task that actually needs it.
        # 128 still cut 20.1% of asqa's training targets (median 90 tokens, p90 157, p99 246) and so taught a false early stop on
        # one in five of them; 256 cuts 0.8% (CHANGELOG_text_to_text.md, Round 23). Generating up to 256 tokens per row (free-run
        # eval, the REINFORCE term) needs the decoder's KV cache: it switches on by itself above 48 tokens (TextOutput.py).
        "max_target_len_overrides": {"asqa": 256},
        "val_fraction": 0.05,            # per-source holdout fraction
        "tune_train_subset": 4000,       # rows sampled from train.csv for tuning
        "tune_val_subset": 800,          # rows sampled from val.csv for tuning
        "checkpoint_every_batches": 1,   # save 'latest' after every optimizer step
        "eval_every_batches": 300,       # run full validation every N optimizer steps
        "half_precision_encoder": True,  # fp16-autocast the frozen text encoder on CUDA
        # Only a running 'latest' and 'best' checkpoint are ever kept per
        # component (see save_checkpoint), bounding disk usage by a small
        # constant regardless of run length.
    },

    "reward": {
        "task_loss_coef": 1.0,
        "length_penalty_coef": 0.01,
        "ponder_cost_coef": 0.01,
        # Scheduled (see scheduled_coef/compute_task_loss's brier_coef
        # param), not flat -- per user direction: calibration pressure
        # should start small (the model is mostly wrong about everything
        # early on; a strong Brier penalty there just punishes necessary
        # uncertainty) and grow substantial by the same training-progress
        # point the RL blend's own share does, once there's something
        # real to be calibrated about. Replaces the old flat "brier_coef"
        # (was 0.05) -- see the 4-candidate offline comparison this was
        # tested against (HYPERPARAMS["reward"]'s composite-complexity
        # postmortem) for why a flat mid-value wasn't kept as-is.
        # Ramp horizon for brier/blank_answer_penalty/repetition_penalty/
        # content_closeness below, decoupled from the full stage's
        # total_steps (~68,700 for a 50-epoch stage-1 run) -- see
        # scheduled_coef's call site in train_stage. Added after a real run
        # (slurm-4752878) showed unique_pred_fraction already pinned at its
        # collapse floor at the very first validation (step 2400), while
        # these coefficients were still ~2-4% of their _end value at that
        # point (CE dominated them 100-2000x). Sharing total_steps meant
        # every prior offline verification of these coefficients also
        # ramped them to _end almost immediately (a short toy run's own
        # total_steps is small), so a toy test's "no permanent lock-in"
        # never actually exercised the real run's near-_start danger
        # window -- this value is a placeholder (no earlier log survived
        # to pin the true lock-in step precisely) and should be revisited
        # if a future run's own early validations narrow it further.
        "anti_collapse_ramp_steps": 3000,
        "brier_coef_start": 0.01,
        "brier_coef_end": 0.3,
        "self_correct_coef": 0.2,
        "self_correct_prob": 0.15,
        # Probability of replacing the teacher-forcing prefix with the
        # model's own no_grad free-run greedy rollout (see
        # _scheduled_sampling_tgt_in/compute_task_loss) -- exposes the
        # supervised loss to the model's own drift, which nothing else in
        # this composite does (everything else is teacher-forced on the
        # true gold prefix). Raised 0.2 -> 0.35 after a real run
        # (slurm-4752878) showed repetition_penalty/content_closeness_term
        # essentially never observing the model's actual free-run failure
        # modes (e.g. a token repeated to max_target_len) at the old rate --
        # the gold prefix almost never contains that pattern, so only this
        # probability's fraction of steps could ever expose it. This is the
        # one lever giving the loss composite real free-run exposure that
        # isn't diluted by anti_collapse_ramp_steps/total_steps at all.
        "scheduled_sampling_prob": 0.35,
        # ---- Degenerate-output penalties (see compute_task_loss) --------- #
        # Discovered via evaluate_rewards' sample logging: free-run greedy
        # generation was collapsing to either an empty answer (immediate
        # EOS) or a single token repeated until the length cap, in both
        # cases scoring 0 reward regardless of how good val_loss looked.
        # Both terms are computed from the same teacher-forced logits
        # already available in compute_task_loss -- no extra forward pass.
        # Scheduled (see scheduled_coef), same reasoning as brier_coef_start/
        # _end above, generalized: the 4-candidate offline comparison found
        # that ramping brier + these three shaping terms all up together
        # from a low start (candidate C) was the only configuration that
        # showed a real, reproducible improvement over every term sitting
        # at full strength from step 0 (candidate A, what slurm-4722503
        # actually ran) -- better final logi_glue precision (0.31 vs ~0.10)
        # despite an identical-looking aggregate reward and identical
        # logged sample predictions, meaning C converged to a policy that
        # guesses less indiscriminately on the *other* rows in the eval
        # sample. Values below are candidate C's tested starting points;
        # a follow-up sweep (per the user's "maybe not starting low
        # enough" hypothesis) is testing lower starts still -- see that
        # sweep's results before assuming these particular numbers are
        # final.
        "blank_answer_penalty_coef_start": 0.2,
        "blank_answer_penalty_coef_end": 1.0,
        # Token ids whose position-0 probability counts as a blank output (see
        # compute_task_loss's blank penalty). All three decode to '' -- verified
        # against models/Encoders/multimodal_bpe.model. Overridable per run
        # (collapse_fix_harness.py's HARNESS_BLANK_IDS=eos) so the widened
        # penalty can be A/B-tested against the original EOS-only version: the
        # widened penalty was added in slurm-4829926's predecessor round, and
        # that run then collapsed at step 300 (state 0.94/0.89) where the
        # EOS-only pool-off run did not (0.11/0.00, same seed). Not yet shown
        # to be causal (one seed), so it stays switchable.
        "blank_penalty_ids": (PAD_ID, BOS_ID, EOS_ID),
        "repetition_penalty_coef_start": 0.1,
        "repetition_penalty_coef_end": 0.6,
        # Small and deliberately so ("the rest of the reward is used for
        # using the correct word") -- see compute_task_loss's comment.
        # text_to_text.py only: not ported to ocr_to_text.py/
        # image_to_text.py/reasoning_to_text.py, which warm-start their own
        # text_output expert from an already-working one and shouldn't have
        # this still-experimental shaping term pulled in underneath them.
        "length_closeness_coef": 0.15,
        # Gates length_closeness_term to rows the model is already mostly
        # getting right under teacher forcing (see compute_task_loss) --
        # without this, a fixed short wrong output (e.g. constant "True")
        # scores this term well on any row with a short gold answer,
        # regardless of content. Diagnosed as one of two mechanisms behind
        # a real training run's collapse to constant "True" output (the
        # other being an uncalibrated shared RL baseline, see
        # rl_baseline_momentum below) -- see slurm-4631350 postmortem.
        "length_closeness_gate_threshold": 0.5,
        # Bounded ([0,1], linear), unlike CE's unbounded log penalty -- see
        # compute_task_loss's comment. text_to_text.py only, same scoping
        # rationale as length_closeness_coef above.
        #
        # Raised 0.2 -> 1.0 (task_loss_coef's own scale) after slurm-4671175's
        # postmortem: even with the salience-gate fix holding (see
        # salience_diversity_coef below) and koleo_coef preventing state
        # collapse, trivia_qa/nq_open still plateaued hard around a ~0.88
        # content-closeness value (near-zero probability on the actual
        # correct token) for the entire real run, while logi_glue kept
        # improving steadily. Offline root-causing (real data, toy encoder,
        # 2000-step runs) tested three candidate fixes against this exact
        # plateau: this coefficient boost (content_closeness_coef +
        # blank_answer_penalty_coef both raised to 1.0) bought a real but
        # modest ~4% improvement; a logi_glue-only curriculum warm-up before
        # introducing trivia_qa/nq_open bought none; and 4x model width
        # (d_model 64->256) also bought only ~4%. The real driver, confirmed
        # via SentencePiece tokenization stats on 500 real rows per source:
        # logi_glue repeats ~46 distinct answers thousands of times each
        # across its rows, while trivia_qa/nq_open's answers are 97%+ unique
        # (486/500 and 492/500 distinct in-sample) -- a single-exposure,
        # closed-book fact-recall problem, not a small-label classification
        # problem, and not something loss weighting/curriculum/toy-scale
        # capacity can manufacture repeated exposure for. This coefficient
        # bump is kept anyway (free, real, no downside observed in any of
        # the above runs) but is not expected to fully resolve
        # trivia_qa/nq_open on its own -- that needs real-scale evidence
        # (real pretrained encoder, full ~34,500-step run) that offline
        # testing can't cheaply substitute for, since the one real run with
        # this scale (slurm-4671175) had its salience gate dead for 46 of
        # its 50 epochs. Watch trivia_qa/nq_open reward specifically over
        # the next real restart, now that the gate fix is in place for the
        # entire run.
        # Scheduled -- see blank_answer_penalty_coef_start's comment just
        # above for the full rationale (this term ramps in sync with it,
        # brier_coef, and repetition_penalty_coef, all sharing scheduled_coef's
        # progress fraction).
        "content_closeness_coef_start": 0.2,
        "content_closeness_coef_end": 1.0,
        # Koleo-style repulsion on the decoder's own first-token output
        # distribution (see decoder_diversity_loss) -- root-cause fix for a
        # third distinct flavor of the same collapse this file keeps
        # finding: slurm-4695121 (gate fix + koleo + the content-closeness/
        # blank-penalty boost above, all active and healthy) still
        # collapsed to unconditionally predicting the single word "The" for
        # every source, starting ~85% through a 50-epoch run. Unlike prior
        # fixes (each patching the specific shortcut just observed), this
        # targets the category directly: emitting the same output
        # regardless of input becomes expensive in general, not just for
        # whichever token currently happens to be cheapest. Starting value,
        # not yet offline-verified at the scale that caught the "The"
        # collapse (see the module's offline-verification methodology).
        "decoder_diversity_coef": 0.5,
        # Rolling-history size decoder_diversity_loss compares each row
        # against (see its docstring for why a rolling buffer instead of a
        # live batch) -- bigger than batch_size so it accumulates broader
        # cross-source coverage than a single optimizer step's batch would.
        "decoder_diversity_buffer_size": 32,
        # P2.2 (an earlier planning note):
        # decoder_diversity_batch_contrastive_loss's weight -- the missing
        # "positive pull" counterpart to decoder_diversity_coef's pure
        # history-repulsion. Added after slurm-4772416 (P1.1/P1.2 alone, a
        # real 8,000-step GPU run) showed unique_pred_fraction pinned at its
        # 0.005 collapse floor across all 26 validation checkpoints,
        # including the entire second half of the run where every scheduled
        # anti-collapse coefficient was already at full strength -- direct
        # confirmation that repulsion-only wasn't escaping the collapse, only
        # relocating it (the catalog of distinct degenerate output strings
        # grew over that run instead of shrinking). Starting value, not yet
        # offline-verified -- this needs its own harness run before a real
        # cluster commit, same as every prior anti-collapse mechanism in
        # this file.
        "decoder_diversity_contrastive_coef": 0.5,
        # Offline-test variant (default OFF). Batch-level penalty on the probability
        # the batch puts on its shared first-token mode; see decoder_mode_mass_loss.
        # Set via T2T_MODE_MASS_COEF so the cluster default is unchanged.
        "mode_mass_coef": float(os.environ.get("T2T_MODE_MASS_COEF", "0.0")),
        # Standard supervised-contrastive temperature (Khosla et al. 2020) --
        # lower sharpens the softmax over cosine similarities (stronger
        # gradient near-ties, more aggressive push/pull), higher softens it.
        # 0.1 is the commonly-used default in that literature; not yet tuned
        # for this specific setting.
        "decoder_diversity_contrastive_temperature": 0.1,
        # ---- Scheduled supervised/RL blend (see t2t_rl_term/_schedule_weights) -- #
        # RL's share ramps from 0 up to this ceiling over training progress,
        # supervised always the strict complement (1 - rl_w) -- deliberately
        # capped well below reasoning_to_text.py's 100% (this stage should
        # never fully hand over to RL), per explicit instruction: 25-50% range.
        # Lowered from 0.35 after the slurm-4631350 collapse postmortem --
        # RL's uncorrected share climbing that high, combined with a
        # per-source-uncalibrated baseline (now fixed, see rl_baselines in
        # train()) and the ungated length-closeness term above, is part of
        # why the collapse locked in and never recovered.
        "rl_ceiling": 0.20,
        # Per-source moving-average baselines (see train()'s rl_baselines
        # dict) share this same momentum -- previously a single global
        # scalar blended 5 near-always-0-reward tasks with logi_glue's
        # real signal, letting logi_glue's REINFORCE gradient dominate the
        # one shared generation policy. Now tracked independently per
        # source so each task's advantage is calibrated against its own
        # reward distribution.
        "rl_baseline_momentum": 0.9,
        # Entropy bonus on the RL term (see t2t_rl_term/TextOutput.forward's
        # return_entropy) -- discourages the sampled generation policy from
        # collapsing to a near-deterministic output distribution, the
        # proximate mechanism of the slurm-4631350 "always True" collapse.
        # Same scale as this file's other auxiliary coefficients.
        "entropy_coef": 0.02,
        # Anti-collapse regularizer on `state` (see koleo_loss) -- root-cause
        # fix for the same "always True" collapse, found after the salience-gate
        # and LinearAttentionBlock fixes (both real, both necessary) still
        # weren't sufficient: state's pooled representation was collapsing
        # toward a near-identical direction across every input during real
        # training, regardless of any decoder-side mechanism tried (masking,
        # self-attention blocking, cosine attention, boosted cross-attention
        # LR, direct injection -- nine variants tested offline, none worked).
        # koleo_loss (Sablayrolles et al. 2018, already used/validated in
        # enc_pre.py's vision SSL pretraining) pushes a batch of state's pooled
        # representations apart directly, addressing the collapse at its
        # source instead of trying to extract a shrinking signal downstream.
        # Verified offline over 4800 real rows with the real, unmodified loss
        # composite: state cosine stayed bounded (never approached the ~0.99+
        # collapse), free-run predictions showed sustained differentiation
        # (avg 2.45/3 unique vs. a flat 1.0/3 without this term), and task loss
        # dropped steadily throughout -- this coefficient matches what was
        # verified.
        "koleo_coef": 1.0,
        # Direct anti-collapse regularizer on combine.encoder's own
        # pre-pooling output (see encoder_koleo_loss/encode_to_state's
        # return_encoder_memory) -- added after a real harness run
        # (slurm-4800583) showed state collapse repeatedly relapsing well
        # after the ReZero architecture fix landed, even while the new
        # gates stayed small throughout (gate_scale_summary), pointing at
        # the underlying layer weights drifting toward a collapse-inducing
        # direction with nothing acting directly on them -- koleo_coef
        # above only ever regularizes the FINAL pooled state, several
        # layers downstream. Matches koleo_coef's own value as a starting
        # point (same loss shape, no existing data yet to justify a
        # different weight) -- revisit once a verification run's own
        # encoder_koleo metric establishes healthy vs. collapsed ranges for
        # this specific tensor the way koleo_loss's docstring already does
        # for the final state.
        "encoder_koleo_coef": 1.0,
        # Direct anti-collapse regularizer on combine.pool's own output
        # (AdaptiveAttentionPooling's `combined`/`latents`, pre-router) --
        # added after a real harness run (slurm-4829152, the first real run
        # with encoder_koleo_coef active) showed encoder_koleo itself
        # genuinely settle into a healthy range (-0.1 to -0.3) for a long
        # stretch (~step 4200-7000) -- confirming that term works -- while
        # state_sim_within/across STILL showed full collapse at some of
        # those exact same checkpoints (e.g. step 5100). With the encoder
        # itself confirmed healthy, the remaining collapse has nowhere left
        # to hide except combine.pool or router -- exactly the two modules
        # that got the architectural ReZero fix but never got their own
        # direct training-time diversity pressure, same gap encoder_koleo_coef
        # already closed for the encoder specifically.
        #
        # DISABLED (0.0) after slurm-4829741 regressed relative to slurm-4829152.
        # While the router's gate is small (state_rezero ~0, steps <= ~1000),
        # state == combined up to a scale, so pool_koleo was numerically the
        # same loss as koleo_coef's term: mean |koleo - pool_koleo| was 0.016
        # over steps <= 1000 vs 0.12 after. Enabling it doubled the effective
        # koleo pressure on the pooled representation right where the
        # regression appeared (state koleo at step 300 went +0.52 vs -0.16 in
        # the prior run). The term is kept computed and logged as a
        # diagnostic (its value still reports pooled geometry), but its
        # gradient is zeroed. Re-enable only if it's made genuinely
        # independent of the state path (e.g. a pooling-specific objective).
        "pool_koleo_coef": 0.0,
        # Anti-collapse regularizers on combine's raw salience logits (see
        # salience_diversity_loss/salience_margin_loss) -- koleo_coef alone
        # wasn't sufficient either: the real slurm-4671175 restart (koleo
        # active the whole run) still collapsed, with gate_salience_mean
        # pinned at exactly 1.0 for ~4 epochs then exactly salience_floor
        # (0.1) for the remaining 46, never recovering. koleo operates on
        # L2-normalized pooled state, so a salience gate collapsed to the
        # *same* value for every token/example is invisible to it (a shared
        # scale factor cancels under normalization) while still crushing the
        # actual signal reaching the decoder. These two terms regularize the
        # gate directly instead. Small/secondary, same scale as entropy_coef
        # -- exact values from offline verification, not guessed.
        "salience_diversity_coef": 0.05,
        "salience_margin_coef": 0.01,
    },

    # Split into two per-stage constants (was a single "epochs": 50, bumped
    # from 15 after the slurm-4631350 collapse postmortem -- see
    # train_stage/run_stages) once training itself was split into two
    # independently-stoppable stages (STAGE1_SOURCES/STAGE2_SOURCES): stage 1
    # (logi_glue/trivia_qa/nq_open, short/closed-form) and stage 2
    # (asqa/deepmind_math/minerva_math, "more complicated and longer"
    # generation) each get their own hand-set epoch count rather than sharing
    # one value, since they cover different row counts and different
    # difficulty. Both default to the same 50 the combined run used; not
    # necessarily the same wall-clock/step budget per stage even though the
    # number matches (stage 1's logi_glue is uncapped, unlike every stage-2
    # source). Wall-clock confirmed not a constraint by the user.
    "epochs_stage1": 50,
    "epochs_stage2": 50,
    # Bumped alongside the widened learning_rate range below -- a 3x wider
    # log-uniform range needs proportionally more trials to actually get
    # sampled/explored, not just a wider nominal bound (see search_space's
    # comment for the full "why widen" reasoning).
    "tune_trials": 25,
    # Bumped from 300 -- a short single-process probe is one thing Optuna's
    # tuning can't avoid being (see search_space's comment), but making it
    # longer at least makes each trial's val_loss a slightly more reliable
    # signal to rank candidate learning rates against, rather than a very
    # short window's outcome.
    "tune_budget_batches": 600,

    "defaults": {
        "batch_size": 16,
        "learning_rate": 2e-4,
        "weight_decay": 1e-2,
        "warmup_steps": 200,
        "lr_min_scale": 0.1,             # cosine decay floor (fraction of peak LR)
        "label_smoothing": 0.0,
    },
    "search_space": {
        "batch_size": [8, 16, 32],
        # History: originally (5e-5, 1e-3) -- a run at that range picked
        # 9.49e-4 (right at the old ceiling) and trained cleanly (healthy
        # val_loss, healthy logi_glue reward throughout). Widened once to
        # (1e-5, 3e-3) suspecting the ceiling itself was the problem; that
        # was wrong -- the re-tune picked an even more aggressive LR
        # (~2.72e-3), and a real distributed run on it visibly destabilized
        # partway through training (val_loss spiked from its epoch-1 best
        # and never recovered; logi_glue reward collapsed to 0.0 and stayed
        # there even as val_loss partially recovered afterward). That's
        # direct evidence the higher end of the widened range is actively
        # harmful, not just unexplored -- pulled the ceiling back down to
        # (at/below) the range that's actually been proven to work, rather
        # than leaving the widened one in place. Note this project's
        # sync_gradients() *averages* (all_reduce SUM then /= world_size)
        # rather than summing gradients across ranks, so the usual "scale
        # LR up with batch size" large-batch-training rule of thumb doesn't
        # clearly apply here to begin with -- consistent with going higher
        # having hurt rather than helped. Lower bound left extended (no
        # evidence lower values are harmful, and it costs nothing to leave
        # Optuna room there).
        "learning_rate": (1e-5, 1e-3),      # log-uniform
        "weight_decay": (1e-5, 1e-1),       # log-uniform
        "warmup_steps": [0, 100, 300],
        "label_smoothing": [0.0, 0.1],
    },

    # Per-source download caps. `None` means "use the entire split". There is
    # no logi_glue cap: every entry from every split of its four sub-datasets
    # is always pulled (see load_logi_glue).
    "data": {
        "minerva_cap": None,
        "deepmind_easy_cap": 15_000,
        "deepmind_medium_cap": 10_000,
        "trivia_qa_cap": None,
        "nq_open_cap": None,
        "asqa_cap": None,
        # The wider stage 2 (WIDE_LOADERS; only read by a dataset built with T2T_EXTEND_FROM). Row caps after filtering; None = all that pass.
        "gsm8k_cap": None,
        "orca_math_cap": 40_000,
        "math_l1_3_cap": 3_000,
        "dolly_ctx_cap": None,
        "sciq_cap": 11_000,
        "arc_cap": None,
        "ecqa_cap": None,
        "esnli_expl_cap": 15_000,
        "xsum_cap": 10_000,
        "qasc_cap": None,                        # Round 39: the license-clean stand-ins for sciq and xsum (8,134 train rows; 287,113 for cnn_dailymail)
        "cnn_dailymail_cap": 10_000,
        # Round 44, the balanced mix (tag wide-bal): the four big pools keep an explicit cap even in a T2T_WIDE_FULL build (every row of ruletaker would be 480,000);
        # the small ones take every row that fits.
        "dolly_open_cap": None,
        "oasst1_cap": None,
        "quartz_cap": None,
        "squad_v2_cap": 40_000,
        "hotpot_qa_cap": 40_000,
        "ruletaker_cap": 40_000,
        "strategyqa_cap": None,
        "ultrachat_cap": 100_000,
        "wide_deepmind_train_rows": 11_400,     # train rows of deepmind_math kept from the base dataset (it was about 24k of 28k stage-2 rows)
    },
}

# Token caps of the targets of the wider stage 2's sources (CHANGELOG_text_to_text.md, Round 28). A row whose target does not fit is DROPPED when
# the dataset is built, never truncated (a truncated target teaches a false early stop, see the asqa note above). Measured on the real data:
# GSM8K solutions median 66 tokens (97% fit in 160), Orca-Math answers median 153 (64% fit in 192), MATH levels 1-3 solutions median 114 (84% fit in 192).
# They are looked up in target_cap_for (the default max_target_len_overrides stays {"asqa": 256}).
WIDE_TARGET_CAPS = {"gsm8k": 160, "orca_math": 192, "math_l1_3": 192, "dolly_ctx": 128, "ecqa": 128, "esnli_expl": 48, "xsum": 48,
                    "sciq": 32, "arc": 32,
                    "qasc": 32, "cnn_dailymail": 128,      # Round 39; measured on 600 real CNN/DM rows: 91% of the highlights fit 96 tokens, 98.3% fit 128 (57.7% fit 64)
                    # Round 44; measured on 300 to 400 real rows each: dolly without context 93% fit 256 tokens, oasst1 92% fit 512, ultrachat 75% fit 512
                    "dolly_open": 256, "oasst1": 512, "quartz": 32, "squad_v2": 32, "hotpot_qa": 32, "ruletaker": 16, "strategyqa": 16, "ultrachat": 512}
# The caps of a T2T_WIDE_FULL build. Measured fits: Orca-Math 32% of its rows at 192 tokens, 50% at 256, 76% at 384, 90% at 512; MATH levels 1-5
# 3,521 rows at 192, 5,672 at 384; the other sources lose 1 to 10% at their old caps.
FULL_TARGET_CAPS = {"gsm8k": 256, "orca_math": 512, "math_l1_3": 384, "dolly_ctx": 256, "ecqa": 256, "esnli_expl": 48, "xsum": 64,
                    "sciq": 32, "arc": 32,
                    "qasc": 32, "cnn_dailymail": 128,
                    "dolly_open": 256, "oasst1": 512, "quartz": 32, "squad_v2": 32, "hotpot_qa": 32, "ruletaker": 16, "strategyqa": 16, "ultrachat": 512}
if WIDE_FULL:
    for _key in ("gsm8k_cap", "orca_math_cap", "math_l1_3_cap", "dolly_ctx_cap", "sciq_cap", "arc_cap", "ecqa_cap", "esnli_expl_cap", "xsum_cap",
                 "qasc_cap", "cnn_dailymail_cap"):
        HYPERPARAMS["data"][_key] = None             # None = every row that fits (the loaders' cap argument)

def _coerce_like(existing, value, key):
    """Cast a JSON override to the type of the value it replaces (int to float, list to tuple, ...)."""
    if isinstance(existing, dict):
        raise ValueError(f"T2T_OVERRIDES[{key!r}] names a whole section; override its values with dotted keys "
                         f"such as '{key}.<name>'")
    if existing is None:
        return value
    if isinstance(existing, bool):
        if not isinstance(value, bool):
            raise ValueError(f"T2T_OVERRIDES[{key!r}]: expected a bool, got {value!r}")
        return value
    if isinstance(existing, int):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ValueError(f"T2T_OVERRIDES[{key!r}]: expected an integer, got {value!r}")
        return int(value)
    if isinstance(existing, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"T2T_OVERRIDES[{key!r}]: expected a number, got {value!r}")
        return float(value)
    if isinstance(existing, tuple):
        return tuple(value)
    return value


def apply_overrides(raw, target=None):
    """Apply a JSON dict of dotted-key overrides (the T2T_OVERRIDES environment variable) to HYPERPARAMS.

    'reward.ponder_cost_coef', 'global.max_target_len', 'epochs_stage1', ... walk HYPERPARAMS and replace the
    value, cast to the existing value's type. Keys starting with 'hp.' are returned instead (applied to the
    training hyperparameters by load_best_hparams): 'hp.learning_rate', 'hp.batch_size', 'hp.weight_decay', ...
    An unknown key raises, so a typo in a search space cannot silently do nothing. This is what lets the stage-0
    screening search any hyperparameter (CHANGELOG_screen_stage0.md)."""
    target = HYPERPARAMS if target is None else target
    hp_overrides = {}
    if not raw:
        return hp_overrides
    spec = json.loads(raw) if isinstance(raw, str) else dict(raw)
    for key, value in spec.items():
        parts = key.split(".")
        if parts[0] == "hp":
            if len(parts) != 2 or parts[1] not in target["defaults"]:
                raise KeyError(f"T2T_OVERRIDES: unknown training hyperparameter {key!r}; "
                               f"known: {sorted('hp.' + k for k in target['defaults'])}")
            hp_overrides[parts[1]] = _coerce_like(target["defaults"][parts[1]], value, key)
            continue
        node = target
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"T2T_OVERRIDES: unknown key {key!r} (no {part!r}); top-level keys: {sorted(target)}")
            node = node[part]
        last = parts[-1]
        if not isinstance(node, dict) or last not in node:
            raise KeyError(f"T2T_OVERRIDES: unknown key {key!r}; available here: "
                           f"{sorted(node) if isinstance(node, dict) else 'none (not a dict)'}")
        node[last] = _coerce_like(node[last], value, key)
    return hp_overrides


# Applied once at import, so every later reader of HYPERPARAMS (train_stage, the harness, the screening
# candidates) sees the same values. Unset = nothing changes.
_HP_OVERRIDES = apply_overrides(os.environ.get("T2T_OVERRIDES", ""))

STAGES = ["tune", "train"]


# --------------------------------------------------------------------------- #
# Dataset identifiers
# --------------------------------------------------------------------------- #
MINERVA_HF = "math-ai/minervamath"

DEEPMIND_MATH_HF = "math_dataset"
DEEPMIND_EASY_CONFIGS = [
    "arithmetic__add_or_sub", "arithmetic__add_sub_multiple", "arithmetic__mul",
    "arithmetic__div", "numbers__place_value", "numbers__round_number",
    "comparison__closest", "comparison__pair", "algebra__linear_1d",
]
DEEPMIND_MEDIUM_CONFIGS = [
    "algebra__linear_2d", "algebra__polynomial_roots", "polynomials__evaluate",
    "polynomials__expand", "calculus__differentiate", "numbers__gcd",
    "numbers__lcm", "comparison__sort",
]

LOGI_GLUE_HF = "logicreasoning/logi_glue"
# Exact HF subset (config) names, confirmed against the dataset viewer.
LOGI_GLUE_CONFIGS = ["proofwriter", "logiQA", "logicNLI", "babi_task_16"]

TRIVIAQA_HF = "mandarjoshi/trivia_qa"
TRIVIAQA_CONFIG = "rc.nocontext"

NQ_OPEN_HF = "google-research-datasets/nq_open"
ASQA_HF = "din0s/asqa"


# --------------------------------------------------------------------------- #
# Weights & Biases (optional; enabled when an API key is provided)
# --------------------------------------------------------------------------- #
_WANDB = {"enabled": False, "run": None}


def init_wandb(api_key, stage):
    if not api_key or api_key == "_":
        return
    try:
        import wandb

        wandb.login(key=api_key)
        _WANDB["run"] = wandb.init(
            project="text_to_text", name=stage, reinit=True, config=HYPERPARAMS,
        )
        _WANDB["enabled"] = True
        print(f"[wandb] logging enabled for stage '{stage}'")
    except Exception as e:
        print(f"[wandb] disabled ({e})")


def wandb_log(payload):
    if _WANDB["enabled"]:
        try:
            import wandb
            wandb.log(payload)
        except Exception:
            pass


def finish_wandb():
    if _WANDB["enabled"]:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass
    _WANDB["enabled"] = False
    _WANDB["run"] = None


# --------------------------------------------------------------------------- #
# Stage-progress state machine
# --------------------------------------------------------------------------- #
def seed_progress(base, drop=("train_stage1", "train_stage2")):
    """Progress of a new tagged run: the base run's finished tune / screen stages carry over, its training stages do not.
    A stage-2 branch (T2T_STAGE2_TAG) keeps the run's finished stage 1 and drops only stage 2."""
    return {**base, "completed": [s for s in base.get("completed", []) if s not in drop]}


def extended_stage1_prefix():
    """'t2t_stage1_long' for a dataset that extends 'long' (stage 2 starts from the base tag's stage-1 weights), else None."""
    ext = effective_extend_suffix()
    return "t2t_stage1" + ext if ext else None


def extended_progress_seed():
    """Progress of a dataset that extends another tag: the base tag's finished tune / screen / stage 1 carry over, so a stage-2 job on the new tag
    can never start retraining stage 1 on it. Only if the base tag's stage 1 is recorded complete AND its weights are on disk; otherwise it
    stops with a message. None when the dataset does not extend anything."""
    ext = effective_extend_suffix()
    if not ext:
        return None
    base_path = os.path.join(STATE_DIR, f"text_to_text_progress{ext}.json")
    if not os.path.isfile(base_path):
        raise RuntimeError(f"the dataset extends {ext[1:]!r} but {base_path} does not exist")
    with open(base_path) as f:
        base = json.load(f)
    if "train_stage1" not in base.get("completed", []):
        raise RuntimeError(f"the dataset extends {ext[1:]!r}, whose stage 1 is not recorded complete in {base_path}")
    prefix = extended_stage1_prefix()
    if not (find_weights(f"{prefix}_expert_registry", "best") or find_weights(f"{prefix}_expert_registry", "latest")):
        raise RuntimeError(f"the dataset extends {ext[1:]!r}: no {prefix}_expert_registry_(best|latest)_epoch_*.pt in {WEIGHTS_DIR}")
    return seed_progress(base, drop=("train_stage2",))


def load_progress():
    if os.path.isfile(PROGRESS_PATH):
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    if STAGE2_SUFFIX and os.path.isfile(S1_PROGRESS_PATH):
        with open(S1_PROGRESS_PATH) as f:
            return seed_progress(json.load(f), drop=("train_stage2",))
    extended = extended_progress_seed()
    if extended is not None:
        return extended
    if STAGE1_SUFFIX and not STAGE2_SUFFIX and os.path.isfile(RUN_PROGRESS_PATH):
        with open(RUN_PROGRESS_PATH) as f:
            return seed_progress(json.load(f))          # keeps tune / screen, drops both training stages
    if (RUN_SUFFIX or STAGE1_SUFFIX or STAGE2_SUFFIX) and os.path.isfile(BASE_PROGRESS_PATH):
        with open(BASE_PROGRESS_PATH) as f:
            return seed_progress(json.load(f))
    return {"completed": []}


def save_progress(progress):
    os.makedirs(os.path.dirname(PROGRESS_PATH), exist_ok=True)
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress, f, indent=2)


def mark_stage_done(stage):
    progress = load_progress()
    if stage not in progress["completed"]:
        progress["completed"].append(stage)
    save_progress(progress)


# --------------------------------------------------------------------------- #
# Greppable weight naming + lookup (shared weights/ directory with enc_pre.py)
#
# Filename scheme: sectionLabel_epoch_epochNum_batch_batchNum[_valLoss...]
#   sectionLabel = {component}_{tag}
#   at the end of a fully-finished epoch, "batch_batchNum" is replaced
#   outright by the single word "complete" (not "batch_complete") -- see
#   _is_epoch_complete, which specifically looks for that literal marker so
#   resume logic never mistakes "some batch inside this epoch got
#   checkpointed" for "this epoch is actually finished".
# --------------------------------------------------------------------------- #
def weight_path(component, tag, epoch, batch, val_loss=None, epoch_complete=False):
    name = f"{component}_{tag}_epoch_{epoch:04d}_"
    name += "complete" if epoch_complete else f"batch_{batch:07d}"
    if val_loss is not None:
        name += f"_valLoss{val_loss:.4f}"
    return os.path.join(WEIGHTS_DIR, name + ".pt")


_EPOCH_RE = re.compile(r"_epoch_(\d+)_")
_BATCH_RE = re.compile(r"_batch_(\d+)")
_COMPLETE_RE = re.compile(r"_epoch_\d+_complete(?:_|\.pt$)")
# \d+\.\d+ (not a greedy [0-9.]+): a greedy character class would also match
# the literal "." that starts the ".pt" extension (e.g. "2.4034." from
# "..._valLoss2.4034.pt"), which float() can't parse -- this crashed every
# completed training run the moment a 'best' checkpoint existed, since
# find_weights(component, "best") calls _valloss on every candidate file via
# min(..., key=_valloss). See enc_pre.py for the traceback that surfaced this.
_VALLOSS_RE = re.compile(r"valLoss(\d+\.\d+)")


def _is_epoch_complete(path):
    """True only if this filename carries the literal 'complete' marker --
    never inferred from a batch number happening to equal an epoch's total
    batch count (see weight_path / train's resume logic)."""
    return bool(_COMPLETE_RE.search(os.path.basename(path)))


def _epoch_batch(path):
    name = os.path.basename(path)
    m_epoch = _EPOCH_RE.search(name)
    epoch = int(m_epoch.group(1)) if m_epoch else -1
    if _is_epoch_complete(path):
        # Sorts after every in-epoch batch checkpoint for the same epoch.
        return (epoch, float("inf"))
    m_batch = _BATCH_RE.search(name)
    batch = int(m_batch.group(1)) if m_batch else -1
    return (epoch, batch)


def _valloss(path):
    m = _VALLOSS_RE.search(os.path.basename(path))
    return float(m.group(1)) if m else float("inf")


def find_weights(component, tag):
    """Return the path to the requested weights, or None. Any tag other than
    "best" picks the highest (epoch, batch) -- a fully-finished epoch's
    'complete' checkpoint sorts after every in-epoch batch checkpoint for
    that epoch; "best" picks the lowest embedded valLoss."""
    files = glob.glob(os.path.join(WEIGHTS_DIR, f"{component}_{tag}_epoch_*.pt"))
    if not files:
        return None
    key = _valloss if tag == "best" else _epoch_batch
    return min(files, key=key) if tag == "best" else max(files, key=key)


def _is_schema_mismatch(e):
    """True if ``e`` is load_state_dict's own strict-mode key-mismatch error
    (an architecture change added/removed a parameter -- e.g.
    LinearAttentionBlock's residual_scale, added for the encoder-collapse
    fix) rather than genuine file corruption (a bad pickle, truncated
    write). _load_weights_with_fallback/_warm_start both otherwise delete
    whatever they fail to load, on the assumption that any load failure
    means a corrupt file -- true for a truncated GPFS write, but not for a
    schema mismatch, which is a normal, recoverable event on every future
    architecture change to a model class with a persisted checkpoint.
    Conflating the two would silently delete real, expensive-to-reproduce
    trained weights just because their schema predates a code change, not
    because anything is actually wrong with the file."""
    msg = str(e)
    return "Missing key(s) in state_dict" in msg or "Unexpected key(s) in state_dict" in msg


def _load_weights_tolerant(module, path, device):
    """Shared by _load_weights_with_fallback/_warm_start: a strict load
    first (catches genuine corruption at its strictest), and on a pure
    schema mismatch (see _is_schema_mismatch) a retry with strict=False --
    keeping every matching weight and leaving new parameters at their
    fresh-init value -- instead of treating a legitimate architecture
    change as corruption worth deleting the file over."""
    try:
        return module.load_weights(path, map_location=device)
    except RuntimeError as e:
        if not _is_schema_mismatch(e):
            raise
        print(f"[t2t] {os.path.basename(path)}'s schema doesn't match the "
              f"current architecture ({e}); retrying with strict=False "
              f"instead of treating this as corruption")
        return module.load_weights(path, map_location=device, strict=False)


def _load_weights_with_fallback(module, component, device):
    """Try 'latest' then 'best' for this component, loading into ``module``
    via its own ``load_weights`` (see _load_weights_tolerant for the
    schema-mismatch-vs-corruption distinction). Corrupt files are deleted as
    they're found rather than crashing the run outright -- specifically
    matters for resuming a mid-run checkpoint, where a corrupted 'latest'
    file would otherwise crash every subsequent resubmission the same way
    instead of falling back to the last good ('best') snapshot. Returns
    (path, load_weights' return value), or (None, None) if neither tag
    loads -- for ExpertRegistry that return value is the embedded ``extra``
    training-state payload (see ExpertRegistry.store_weights), None for
    everything else."""
    for tag in ("latest", "best"):
        path = find_weights(component, tag)
        if not path:
            continue
        try:
            return path, _load_weights_tolerant(module, path, device)
        except Exception as e:
            print(f"[resume] {os.path.basename(path)} is unreadable ({e}); "
                  f"deleting it and trying an older checkpoint")
            try:
                os.remove(path)
            except OSError:
                pass
    return None, None


def _prune_other_tagged_files(component, tag, keep_path):
    """Delete every other file previously saved under this exact
    (component, tag) pair, now that ``keep_path`` has landed successfully --
    called only *after* a new file is written, so a failed write never
    leaves zero valid checkpoints behind.

    Refuses to delete a file representing *more* progress (higher
    (epoch, batch)) than keep_path. Without this, a run whose resume missed
    an existing, further-along checkpoint -- a stale filesystem view on a
    different node, or two jobs for the same stage accidentally running at
    once -- would have its very first save irreversibly destroy the
    more-advanced checkpoint it should have resumed from instead. Loudly
    warns and keeps both files when that happens rather than silently
    losing the better one."""
    keep_progress = _epoch_batch(keep_path)
    for f in glob.glob(os.path.join(WEIGHTS_DIR, f"{component}_{tag}_epoch_*.pt")):
        if f == keep_path:
            continue
        if _epoch_batch(f) > keep_progress:
            print(f"[checkpoint] WARNING: not deleting {os.path.basename(f)} -- it "
                  f"represents MORE progress than the checkpoint just written "
                  f"({os.path.basename(keep_path)}). This usually means resume "
                  f"missed it (stale filesystem view, or two jobs running the "
                  f"same stage at once) -- investigate before continuing; both "
                  f"files are being kept for now.")
            continue
        try:
            os.remove(f)
        except OSError:
            pass


def _strip_training_state(component):
    """Re-save the 'latest' (and 'best', if present) tagged file for this
    component with its embedded training-state payload removed (see
    save_checkpoint / ExpertRegistry.store_weights' ``extra`` param) --
    training state (optimizer momentum/variance buffers, epoch/batch/step
    counters) is only ever needed to resume a run that's still in progress,
    and can be sizable (AdamW's buffers are roughly 2x the trainable-
    parameter size), so it's worth dropping once a stage genuinely
    finishes. Unlike the old '_wrapper' scheme this doesn't delete the
    file itself -- the weights it carries are the permanent, reusable
    artifact now, not a throwaway."""
    for tag in ("latest", "best"):
        f = find_weights(component, tag)
        if not f:
            continue
        checkpoint = torch.load(f, map_location="cpu")
        if "extra" not in checkpoint:
            continue
        del checkpoint["extra"]
        _atomic_torch_save(checkpoint, f)


def checkpoint_space_preflight(directory, gigabytes, chunk_mb=256):
    """Write `gigabytes` GB of zeros into `directory` (fsynced, then deleted) and raise a RuntimeError that names the cause when the filesystem cannot
    take them. Quotas on GPFS are not visible to statvfs, so real bytes are the only reliable test."""
    if not gigabytes:
        return
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f".ckpt_preflight_{os.getpid()}.tmp")
    chunk = b"\0" * (chunk_mb * 1024 * 1024)
    n_chunks = max(1, int(gigabytes * 1024 / chunk_mb))
    try:
        with open(path, "wb") as f:
            for _ in range(n_chunks):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        raise RuntimeError(f"[checkpoint] preflight: writing {gigabytes} GB into {directory} failed ({e}); a checkpoint could not be saved here, so the job "
                           f"is stopped before it trains. Free space or quota (a stage-2 checkpoint set is 3 to 4 GB, a save needs the old and the new one) "
                           f"and resubmit.") from e
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    print(f"[checkpoint] preflight: {gigabytes} GB written to and removed from {directory}: the weights folder can take a checkpoint")


def _atomic_torch_save(obj, path, retries=3, backoff_seconds=5.0):
    """torch.save is not atomic and not resilient to transient filesystem
    hiccups -- a write failure partway through (seen in practice as
    PytorchStreamWriter "file write failed" on a flaky GPFS mount) can leave
    the process stuck rather than cleanly crashing, hanging the whole job
    until the SLURM time limit kills it (see enc_pre.py for the traceback
    that surfaced this). Writing to a temp file and renaming into place
    means a failed attempt never produces a half-written checkpoint at
    ``path``, and retrying with a short backoff rides out a transient
    glitch instead of taking the whole run down with it."""
    tmp_path = f"{path}.tmp{os.getpid()}"
    last_err = None
    for attempt in range(retries):
        try:
            torch.save(obj, tmp_path)
            os.replace(tmp_path, path)
            return
        except (RuntimeError, OSError) as e:
            last_err = e
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if attempt < retries - 1:
                print(f"[checkpoint] write to {path} failed ({e}); "
                      f"retrying ({attempt + 1}/{retries})...")
                time.sleep(backoff_seconds)
    raise last_err


def save_checkpoint(model, optimizer, epoch, batch, global_step, best_val_loss,
                    val_loss=None, epoch_complete=False, rl_baselines=None,
                    checkpoint_prefix="t2t", write_latest=True, extra_state=None):
    """Persist ``combine``/``router``/``expert_registry``/``text_output`` as
    four standalone, directly-loadable files (each via that module's own
    store_weights -- the same pattern text_encoder/text_output already use)
    under the 'latest' tag, always, and also under 'best' when val_loss
    improves on best_val_loss. There is no separate resumable-wrapper file:
    the optimizer state and epoch/batch/step counters are stored as an
    ``extra`` payload embedded in ``{checkpoint_prefix}_expert_registry``'s
    *'latest' tag only* (see ExpertRegistry.store_weights) -- 'best' always stays a
    clean, minimal weights-only file, since another script warm-starting
    from it never wants stale optimizer state, while 'latest' doubles as
    this run's own resume point. Only ever one 'latest' and one 'best' file
    exist per component at a time -- the previous file for that exact tag
    is deleted right after the new one lands successfully (see
    _prune_other_tagged_files) -- rather than keeping a growing 'step'
    history, so disk usage stays bounded by a small constant regardless of
    run length. ``epoch_complete=True`` marks this as the checkpoint
    written once ``epoch`` has genuinely finished; only that literal marker
    -- never a batch number alone -- makes train's resume logic treat an
    epoch as done.

    A save that still fails after atomic_torch_save's own retries (a
    sustained GPFS write outage, not a transient blip) is logged and
    swallowed rather than raised: this is a rank-0-only periodic save, and
    letting it propagate kills the entire distributed job -- every other
    rank loses its next collective op and dies with it -- over what's
    recoverable by just trying again at the next checkpoint interval. The
    previous 'latest'/'best' files on disk are untouched by a failed
    attempt (each component's own store_weights only replaces its target
    file after a fully successful write)."""
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    training_state = {
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "batch": batch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "rng": torch.get_rng_state(),
        # Scheduled RL term's per-source moving-average baselines (see
        # t2t_rl_term / HYPERPARAMS["reward"]'s schedule comment) -- one
        # independent baseline per task source (not a single shared
        # scalar -- see the rl_ceiling/rl_baseline_momentum comments in
        # HYPERPARAMS for why), resumed so a resubmitted job doesn't lose
        # its variance-reduction warm-up.
        "rl_baselines": rl_baselines or {},
    }
    if extra_state:
        training_state.update(extra_state)           # for example the early stopper's counters, so a resume keeps them
    text_output = model.expert_registry.get_expert("text_output")

    # write_latest=False (stage-0 screening only) skips the 'latest' set, which carries about 2 GB of optimizer state and is only
    # a resume point; screening never resumes and promotes the 'best' set alone. Default True: every other caller is unchanged.
    tags = ["latest"] if write_latest else []
    if val_loss is not None and val_loss <= best_val_loss:
        tags.append("best")

    combine_c = f"{checkpoint_prefix}_combine"
    router_c = f"{checkpoint_prefix}_router"
    registry_c = f"{checkpoint_prefix}_expert_registry"
    text_output_c = f"{checkpoint_prefix}_text_output"

    try:
        for tag in tags:
            cp = weight_path(combine_c, tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            rp = weight_path(router_c, tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            ep = weight_path(registry_c, tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            tp = weight_path(text_output_c, tag, epoch, batch, val_loss, epoch_complete=epoch_complete)

            model.combine.store_weights(WEIGHTS_DIR, os.path.basename(cp))
            model.router.store_weights(WEIGHTS_DIR, os.path.basename(rp))
            model.expert_registry.store_weights(
                WEIGHTS_DIR, os.path.basename(ep),
                extra=training_state if tag == "latest" else None,
            )
            text_output.store_weights(WEIGHTS_DIR, os.path.basename(tp))

            _prune_other_tagged_files(combine_c, tag, cp)
            _prune_other_tagged_files(router_c, tag, rp)
            _prune_other_tagged_files(registry_c, tag, ep)
            _prune_other_tagged_files(text_output_c, tag, tp)
    except (RuntimeError, OSError) as e:
        CKPT_STATE["consecutive"] += 1
        CKPT_STATE["total"] += 1
        if CKPT_MAX_FAILS and CKPT_STATE["consecutive"] >= CKPT_MAX_FAILS:
            raise RuntimeError(f"[checkpoint] {CKPT_STATE['consecutive']} consecutive checkpoint saves failed (T2T_CKPT_MAX_FAILS={CKPT_MAX_FAILS}); the last "
                               f"at epoch {epoch} batch {batch} step {global_step}: {e}. A full disk or an exhausted quota is the usual cause. The files on disk "
                               f"are from the last successful save; free the space and resubmit the same command to resume from them.") from e
        print(f"[checkpoint] save_checkpoint failed at epoch {epoch} batch {batch} "
              f"step {global_step} even after retries ({e}); skipping this "
              f"checkpoint and continuing training -- will try again at the "
              f"next interval." + (f" ({CKPT_STATE['consecutive']} in a row; the job stops at {CKPT_MAX_FAILS})" if CKPT_MAX_FAILS else ""))
    else:
        CKPT_STATE["consecutive"] = 0


# --------------------------------------------------------------------------- #
# Incremental LR decay (shared design with enc_pre.py): linear warmup, then
# cosine decay down to a floor fraction of the peak LR, so later optimizer
# steps make progressively smaller changes as training converges.
# --------------------------------------------------------------------------- #
def make_lr_lambda(warmup_steps, total_steps, min_scale=0.1):
    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_scale + (1.0 - min_scale) * cosine
    return lr_lambda


# --------------------------------------------------------------------------- #
# Answer normalisation, exact match, ROUGE-L (self-contained, no extra deps)
# --------------------------------------------------------------------------- #
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text):
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction, gold_answers):
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(a) for a in gold_answers if a)


def _lcs_len(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] \
                else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def _rouge_l_prf(pred_text, ref_text):
    """Precision/recall/F1 over the longest common (sub)sequence of
    whitespace tokens -- rouge_l_f1 (below) already computed precision/
    recall internally before this was split out; exposed separately so
    evaluate_rewards' precision/recall diagnostic (see
    HYPERPARAMS["reward"]'s postmortem on the loss composite possibly
    overwhelming the model) can report them without a second LCS pass."""
    p_toks, r_toks = pred_text.split(), ref_text.split()
    if not p_toks or not r_toks:
        return 0.0, 0.0, 0.0
    lcs = _lcs_len(p_toks, r_toks)
    if lcs == 0:
        return 0.0, 0.0, 0.0
    prec, rec = lcs / len(p_toks), lcs / len(r_toks)
    return prec, rec, 2 * prec * rec / (prec + rec)


def rouge_l_f1(pred_text, ref_text):
    return _rouge_l_prf(pred_text, ref_text)[2]


def last_boxed(text):
    """The content of the last \\boxed{...} in `text` (nested braces handled), or None."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth, start = 0, idx + len("\\boxed{")
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            if depth == 0:
                return text[start:j]
            depth -= 1
    return None


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def final_answer(text):
    """The final answer of a worked solution as a comparable string: the last \\boxed{} content, else the number after 'answer is', else the
    last number in the text, else None. Numbers are normalized (commas removed, 3.50 == 3.5, 72.0 == 72)."""
    if not text:
        return None
    boxed = last_boxed(text)
    candidate = boxed
    if candidate is None:
        said = re.findall(r"answer is[:\s]*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text, flags=re.I)
        if said:
            candidate = said[-1]
        else:
            numbers = _NUMBER.findall(text)
            candidate = numbers[-1] if numbers else None
    if candidate is None:
        return None
    flat = candidate.replace(",", "").replace("$", "").replace("\\!", "").strip().rstrip(".")
    try:
        return format(float(flat), ".6g")
    except ValueError:
        return re.sub(r"\s+", "", flat.lower())


WORKED_SOLUTION_SOURCES = {"gsm8k", "orca_math", "math_l1_3"}


def worked_solution_reward(pred_text, target_text):
    """Half ROUGE-L against the reference solution, half 'the final answers agree' (the same 0.5/0.5 shape as asqa's reward): a sampled
    solution earns partial credit for the right steps and full credit only with the right answer."""
    gold = final_answer(target_text)
    match = 1.0 if gold is not None and final_answer(pred_text) == gold else 0.0
    return 0.5 * rouge_l_f1(pred_text, target_text) + 0.5 * match


def compute_reward_metric(source, pred_text, target_text, aux):
    """Task-specific reward/metric, dispatched off the CSV 'source' column.
    Itself non-differentiable (plain string/number comparisons), but IS
    used as a training signal: t2t_rl_term's REINFORCE term scores a
    sampled generation with it directly -- the reward value itself carries
    no gradient (it's a python float), only the sampled generation's
    log-probability does, per the standard REINFORCE/score-function
    estimator (see reasoning_to_text.py's identical reasoning_rl_term for
    the same pattern). Also used for pure logging/validation
    (evaluate_rewards).

    Every non-ASQA source used to be flat exact-match-or-nothing (1.0/0.0)
    -- graduated to exact-match-first, ROUGE-L partial-credit fallback
    (same pattern reasoning_to_text.py already uses for numinamath), since
    a REINFORCE term driven by an almost-always-0 reward is exactly the
    classic RL sparse-reward problem, on top of CE's own already-harsh
    penalty for hard-to-know tokens."""
    if text_escape_settings():
        # score in the original character space, so a run with the layer on is measured exactly like one without it
        pred_text, target_text = text_escape.unescape(pred_text), text_escape.unescape(target_text)
        aux = text_escape.unescape_aliases(aux or "")
    if source in WORKED_SOLUTION_SOURCES:
        return worked_solution_reward(pred_text, target_text)
    if source == "asqa":
        short_answers = [a for a in (aux or "").split("|") if a]
        r = rouge_l_f1(pred_text, target_text)
        contains = 1.0 if any(
            normalize_answer(a) in normalize_answer(pred_text) for a in short_answers
        ) else 0.0
        return 0.5 * r + 0.5 * contains
    aliases = [a for a in (aux or "").split("|") if a]
    gold = aliases if aliases else [target_text]
    if exact_match(pred_text, gold):
        return 1.0
    return max((rouge_l_f1(pred_text, g) for g in gold), default=0.0)


# --------------------------------------------------------------------------- #
# Target tokenisation (reuse the project's shared SentencePiece model)
# --------------------------------------------------------------------------- #
class SpmCodec:
    def __init__(self, model_path=TOKENIZER_PATH, max_len=32):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.max_len = max_len

    def encode_target(self, text, device, max_len=None):
        cap = max_len if max_len is not None else self.max_len
        ids = self.sp.encode_as_ids(text)[: cap - 2]
        ids = [BOS_ID] + ids + [EOS_ID]
        return torch.tensor([ids], dtype=torch.long, device=device)


# --------------------------------------------------------------------------- #
# CSV row helpers
# --------------------------------------------------------------------------- #
def _truncate_words(text, max_words):
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def parse_input_len_overrides(raw):
    """T2T_INPUT_LEN_OVERRIDES: a JSON dict {source: max words} that replaces global.max_input_len for those sources only
    (e.g. '{"logi_glue": 384}'). Empty = no overrides (the default). A wrong type or a non-positive cap raises."""
    if not raw or not raw.strip():
        return {}
    spec = json.loads(raw)
    if not isinstance(spec, dict):
        raise ValueError(f"T2T_INPUT_LEN_OVERRIDES must be a JSON object like {{\"logi_glue\": 384}}, got {raw!r}")
    out = {}
    for source, cap in spec.items():
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError(f"T2T_INPUT_LEN_OVERRIDES[{source!r}] must be a positive integer number of words, got {cap!r}")
        out[str(source)] = cap
    return out


INPUT_LEN_OVERRIDES = parse_input_len_overrides(os.environ.get("T2T_INPUT_LEN_OVERRIDES", ""))


def input_len_cap(source):
    return INPUT_LEN_OVERRIDES.get(source, WIDE_INPUT_LENS.get(source, HYPERPARAMS["global"]["max_input_len"]))


def data_caps_signature():
    """What the word caps are for this process; stored beside the compiled CSV so a later run cannot silently reuse a CSV built with other caps."""
    return {"max_input_len": HYPERPARAMS["global"]["max_input_len"], "input_len_overrides": dict(sorted(INPUT_LEN_OVERRIDES.items()))}


# Caps of a compiled.csv that has no .meta.json: everything built before the overrides existed used the 96-word default.
LEGACY_CAPS = {"max_input_len": 96, "input_len_overrides": {}}


def adopt_recorded_caps(have, expected, tagged, overrides_env_set):
    """The caps a tagged run uses when it did not ask for any. A tagged dataset (T2T_RUN_TAG) is the one built with its own caps, so a later
    stage on the same tag (stage 2, a stage-1 extension, a stage-2 variant) must not need T2T_INPUT_LEN_OVERRIDES typed again: with the
    variable unset, the caps recorded beside the CSV are adopted. Only that case changes (it used to raise); an untagged run, a variable that
    is set, or a different global max_input_len still goes through check_compiled_caps unchanged. Returns (caps to check against, adopted?)."""
    if (tagged and not overrides_env_set and have.get("input_len_overrides")
            and have.get("max_input_len") == expected.get("max_input_len")):
        return have, True
    return expected, False


def check_compiled_caps(have, expected, path, tagged):
    """Raise when the compiled CSV at `path` was built with other word caps than this run asks for (compile_dataset would otherwise
    skip the rebuild and the override would silently do nothing)."""
    if have == expected:
        return
    hint = ("It was built with different input-length caps. Set T2T_RUN_TAG=<name> (for example 'long') to build a separate dataset "
            "beside it; the existing files and weights are not touched." if not tagged else
            "Delete that tagged dataset (compiled/train/val for this tag) to rebuild it, or pick another T2T_RUN_TAG.")
    raise RuntimeError(f"{path} was built with caps {have}, but this run asks for {expected}. {hint}")


# Sources whose upstream dataset yields Python bytes. Before Round 23, str(bytes) stored them as the literal text b'...\n' (all 23,745
# deepmind_math rows), so the decoder also had to learn to write the leading b' and the trailing \n' around every answer.
BYTES_REPR_SOURCES = {"deepmind_math"}
_BYTES_REPR = re.compile(r"^b(['\"]).*\1$", re.S)


def _as_text(x):
    return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x)


def decode_bytes_repr(text):
    r"""Turns the text of a bytes literal, such as b'-3104058*f**3*g**2\n', into the string it encodes. Anything that is not exactly a
    bytes literal is returned unchanged."""
    if not isinstance(text, str) or not _BYTES_REPR.match(text):
        return text
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text
    return value.decode("utf-8", errors="replace").strip() if isinstance(value, bytes) else text


def repair_bytes_repr_row(row):
    """Repairs rows written before the fix (existing CSVs), in place. Only the sources in BYTES_REPR_SOURCES are touched."""
    if row.get("source") in BYTES_REPR_SOURCES:
        row["input"] = decode_bytes_repr(row["input"])
        row["target"] = decode_bytes_repr(row["target"])
    return row


def _mkrow(inp, tgt, source, aux="", truncate_input=True):
    """One CSV row. With the text layer on (text_escape_settings(): T2T_TEXT_ESCAPE=1 or the dataset's recorded setting) input, target and
    aux are written escaped, after the word cap is applied to the original words. truncate_input=False drops a row whose input is over the
    word cap instead of cutting it (worked-solution math: the question is at the end, cutting it off leaves an unanswerable problem)."""
    inp = _as_text(inp).strip()
    if len(inp.split()) > input_len_cap(source):
        if not truncate_input:
            return None
        inp = _truncate_words(inp, input_len_cap(source))
    tgt = _as_text(tgt).strip()
    if not inp or not tgt:
        return None
    settings = text_escape_settings()
    if settings:
        inp, tgt, aux = escape_text(inp, settings), escape_text(tgt, settings), escape_aux(aux, settings)
    return {"input": inp, "target": tgt, "source": source, "aux": aux}


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_csv_rows(path):
    """All rows of a CSV. Rows of BYTES_REPR_SOURCES that still hold a bytes literal are decoded here, so CSVs built before the
    fix (the untagged and the tagged datasets alike) need no rebuild and the stage-1 sources are untouched."""
    with open(path, newline="", encoding="utf-8") as f:
        return [repair_bytes_repr_row(r) for r in csv.DictReader(f)]


def sample_rows(rows, n, seed):
    rng = random.Random(seed)
    if n >= len(rows):
        return list(rows)
    return rng.sample(rows, n)


# --------------------------------------------------------------------------- #
# Per-source downloaders. Each raises on failure; the caller in
# compile_dataset() catches and skips (data loads are defensive, matching
# enc_pre.py's philosophy: a source that cannot be fetched is skipped with a
# warning so the rest of the compile proceeds). Dataset schemas on Hugging
# Face vary and drift over time, so field lookups are best-effort with
# fallbacks, same spirit as enc_pre.py's VRDTask._extract_relationship.
# --------------------------------------------------------------------------- #
def load_minerva_math(cap):
    from datasets import load_dataset

    rows = []
    for split in ("test", "train", "validation"):
        try:
            ds = load_dataset(MINERVA_HF, split=split, cache_dir=HF_CACHE)
        except Exception:
            continue
        for r in ds:
            q = r.get("problem") or r.get("question")
            a = r.get("answer") or r.get("solution")
            if q and a:
                row = _mkrow(q, a, "minerva_math")
                if row:
                    rows.append(row)
            if cap is not None and len(rows) >= cap:
                break
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("minerva_math yielded no usable rows")
    return rows


def _load_deepmind_configs(configs, cap, source_tag):
    from datasets import load_dataset

    rows = []
    per_cfg = max(1, cap // max(1, len(configs)))
    for cfg in configs:
        if len(rows) >= cap:
            break
        try:
            ds = load_dataset(DEEPMIND_MATH_HF, cfg, split="train", streaming=True,
                              cache_dir=HF_CACHE, trust_remote_code=True)
        except Exception as e:
            print(f"[data] SKIP deepmind_math config '{cfg}' ({e})")
            continue
        n = 0
        for r in ds:
            q = r.get("question") or r.get("problem")
            a = r.get("answer") or r.get("solution")
            if q and a:
                row = _mkrow(q, a, source_tag)
                if row:
                    rows.append(row)
                    n += 1
            if n >= per_cfg or len(rows) >= cap:
                break
    return rows


def load_deepmind_math(easy_cap, medium_cap):
    # Questions are generated on the fly by the upstream module (no static
    # dataset), starting with mechanically-simple configs, then a smaller
    # slice of harder ones -- see module docstring / DEEPMIND_*_CONFIGS.
    rows = _load_deepmind_configs(DEEPMIND_EASY_CONFIGS, easy_cap, "deepmind_math")
    rows += _load_deepmind_configs(DEEPMIND_MEDIUM_CONFIGS, medium_cap, "deepmind_math")
    if not rows:
        raise RuntimeError("deepmind_math yielded no usable rows")
    return rows


def load_logi_glue():
    """Pull every entry from every available split of the four Logi-Glue
    sub-datasets the project uses (ProofWriter, LogiQA, LogicNLI, bAbI). No
    cap and no held-out split here -- the compile+split pipeline
    (compile_dataset/split_dataset) re-partitions the whole merged pool into
    train.csv/val.csv downstream, same as every other source, so nothing is
    held back at this stage.

    Real schema (verified against the dataset viewer -- an earlier version of
    this loader guessed a generic {premise, hypothesis, label} shape and was
    wrong): each row has {context, question, choices, answer_choice,
    answer_text, proof, original_dataset, input, ...}; ``input`` is already a
    ready-made pre-formatted prompt, used directly when present. Not every
    config has both splits -- ``babi_task_16`` only ships a ``test`` split --
    so splits are discovered per config rather than assumed."""
    from datasets import load_dataset, get_dataset_split_names

    rows = []
    for cfg in LOGI_GLUE_CONFIGS:
        try:
            splits = get_dataset_split_names(LOGI_GLUE_HF, cfg)
        except Exception as e:
            print(f"[data] SKIP logi_glue config '{cfg}' ({e})")
            continue
        for split in splits:
            try:
                ds = load_dataset(LOGI_GLUE_HF, cfg, split=split, cache_dir=HF_CACHE)
            except Exception as e:
                print(f"[data] SKIP logi_glue config '{cfg}' split '{split}' ({e})")
                continue
            n = 0
            for r in ds:
                answer = r.get("answer_text")
                inp = r.get("input") or (
                    f"{r.get('context', '')}\nQuestion: {r.get('question', '')}"
                )
                if not answer or not inp.strip():
                    continue
                row = _mkrow(inp, answer, "logi_glue")
                if row:
                    rows.append(row)
                    n += 1
            print(f"[data]   logi_glue/{cfg}[{split}]: {n} rows")
    if not rows:
        raise RuntimeError("logi_glue yielded no usable rows")
    return rows


def load_trivia_qa(cap):
    from datasets import load_dataset

    ds = load_dataset(TRIVIAQA_HF, TRIVIAQA_CONFIG, split="train", streaming=True,
                      cache_dir=HF_CACHE)
    rows = []
    for r in ds:
        answer = r.get("answer") or {}
        value = answer.get("value") or ""
        if not value:
            continue
        aliases = list(dict.fromkeys(
            (answer.get("aliases") or []) + (answer.get("normalized_aliases") or [])
            + [value]
        ))
        row = _mkrow(r.get("question", ""), value, "trivia_qa", aux="|".join(aliases))
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("trivia_qa yielded no usable rows")
    return rows


def load_nq_open(cap):
    from datasets import load_dataset

    ds = load_dataset(NQ_OPEN_HF, split="train", streaming=True, cache_dir=HF_CACHE)
    rows = []
    for r in ds:
        answers = r.get("answer") or []
        if not answers:
            continue
        row = _mkrow(r.get("question", ""), answers[0], "nq_open",
                     aux="|".join(answers))
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("nq_open yielded no usable rows")
    return rows


def load_asqa(cap):
    from datasets import load_dataset

    ds = load_dataset(ASQA_HF, split="train", cache_dir=HF_CACHE)
    rows = []
    for r in ds:
        question = r.get("ambiguous_question") or r.get("question")
        annotations = r.get("annotations") or []
        long_answer, short_answers = None, []
        for ann in annotations:
            long_answer = long_answer or ann.get("long_answer")
            for qa in ann.get("qa_pairs") or []:
                short_answers.extend(qa.get("short_answers") or [])
        if not question or not long_answer:
            continue
        row = _mkrow(question, long_answer, "asqa",
                     aux="|".join(dict.fromkeys(short_answers)))
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("asqa yielded no usable rows")
    return rows


SOURCE_LOADERS = {
    "minerva_math": lambda cfg: load_minerva_math(cfg["data"]["minerva_cap"]),
    "deepmind_math": lambda cfg: load_deepmind_math(
        cfg["data"]["deepmind_easy_cap"], cfg["data"]["deepmind_medium_cap"]),
    "logi_glue": lambda cfg: load_logi_glue(),
    "trivia_qa": lambda cfg: load_trivia_qa(cfg["data"]["trivia_qa_cap"]),
    "nq_open": lambda cfg: load_nq_open(cfg["data"]["nq_open_cap"]),
    "asqa": lambda cfg: load_asqa(cfg["data"]["asqa_cap"]),
}

# Two independently-stoppable training stages (see train_stage/run_stages):
# stage 1 covers the short/closed-form answer sources, stage 2 the harder,
# longer-generation ones -- the same split considered (and deferred) as a
# curriculum-staging option during the collapse-fix work, reused here purely
# for deployment/checkpoint-boundary reasons, not to address that collapse.
STAGE1_SOURCES = {"logi_glue", "trivia_qa", "nq_open"}
STAGE2_SOURCES = {"asqa", "deepmind_math", "minerva_math"}


# --------------------------------------------------------------------------- #
# The wider stage 2 (CHANGELOG_text_to_text.md, Round 28; plan of 2026-10-24)
#
# Why: the final stage 2 is 28k rows, about 90% synthetic short-answer arithmetic, and overfits after 3 to 4 epochs. The reasoning stage will ask
# this decoder to write out its own train of thought, so it has to produce coherent multi-sentence text by itself. These sources add (a) worked
# solutions (elementary math, LaTeX math) and (b) passage-grounded answers, summaries and rationales: targets that can be DERIVED from the input,
# so they teach the decoder to read the state instead of memorizing closed-book answers. Built only by a dataset tag that extends another tag
# (T2T_EXTEND_FROM); the untagged and 'long' datasets never see them. Field names were checked against the live Hugging Face cards on 2026-10-24.
# --------------------------------------------------------------------------- #
GSM8K_HF = "openai/gsm8k"
ORCA_MATH_HF = "microsoft/orca-math-word-problems-200k"
HENDRYCKS_MATH_HF = "EleutherAI/hendrycks_math"
HENDRYCKS_MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
                          "precalculus"]
DOLLY_HF = "databricks/databricks-dolly-15k"
DOLLY_CONTEXT_CATEGORIES = {"closed_qa", "information_extraction", "summarization"}
SCIQ_HF = "allenai/sciq"
ARC_HF = "allenai/ai2_arc"
ARC_CONFIGS = ["ARC-Challenge", "ARC-Easy"]
ECQA_HF = "tasksource/ecqa"
ESNLI_HF = "esnli/esnli"
XSUM_HF = "EdinburghNLP/xsum"
# Round 39. The cards of sciq (CC BY-NC 3.0) and xsum ('unknown') fail the license gate below, so a paper cannot cite them; these two carry a tag the
# gate accepts without a switch (read from the live cards on 2026-10-30) and do the same jobs: passage-grounded science questions with short answers,
# and long-article summaries. Both are script-free repos (a loading script breaks load_dataset, as it did for e-SNLI on the cluster).
QASC_HF = "allenai/qasc"                    # card: cc-by-4.0
CNN_DAILYMAIL_HF = "abisee/cnn_dailymail"   # card: apache-2.0 (config 3.0.0, the non-anonymized text)
# Round 44 (the balanced mix, tag wide-bal; Logs/STAGE2_WIDE_DATASETS.md): eight sources for the groups that were missing next to the math. Cards read on 2026-11-02, all accepted
# by the gate with no switch. Human-written: dolly (rows without a context), oasst1, quartz, squad_v2, hotpot_qa, strategyqa; rule-generated: ruletaker; written by ChatGPT: ultrachat.
OASST1_HF = "OpenAssistant/oasst1"             # card: apache-2.0
QUARTZ_HF = "allenai/quartz"                   # card: cc-by-4.0
SQUAD_V2_HF = "rajpurkar/squad_v2"             # card: cc-by-sa-4.0; read from its parquet file (load_dataset fails on its feature metadata with datasets 2.19.2)
SQUAD_V2_PARQUET = "squad_v2/train-00000-of-00001.parquet"
HOTPOT_QA_HF = "hotpotqa/hotpot_qa"            # card: cc-by-sa-4.0 (config distractor)
RULETAKER_HF = "tasksource/ruletaker"          # card: apache-2.0
STRATEGYQA_HF = "ChilleD/StrategyQA"           # card: mit
ULTRACHAT_HF = "HuggingFaceH4/ultrachat_200k"  # card: mit (split train_sft; generated by ChatGPT)

# Word caps of the inputs (applied when the dataset is built; the worked-solution sources DROP a longer row instead of cutting off its question).
WIDE_INPUT_LENS = {"gsm8k": 180, "orca_math": 120, "math_l1_3": 160, "dolly_ctx": 160, "sciq": 140, "arc": 100, "ecqa": 100,
                   "esnli_expl": 80, "xsum": 220, "qasc": 140, "cnn_dailymail": 220,
                   "dolly_open": 160, "oasst1": 200, "quartz": 160, "squad_v2": 220, "hotpot_qa": 200, "ruletaker": 200, "strategyqa": 120, "ultrachat": 220}
WIDE_STRICT_INPUT = {"gsm8k", "orca_math", "math_l1_3"}

# Licenses on the dataset card that are allowed without asking. Anything non-commercial needs T2T_ALLOW_NONCOMMERCIAL=1; a card with no license
# (or 'unknown'/'other') needs the source named in T2T_ALLOW_UNVERIFIED_LICENSE (comma-separated). Each decision is recorded in the .meta.json.
LICENSES_ALLOWED = {"mit", "apache-2.0", "cc0-1.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0", "cdla-sharing-1.0", "cdla-permissive-1.0",
                    "cdla-permissive-2.0", "bsd-3-clause"}
_LICENSE_LOG = {}


def lookup_card_license(repo):
    """The license(s) on a Hugging Face dataset card as a list of lowercase strings ([] when the card has none). Network; tests replace it."""
    from huggingface_hub import HfApi
    card = HfApi().dataset_info(repo).card_data
    value = getattr(card, "license", None) if card is not None else None
    if not value:
        return []
    return [str(v).strip().lower() for v in (value if isinstance(value, (list, tuple)) else [value])]


def license_decision(source, licenses, allow_noncommercial, allow_unverified):
    """'ok', 'noncommercial (allowed)', 'unverified (allowed)', or raises RuntimeError saying which variable to set."""
    if licenses and all(lic in LICENSES_ALLOWED for lic in licenses):
        return "ok"
    if licenses and all(lic in LICENSES_ALLOWED or lic.startswith("cc-by-nc") for lic in licenses):
        if allow_noncommercial:
            return "noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)"
        raise RuntimeError(f"{source}: the dataset card lists a non-commercial license {licenses}. Set T2T_ALLOW_NONCOMMERCIAL=1 to use it for "
                           f"research, or leave {source} out of T2T_WIDE_SOURCES.")
    if not licenses or any(lic in ("unknown", "other", "") for lic in licenses):
        if source in allow_unverified:
            return "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)"
        raise RuntimeError(f"{source}: the dataset card states no usable license ({licenses or 'none'}). Name it in T2T_ALLOW_UNVERIFIED_LICENSE "
                           f"after checking the terms yourself, or leave it out of T2T_WIDE_SOURCES.")
    raise RuntimeError(f"{source}: license {licenses} is not in the allowed list {sorted(LICENSES_ALLOWED)} and is not a non-commercial 'cc-by-nc' one")


def check_license(source, repo):
    licenses = lookup_card_license(repo)
    allow_unverified = {s.strip() for s in os.environ.get("T2T_ALLOW_UNVERIFIED_LICENSE", "").split(",") if s.strip()}
    decision = license_decision(source, licenses, os.environ.get("T2T_ALLOW_NONCOMMERCIAL", "") == "1", allow_unverified)
    _LICENSE_LOG[source] = {"repo": repo, "license": licenses, "decision": decision}
    print(f"[data] {source}: license on the card {licenses or 'none'} -> {decision}")


_TOKEN_SP = {}


def _token_ids(text):
    if "sp" not in _TOKEN_SP:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.load(TOKENIZER_PATH)
        _TOKEN_SP["sp"] = sp
    return _TOKEN_SP["sp"].encode_as_ids(text)


_WIDE_DROPS = {}


def wide_row_problem(source, row):
    """None when a built row fits, else why it is dropped. Judged on the rows as the arms will see them: the text layer is undone and redone
    in its plain form, so the escaped, the raw and the digit-split dataset keep the SAME rows (the digit arm additionally needs its longer
    form to fit its larger cap, so it can lose a few more). A target that does not fit is dropped, never truncated; a row that still has an
    unknown token after the escape (an unsupported script) is dropped too."""
    settings = text_escape_settings()
    plain_in = text_escape.unescape(row["input"]) if settings else row["input"]
    plain_tg = text_escape.unescape(row["target"]) if settings else row["target"]
    cap = HYPERPARAMS["global"]["max_target_len_overrides"].get(source, wide_target_caps().get(source, HYPERPARAMS["global"]["max_target_len"]))
    esc_in, esc_tg = text_escape.escape(plain_in), text_escape.escape(plain_tg)
    ids_tg = _token_ids(esc_tg)
    if len(ids_tg) > cap - 2:
        return "long"
    if 1 in ids_tg or 1 in _token_ids(esc_in):
        return "unknown"
    if settings and settings.get("digits") and len(_token_ids(text_escape.escape(plain_tg, digits=True))) > int(math.ceil(cap * DIGIT_CAP_SCALE)) - 2:
        return "long"
    return None


def collect_wide_rows(source, candidates, cap):
    """Rows (from `candidates`, an iterable of _mkrow results or None) that fit, up to `cap`; counts what was dropped and why."""
    drops = {"long": 0, "unknown": 0, "empty_or_over_input_cap": 0}
    rows = []
    for row in candidates:
        if row is None:
            drops["empty_or_over_input_cap"] += 1
            continue
        problem = wide_row_problem(source, row)
        if problem:
            drops[problem] += 1
            continue
        rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    _WIDE_DROPS[source] = {**drops, "kept": len(rows)}
    print(f"[data] {source}: kept {len(rows)} (dropped: target too long {drops['long']}, unknown token {drops['unknown']}, "
          f"empty or input over the word cap {drops['empty_or_over_input_cap']})")
    if not rows:
        raise RuntimeError(f"{source} yielded no usable rows")
    return rows


def _shuffled(seq, salt):
    items = list(seq)
    random.Random(HYPERPARAMS["global"]["seed"] + salt).shuffle(items)
    return items


def _one_line(text):
    return " ".join(_as_text(text).split())


def _join_lines(text):
    """A multi-line worked solution or explanation as one line, keeping its steps apart: a line that does not already end with punctuation gets a
    full stop ("... teaching Devin has been teaching ..." would otherwise read as one run-on; the tokenizer turns a newline into a space anyway).
    Text with a single line is returned unchanged."""
    lines = [" ".join(line.split()) for line in _as_text(text).splitlines()]
    lines = [line for line in lines if line]
    if len(lines) <= 1:
        return lines[0] if lines else ""
    return " ".join(line if line[-1] in ".!?:;," else line + "." for line in lines)


# ---- contamination: the final benchmark (GSM8K test, MATH test) must never be trained on, and Orca-Math must not repeat GSM8K -------------------
def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Decontaminator:
    """Exact (normalized) and 13-word-gram overlap against a set of reference texts."""

    def __init__(self, texts, n=13):
        self.n = n
        self.exact, self.grams = set(), set()
        for text in texts:
            words = _words(text)
            if not words:
                continue
            self.exact.add(" ".join(words))
            for i in range(len(words) - n + 1):
                self.grams.add(" ".join(words[i:i + n]))

    def hit(self, text):
        words = _words(text)
        if " ".join(words) in self.exact:
            return True
        return any(" ".join(words[i:i + self.n]) in self.grams for i in range(len(words) - self.n + 1))


_DECONTAM = {}


def wide_decontaminator():
    """GSM8K train + test questions and the MATH test problems. Fails (rather than skipping) if they cannot be loaded: a silently skipped check
    could leak the final benchmark into training."""
    if "d" not in _DECONTAM:
        from datasets import load_dataset
        texts = []
        for split in ("train", "test"):
            texts += [r["question"] for r in load_dataset(GSM8K_HF, "main", split=split, cache_dir=HF_CACHE)]
        for cfg in HENDRYCKS_MATH_CONFIGS:
            texts += [r["problem"] for r in load_dataset(HENDRYCKS_MATH_HF, cfg, split="test", cache_dir=HF_CACHE)]
        _DECONTAM["d"] = Decontaminator(texts)
        print(f"[data] decontamination set: {len(texts)} reference questions ({len(_DECONTAM['d'].grams)} 13-grams)")
    return _DECONTAM["d"]


# ---- the loaders ----------------------------------------------------------------------------------------------------------------------------
def clean_gsm8k_solution(answer):
    """GSM8K 'step <<calc>>result ... #### N' -> 'step result ... The answer is N.' (calculator annotations removed, one line)."""
    solution, _, final = answer.partition("####")
    solution = _join_lines(re.sub(r"<<[^>]*>>", "", solution))
    final = final.strip()
    return f"{solution} The answer is {final}." if solution and final else None


def load_gsm8k(cap):
    from datasets import load_dataset

    check_license("gsm8k", GSM8K_HF)
    ds = load_dataset(GSM8K_HF, "main", split="train", cache_dir=HF_CACHE)
    cands = (_mkrow(r["question"], clean_gsm8k_solution(r["answer"]) or "", "gsm8k", truncate_input=False) for r in _shuffled(ds, 11))
    return collect_wide_rows("gsm8k", cands, cap)


def load_orca_math(cap):
    from datasets import load_dataset

    check_license("orca_math", ORCA_MATH_HF)
    ds = load_dataset(ORCA_MATH_HF, split="train", cache_dir=HF_CACHE)
    decontam = wide_decontaminator()

    def cands():
        for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 12):
            if decontam.hit(r["question"]):
                continue
            yield _mkrow(_one_line(r["question"]), _join_lines(r["answer"]), "orca_math", truncate_input=False)

    return collect_wide_rows("orca_math", cands(), cap)


def load_math_l1_3(cap):
    from datasets import load_dataset

    check_license("math_l1_3", HENDRYCKS_MATH_HF)
    examples = []
    for cfg in HENDRYCKS_MATH_CONFIGS:
        examples += [r for r in load_dataset(HENDRYCKS_MATH_HF, cfg, split="train", cache_dir=HF_CACHE)
                     if r["level"] in {f"Level {l}" for l in MATH_LEVELS}]
    cands = (_mkrow(_one_line(r["problem"]), _join_lines(r["solution"]), "math_l1_3", truncate_input=False) for r in _shuffled(examples, 13))
    return collect_wide_rows("math_l1_3", cands, cap)


def load_dolly_ctx(cap):
    from datasets import load_dataset

    check_license("dolly_ctx", DOLLY_HF)
    ds = load_dataset(DOLLY_HF, split="train", cache_dir=HF_CACHE)
    keep = [r for r in ds if r["category"] in DOLLY_CONTEXT_CATEGORIES and r["context"].strip() and r["response"].strip()]
    cands = (_mkrow(f"{_one_line(r['instruction'])} Context: {_one_line(r['context'])}", _join_lines(r["response"]), "dolly_ctx")
             for r in _shuffled(keep, 14))
    return collect_wide_rows("dolly_ctx", cands, cap)


def load_sciq(cap):
    from datasets import load_dataset

    check_license("sciq", SCIQ_HF)
    ds = load_dataset(SCIQ_HF, split="train", cache_dir=HF_CACHE)

    def build(r):
        support = _one_line(r["support"])
        question = _one_line(r["question"])
        return _mkrow(f"{question} Context: {support}" if support else question, _one_line(r["correct_answer"]), "sciq")

    return collect_wide_rows("sciq", (build(r) for r in _shuffled(ds, 15)), cap)


def load_arc(cap):
    from datasets import load_dataset

    check_license("arc", ARC_HF)
    examples = []
    for cfg in ARC_CONFIGS:
        examples += list(load_dataset(ARC_HF, cfg, split="train", cache_dir=HF_CACHE))

    def build(r):
        texts, labels = r["choices"]["text"], r["choices"]["label"]
        if r["answerKey"] not in labels:
            return None
        options = "; ".join(f"{lab}) {_one_line(txt)}" for lab, txt in zip(labels, texts))
        return _mkrow(f"{_one_line(r['question'])} Options: {options}", _one_line(texts[labels.index(r["answerKey"])]), "arc")

    return collect_wide_rows("arc", (build(r) for r in _shuffled(examples, 16)), cap)


def load_ecqa(cap):
    from datasets import load_dataset

    check_license("ecqa", ECQA_HF)
    ds = load_dataset(ECQA_HF, split="train", cache_dir=HF_CACHE)

    def build(r):
        options = "; ".join(_one_line(r[f"q_op{k}"]) for k in range(1, 6) if r.get(f"q_op{k}"))
        explanation = _join_lines(r.get("taskB") or r.get("taskA_pos") or "")
        if not explanation or not r.get("q_ans"):
            return None
        return _mkrow(f"{_one_line(r['q_text'])} Options: {options}", f"{_one_line(r['q_ans'])}. {explanation}", "ecqa")

    return collect_wide_rows("ecqa", (build(r) for r in _shuffled(ds, 17)), cap)


ESNLI_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


def load_esnli_expl(cap):
    from datasets import load_dataset

    check_license("esnli_expl", ESNLI_HF)
    ds = load_dataset(ESNLI_HF, split="train", cache_dir=HF_CACHE, trust_remote_code=True)

    def build(r):
        label = ESNLI_LABELS.get(int(r["label"]))
        explanation = _one_line(r["explanation_1"])
        if label is None or not explanation:
            return None
        return _mkrow(f"Premise: {_one_line(r['premise'])} Hypothesis: {_one_line(r['hypothesis'])}", f"{label}, because {explanation}", "esnli_expl")

    return collect_wide_rows("esnli_expl", (build(r) for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 18)), cap)


def load_xsum(cap):
    from datasets import load_dataset

    check_license("xsum", XSUM_HF)
    ds = load_dataset(XSUM_HF, split="train", cache_dir=HF_CACHE)
    cands = (_mkrow(_one_line(r["document"]), _one_line(r["summary"]), "xsum") for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 19))
    return collect_wide_rows("xsum", cands, cap)


# ---- Round 39: the license-clean stand-ins for sciq and xsum (the row builders are module-level so tests can run them on real rows) ----------
def build_qasc_row(r):
    """QASC (8-way science multiple choice, each question made by chaining two facts): 'question Context: fact1 fact2 Options: A) ...; B) ...' ->
    the text of the right option. The two facts are the passage the answer is derived from, like sciq's support text; the options make the answer
    determined (as in arc). None for a row whose answer key is not among its labels (the unlabelled test split)."""
    labels, texts = r["choices"]["label"], r["choices"]["text"]
    if r["answerKey"] not in labels:
        return None
    facts = _join_lines("\n".join(f for f in (_one_line(r["fact1"]), _one_line(r["fact2"])) if f))      # "fact one. Fact two." (fact1 has no final stop)
    context = f" Context: {facts}" if facts else ""
    options = "; ".join(f"{lab}) {_one_line(txt)}" for lab, txt in zip(labels, texts))
    return _mkrow(f"{_one_line(r['question'])}{context} Options: {options}", _one_line(texts[labels.index(r["answerKey"])]), "qasc")


# Daily Mail articles (about a third of the data) open with a byline and time stamps that are metadata, not content, and would use up the
# 220-word input cap: "By . Leon Watson . PUBLISHED: . 10:31 EST, 26 November 2013 . | . UPDATED: . 12:59 EST, 26 November 2013 . A survivalist ...".
# Only this exact leading pattern is removed (measured: all 196 of the 'By . ' openings in 600 real rows match, 98 with the stamp and 98 byline only,
# and none keeps a stamp).
CNN_BYLINE = re.compile(r"^By \. [^.]{1,60}? \. (?:PUBLISHED: \. [^.|]{1,60}? \. \| \. UPDATED: \. [^.|]{1,60}? \. )?")


def clean_cnn_article(text):
    """The article (already on one line) without a leading Daily Mail byline / time stamp; any other text, and a text that would be left empty, is unchanged."""
    cleaned = CNN_BYLINE.sub("", text, count=1)
    return cleaned if cleaned.strip() else text


def clean_cnn_highlights(text):
    """The highlights (one bullet per line, each ending ' .', a tokenization artifact of the corpus) as one summary: lines joined as _join_lines does,
    and the space before a sentence-final full stop removed so that it reads like the article text (86% of the article sentences end 'word.')."""
    return re.sub(r" \.(?=\s|$)", ".", _join_lines(text))


def build_cnn_dailymail_row(r):
    return _mkrow(clean_cnn_article(_one_line(r["article"])), clean_cnn_highlights(r["highlights"]), "cnn_dailymail")


def load_qasc(cap):
    from datasets import load_dataset

    check_license("qasc", QASC_HF)
    ds = load_dataset(QASC_HF, split="train", cache_dir=HF_CACHE)
    return collect_wide_rows("qasc", (build_qasc_row(r) for r in _shuffled(ds, 20)), cap)


def load_cnn_dailymail(cap):
    from datasets import load_dataset

    check_license("cnn_dailymail", CNN_DAILYMAIL_HF)
    ds = load_dataset(CNN_DAILYMAIL_HF, "3.0.0", split="train", cache_dir=HF_CACHE)
    cands = (build_cnn_dailymail_row(r) for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 21))
    return collect_wide_rows("cnn_dailymail", cands, cap)


# ---- Round 44: the balanced mix. Every builder drops a row whose input is over the word cap instead of cutting it (truncate_input=False): the answer of a reading,
# multi-hop or rule question depends on the end of the passage, and a chat prompt cut off no longer matches its reply.
def build_dolly_open_row(r):
    """Dolly rows WITHOUT a context passage (brainstorming, classification, creative writing, general and open QA): instruction -> response. The complement of dolly_ctx,
    which keeps the rows that have one, so no row is in both."""
    if _as_text(r["context"]).strip():
        return None
    return _mkrow(_one_line(r["instruction"]), _join_lines(r["response"]), "dolly_open", truncate_input=False)


def oasst1_pairs(messages):
    """(prompt, answer) pairs of OpenAssistant messages: the best-ranked (rank 0) English assistant reply to a top-level English prompt, neither deleted nor
    failing review. A reply deeper in a conversation depends on turns that are not in the pair, so only the first exchange is used."""
    msgs = list(messages)
    by_id = {m["message_id"]: m for m in msgs}
    pairs = []
    for m in msgs:
        if m["role"] != "assistant" or m["lang"] != "en" or m["rank"] != 0 or m.get("deleted") or m.get("review_result") is False:
            continue
        parent = by_id.get(m["parent_id"])
        if parent is None or parent["role"] != "prompter" or parent["parent_id"] is not None or parent["lang"] != "en" or parent.get("deleted"):
            continue
        pairs.append((parent["text"], m["text"]))
    return pairs


def build_oasst1_row(pair):
    return _mkrow(_join_lines(pair[0]), _join_lines(pair[1]), "oasst1", truncate_input=False)


def build_quartz_row(r):
    """QuaRTz (two-option science questions about a qualitative relation, with the sentence that states the relation): as qasc, 'question Context: paragraph Options: A) ...;
    B) ...' -> the text of the right option. None when the answer key is not among the labels."""
    labels, texts = r["choices"]["label"], r["choices"]["text"]
    if r["answerKey"] not in labels:
        return None
    para = _one_line(r["para"])
    context = f" Context: {para}" if para else ""
    options = "; ".join(f"{lab}) {_one_line(txt)}" for lab, txt in zip(labels, texts))
    return _mkrow(f"{_one_line(r['question'])}{context} Options: {options}", _one_line(texts[labels.index(r["answerKey"])]), "quartz", truncate_input=False)


def build_squad_v2_row(r):
    """SQuAD 2.0: 'question Context: passage' -> the first answer span. None for the unanswerable third of the questions (no span to write)."""
    answers = r["answers"]["text"]
    if not answers:
        return None
    return _mkrow(f"{_one_line(r['question'])} Context: {_one_line(r['context'])}", _one_line(answers[0]), "squad_v2", truncate_input=False)


def hotpot_gold_context(r):
    """The supporting sentences of a HotpotQA question (the two or so gold sentences out of ten paragraphs), in the dataset's order, as one line."""
    sentences = dict(zip(r["context"]["title"], r["context"]["sentences"]))
    out = []
    for title, i in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]):
        if title in sentences and 0 <= i < len(sentences[title]):
            out.append(_one_line(sentences[title][i]))
    return " ".join(out)


def build_hotpot_qa_row(r):
    """HotpotQA (distractor config): 'question Context: gold sentences' -> the answer (an entity, a number or yes / no). The ten-paragraph context would not fit the input cap."""
    context = hotpot_gold_context(r)
    if not context:
        return None
    return _mkrow(f"{_one_line(r['question'])} Context: {context}", _one_line(r["answer"]), "hotpot_qa", truncate_input=False)


def build_ruletaker_row(r):
    """RuleTaker: a short theory of facts and rules, a statement -> 'entailment' or 'not entailment'."""
    return _mkrow(f"{_one_line(r['question'])} Context: {_one_line(r['context'])}", _one_line(r["label"]), "ruletaker", truncate_input=False)


def build_strategyqa_row(r):
    """StrategyQA: a yes / no question that needs implicit steps, with the facts that answer it -> yes / no."""
    answer = {"true": "yes", "false": "no"}.get(_as_text(r["answer"]).strip().lower())
    if answer is None:
        return None
    facts = r["facts"]
    facts = " ".join(_one_line(f) for f in facts) if isinstance(facts, (list, tuple)) else _one_line(facts)
    context = f" Facts: {facts}" if facts else ""
    return _mkrow(f"{_one_line(r['question'])}{context}", answer, "strategyqa", truncate_input=False)


def build_ultrachat_row(r):
    """UltraChat: the first exchange of a conversation (user prompt -> assistant reply). None when the first two messages are not that."""
    msgs = r["messages"]
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
        return None
    return _mkrow(_join_lines(msgs[0]["content"]), _join_lines(msgs[1]["content"]), "ultrachat", truncate_input=False)


def load_dolly_open(cap):
    from datasets import load_dataset

    check_license("dolly_open", DOLLY_HF)
    ds = load_dataset(DOLLY_HF, split="train", cache_dir=HF_CACHE)
    return collect_wide_rows("dolly_open", (build_dolly_open_row(r) for r in _shuffled(ds, 22)), cap)


def load_oasst1(cap):
    from datasets import load_dataset

    check_license("oasst1", OASST1_HF)
    ds = load_dataset(OASST1_HF, split="train", cache_dir=HF_CACHE)
    return collect_wide_rows("oasst1", (build_oasst1_row(p) for p in _shuffled(oasst1_pairs(ds), 23)), cap)


def load_quartz(cap):
    from datasets import load_dataset

    check_license("quartz", QUARTZ_HF)
    examples = []
    for split in ("train", "validation"):               # the test split stays unused
        examples += list(load_dataset(QUARTZ_HF, split=split, cache_dir=HF_CACHE))
    return collect_wide_rows("quartz", (build_quartz_row(r) for r in _shuffled(examples, 24)), cap)


def load_squad_v2(cap):
    check_license("squad_v2", SQUAD_V2_HF)
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(SQUAD_V2_HF, SQUAD_V2_PARQUET, repo_type="dataset", cache_dir=HF_CACHE)
    rows = [r for r in pq.read_table(path).to_pylist() if r["answers"]["text"]]
    return collect_wide_rows("squad_v2", (build_squad_v2_row(r) for r in _shuffled(rows, 25)), cap)


def load_hotpot_qa(cap):
    from datasets import load_dataset

    check_license("hotpot_qa", HOTPOT_QA_HF)
    ds = load_dataset(HOTPOT_QA_HF, "distractor", split="train", cache_dir=HF_CACHE)
    return collect_wide_rows("hotpot_qa", (build_hotpot_qa_row(r) for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 26)), cap)


def load_ruletaker(cap):
    from datasets import load_dataset

    check_license("ruletaker", RULETAKER_HF)
    ds = load_dataset(RULETAKER_HF, split="train", cache_dir=HF_CACHE)
    return collect_wide_rows("ruletaker", (build_ruletaker_row(r) for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 27)), cap)


def load_strategyqa(cap):
    from datasets import load_dataset

    check_license("strategyqa", STRATEGYQA_HF)
    ds = load_dataset(STRATEGYQA_HF, split="train", cache_dir=HF_CACHE)
    return collect_wide_rows("strategyqa", (build_strategyqa_row(r) for r in _shuffled(ds, 28)), cap)


def load_ultrachat(cap):
    from datasets import load_dataset

    check_license("ultrachat", ULTRACHAT_HF)
    ds = load_dataset(ULTRACHAT_HF, split="train_sft", cache_dir=HF_CACHE)
    return collect_wide_rows("ultrachat", (build_ultrachat_row(r) for r in ds.shuffle(seed=HYPERPARAMS["global"]["seed"] + 29)), cap)


WIDE_LOADERS = {
    "gsm8k": lambda cfg: load_gsm8k(cfg["data"]["gsm8k_cap"]),
    "orca_math": lambda cfg: load_orca_math(cfg["data"]["orca_math_cap"]),
    "math_l1_3": lambda cfg: load_math_l1_3(cfg["data"]["math_l1_3_cap"]),
    "dolly_ctx": lambda cfg: load_dolly_ctx(cfg["data"]["dolly_ctx_cap"]),
    "sciq": lambda cfg: load_sciq(cfg["data"]["sciq_cap"]),
    "arc": lambda cfg: load_arc(cfg["data"]["arc_cap"]),
    "ecqa": lambda cfg: load_ecqa(cfg["data"]["ecqa_cap"]),
    "esnli_expl": lambda cfg: load_esnli_expl(cfg["data"]["esnli_expl_cap"]),
    "xsum": lambda cfg: load_xsum(cfg["data"]["xsum_cap"]),
    "qasc": lambda cfg: load_qasc(cfg["data"]["qasc_cap"]),
    "cnn_dailymail": lambda cfg: load_cnn_dailymail(cfg["data"]["cnn_dailymail_cap"]),
    "dolly_open": lambda cfg: load_dolly_open(cfg["data"]["dolly_open_cap"]),
    "oasst1": lambda cfg: load_oasst1(cfg["data"]["oasst1_cap"]),
    "quartz": lambda cfg: load_quartz(cfg["data"]["quartz_cap"]),
    "squad_v2": lambda cfg: load_squad_v2(cfg["data"]["squad_v2_cap"]),
    "hotpot_qa": lambda cfg: load_hotpot_qa(cfg["data"]["hotpot_qa_cap"]),
    "ruletaker": lambda cfg: load_ruletaker(cfg["data"]["ruletaker_cap"]),
    "strategyqa": lambda cfg: load_strategyqa(cfg["data"]["strategyqa_cap"]),
    "ultrachat": lambda cfg: load_ultrachat(cfg["data"]["ultrachat_cap"]),
}
WIDE_SOURCES = set(WIDE_LOADERS)
# What T2T_WIDE_SOURCES means when it is unset: the eleven sources of Rounds 28 to 39. The Round 44 sources are registered (a dataset built with them is trained on) but opt-in:
# naming them in T2T_WIDE_SOURCES (build_wide_dataset.sh ARM=bal does) is the only way into a build, so no existing arm changes what it builds.
DEFAULT_WIDE_SOURCES = ("gsm8k", "orca_math", "math_l1_3", "dolly_ctx", "sciq", "arc", "ecqa", "esnli_expl", "xsum", "qasc", "cnn_dailymail")
assert set(DEFAULT_WIDE_SOURCES) <= WIDE_SOURCES
assert set(WIDE_TARGET_CAPS) == WIDE_SOURCES and set(WIDE_INPUT_LENS) == WIDE_SOURCES and WORKED_SOLUTION_SOURCES <= WIDE_SOURCES


# --------------------------------------------------------------------------- #
# Compile (download + normalise + shuffle) and split (train/val, stratified)
# --------------------------------------------------------------------------- #
def check_text_escape_matches(recorded):
    """A dataset built with the text layer on (or off) must be used with the same setting: the weights trained on it learned its character
    space. Unset adopts the recorded setting (text_escape_settings); an explicit contradicting setting stops the run."""
    requested = text_escape_settings()
    if (requested or None) != (recorded or None):
        raise RuntimeError(f"{COMPILED_CSV} was built with the text layer {recorded or 'off'}, but this run asks for {requested or 'off'} "
                           f"(T2T_TEXT_ESCAPE={os.environ.get('T2T_TEXT_ESCAPE', '')!r}). Use the same setting, or another T2T_RUN_TAG.")


def selected_wide_sources():
    """T2T_WIDE_SOURCES (comma-separated, default DEFAULT_WIDE_SOURCES: the eleven of Rounds 28 to 39) for a dataset built with T2T_EXTEND_FROM."""
    raw = os.environ.get("T2T_WIDE_SOURCES", "").strip()
    names = [n.strip() for n in raw.split(",") if n.strip()] if raw else sorted(DEFAULT_WIDE_SOURCES)
    bad = sorted(set(names) - WIDE_SOURCES)
    if bad or len(set(names)) != len(names):
        raise ValueError(f"T2T_WIDE_SOURCES must be distinct names from {sorted(WIDE_SOURCES)}, got {raw!r}")
    return names


def compile_dataset():
    unknown = sorted(set(INPUT_LEN_OVERRIDES) - set(SOURCE_LOADERS) - set(WIDE_LOADERS))
    if unknown:
        raise KeyError(f"T2T_INPUT_LEN_OVERRIDES names unknown source(s) {unknown}; sources are {sorted(set(SOURCE_LOADERS) | set(WIDE_LOADERS))}")
    if EXTEND_SUFFIX and not os.path.isfile(COMPILED_CSV):
        return compile_extended_dataset()
    caps = data_caps_signature()
    if os.path.isfile(COMPILED_CSV):
        have = LEGACY_CAPS
        if os.path.isfile(COMPILED_META):
            with open(COMPILED_META) as f:
                have = json.load(f).get("caps", LEGACY_CAPS)
        caps, adopted = adopt_recorded_caps(have, caps, bool(RUN_SUFFIX), bool(os.environ.get("T2T_INPUT_LEN_OVERRIDES", "").strip()))
        if adopted:
            print(f"[data] T2T_INPUT_LEN_OVERRIDES is not set: using the caps recorded for the tagged dataset {COMPILED_CSV}: {caps}")
        check_compiled_caps(have, caps, COMPILED_CSV, tagged=bool(RUN_SUFFIX))
        check_text_escape_matches(dataset_manifest().get("text_escape"))
        print(f"[data] compiled dataset already present at {COMPILED_CSV} (input caps {caps}; text layer {dataset_manifest().get('text_escape') or 'off'}"
              + (f"; extends {dataset_manifest()['extends']}" if dataset_manifest().get("extends") else "")
              + (f"; full-data build, target caps {dataset_manifest().get('target_caps')}" if dataset_manifest().get("full") else "") + ")")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    if INPUT_LEN_OVERRIDES or RUN_SUFFIX:
        print(f"[data] building {COMPILED_CSV} with input caps {caps}")

    all_rows = []
    for name, loader in SOURCE_LOADERS.items():
        try:
            rows = loader(HYPERPARAMS)
            print(f"[data] {name}: {len(rows)} rows")
            all_rows.extend(rows)
        except Exception as e:
            print(f"[data] SKIP source '{name}' — could not prepare ({e})")

    if not all_rows:
        raise RuntimeError("No text_to_text data sources could be prepared.")

    # Inbuilt shuffling of the entire compiled dataset (interleaves sources).
    random.Random(HYPERPARAMS["global"]["seed"]).shuffle(all_rows)

    _write_csv(COMPILED_CSV, all_rows)
    meta = {"caps": caps, "rows": len(all_rows), "per_source": dict(Counter(r["source"] for r in all_rows))}
    if text_escape_settings():
        meta["text_escape"] = text_escape_settings()
    with open(COMPILED_META, "w") as f:
        json.dump(meta, f, indent=2)
    reset_dataset_manifest()
    print(f"[data] wrote {len(all_rows)} compiled rows -> {COMPILED_CSV}")


def compile_extended_dataset():
    """T2T_EXTEND_FROM=<base tag>: compiled<tag>.csv holds only the NEW sources (WIDE_LOADERS); the base tag's rows are copied, split intact, by
    split_extended_dataset. A source named in T2T_WIDE_SOURCES that yields nothing (or is refused by the license gate) stops the build, so a network
    hiccup cannot silently change the mix. Nothing of the base dataset is modified."""
    base_meta_path = os.path.join(DATA_DIR, f"compiled{EXTEND_SUFFIX}.meta.json")
    for path in (os.path.join(DATA_DIR, f"train{EXTEND_SUFFIX}.csv"), os.path.join(DATA_DIR, f"val{EXTEND_SUFFIX}.csv")):
        if not os.path.isfile(path):
            raise RuntimeError(f"T2T_EXTEND_FROM={EXTEND_SUFFIX[1:]!r}: {path} is missing; build that dataset first")
    base_meta = {}
    if os.path.isfile(base_meta_path):
        with open(base_meta_path) as f:
            base_meta = json.load(f)
    base_caps = base_meta.get("caps", LEGACY_CAPS)
    if base_caps.get("max_input_len") != HYPERPARAMS["global"]["max_input_len"]:
        raise RuntimeError(f"the base dataset was built with max_input_len {base_caps.get('max_input_len')}, this run has "
                           f"{HYPERPARAMS['global']['max_input_len']}")
    names = selected_wide_sources()
    settings = text_escape_settings()
    caps = {"max_input_len": base_caps["max_input_len"],
            "input_len_overrides": dict(sorted({**base_caps.get("input_len_overrides", {}),
                                                **{n: WIDE_INPUT_LENS[n] for n in names}, **INPUT_LEN_OVERRIDES}.items()))}
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"[data] building {COMPILED_CSV} as an extension of the {EXTEND_SUFFIX[1:]!r} dataset: sources {names}, text layer {settings or 'off'}, caps {caps}")
    rows, failed = [], {}
    for name in names:
        try:
            got = WIDE_LOADERS[name](HYPERPARAMS)
            print(f"[data] {name}: {len(got)} rows")
            rows.extend(got)
        except Exception as e:
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"[data] FAILED source '{name}': {failed[name]}")
    if failed:
        raise RuntimeError(f"T2T_WIDE_SOURCES could not all be built: {failed}. Nothing was written; fix them or drop them from T2T_WIDE_SOURCES.")
    random.Random(HYPERPARAMS["global"]["seed"]).shuffle(rows)
    _write_csv(COMPILED_CSV, rows)
    meta = {"caps": caps, "rows": len(rows), "per_source": dict(Counter(r["source"] for r in rows)),
            "extends": EXTEND_SUFFIX[1:], "stage2_set": "wide", "wide_sources": names, "licenses": dict(_LICENSE_LOG), "dropped": dict(_WIDE_DROPS),
            "full": WIDE_FULL, "target_caps": dict(wide_target_caps()), "math_levels": list(MATH_LEVELS)}
    if settings:
        meta["text_escape"] = settings
    with open(COMPILED_META, "w") as f:
        json.dump(meta, f, indent=2)
    reset_dataset_manifest()
    print(f"[data] wrote {len(rows)} new rows -> {COMPILED_CSV} (the base rows are copied when the split is built)")


def escape_row(row, settings):
    """A copy of a CSV row with the text layer applied to input, target and aux (rows copied from a dataset built without it)."""
    out = dict(row)
    out["input"], out["target"], out["aux"] = escape_text(row["input"], settings), escape_text(row["target"], settings), escape_aux(row.get("aux", ""), settings)
    return out


def split_extended_dataset():
    """train/val of an extension: the base tag's rows with their split exactly as it was (deepmind_math train rows reduced to
    HYPERPARAMS['data']['wide_deepmind_train_rows'] so synthetic arithmetic is no longer 90% of stage 2; the validation rows are all kept), plus the
    new sources split per source like split_dataset does. With the text layer on, the copied rows are escaped here (the base was built without it)."""
    base = effective_extend_suffix()
    base_meta_path = os.path.join(DATA_DIR, f"compiled{base}.meta.json")
    base_meta = {}
    if os.path.isfile(base_meta_path):
        with open(base_meta_path) as f:
            base_meta = json.load(f)
    settings = text_escape_settings()
    base_settings = base_meta.get("text_escape") or None
    if base_settings and (base_settings != settings):
        raise RuntimeError(f"the base dataset {base[1:]!r} was built with the text layer {base_settings}; an extension must use the same setting (now {settings})")
    gcfg = HYPERPARAMS["global"]
    base_train = load_csv_rows(os.path.join(DATA_DIR, f"train{base}.csv"))
    base_val = load_csv_rows(os.path.join(DATA_DIR, f"val{base}.csv"))
    rng = random.Random(gcfg["seed"] + 3)
    keep_dm = HYPERPARAMS["data"]["wide_deepmind_train_rows"]
    dm_idx = [i for i, r in enumerate(base_train) if r["source"] == "deepmind_math"]
    drop = set(rng.sample(dm_idx, len(dm_idx) - keep_dm)) if keep_dm is not None and len(dm_idx) > keep_dm else set()
    base_train = [r for i, r in enumerate(base_train) if i not in drop]
    if settings and not base_settings:
        base_train = [escape_row(r, settings) for r in base_train]
        base_val = [escape_row(r, settings) for r in base_val]
    new_rows = load_csv_rows(COMPILED_CSV)
    by_source = {}
    for r in new_rows:
        by_source.setdefault(r["source"], []).append(r)
    rng = random.Random(gcfg["seed"] + 1)
    new_train, new_val = [], []
    print(f"[data] extension of {base[1:]!r}: base train {len(base_train)} (deepmind_math rows dropped {len(drop)}), base val {len(base_val)}; new sources:")
    for source, srows in sorted(by_source.items()):
        rng.shuffle(srows)
        n_val = max(1, int(len(srows) * gcfg["val_fraction"]))
        new_val.extend(srows[:n_val])
        new_train.extend(srows[n_val:])
        print(f"[data]   {source}: {len(srows) - n_val} train / {n_val} val ({len(srows)} total)")
    train_rows, val_rows = base_train + new_train, base_val + new_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    _write_csv(TRAIN_CSV, train_rows)
    _write_csv(VAL_CSV, val_rows)
    print(f"[data] split -> train={len(train_rows)} val={len(val_rows)}")


def split_dataset():
    if os.path.isfile(TRAIN_CSV) and os.path.isfile(VAL_CSV):
        print("[data] train/val split already present")
        return
    if effective_extend_suffix():
        return split_extended_dataset()

    rows = load_csv_rows(COMPILED_CSV)
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)

    rng = random.Random(HYPERPARAMS["global"]["seed"] + 1)
    val_frac = HYPERPARAMS["global"]["val_fraction"]
    train_rows, val_rows = [], []
    print("[data] per-source train/val split:")
    for source, srows in sorted(by_source.items()):
        rng.shuffle(srows)
        n_val = max(1, int(len(srows) * val_frac))
        val_rows.extend(srows[:n_val])
        train_rows.extend(srows[n_val:])
        print(f"[data]   {source}: {len(srows) - n_val} train / {n_val} val "
              f"({len(srows)} total)")

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    _write_csv(TRAIN_CSV, train_rows)
    _write_csv(VAL_CSV, val_rows)
    print(f"[data] split -> train={len(train_rows)} val={len(val_rows)}")


def ensure_dataset_ready():
    compile_dataset()
    split_dataset()


# --------------------------------------------------------------------------- #
# Frozen text encoder (loaded from enc_pre.py's best checkpoint)
# --------------------------------------------------------------------------- #
class FrozenTextEncoderWrapper(nn.Module):
    """Wraps the frozen text encoder. Runs its forward pass under fp16
    autocast on CUDA (instead of a literal .half() conversion -- see module
    docstring) when half precision is enabled, and always stays in eval mode
    regardless of the outer model's train()/eval() state."""

    def __init__(self, encoder, half_precision):
        super().__init__()
        self.encoder = encoder
        self.half_precision = half_precision

    def forward(self, x):
        device = next(self.encoder.parameters()).device
        if self.half_precision and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self.encoder(x)
            return out.float()
        return self.encoder(x)

    def forward_tokens(self, *args, **kwargs):
        return self.encoder.forward_tokens(*args, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()          # frozen encoder never leaves eval mode
        return self


def find_frozen_encoder_weights():
    return find_weights("text_encoder", "best") or find_weights("text_encoder", "latest")


def build_model(device, d_model, half_precision, checkpoint_prefix="t2t", fallback_prefix=None):
    from models.OverallModel import MultimodalModel
    from models.Encoders.TextEncoder import createTextEnc

    model = MultimodalModel(dim=d_model, text_only=True).to(device)

    raw_encoder = createTextEnc(dim=d_model).to(device)
    best = find_frozen_encoder_weights()
    if best:
        raw_encoder.load_weights(best, map_location=device)
        print(f"[t2t] frozen text encoder loaded from {os.path.basename(best)}")
    else:
        print("[t2t] WARNING: no trained text encoder found via optimal grep in "
              f"{WEIGHTS_DIR}; using a randomly initialised (untrained) text encoder")
    raw_encoder.eval()
    for p in raw_encoder.parameters():
        p.requires_grad_(False)

    frozen = FrozenTextEncoderWrapper(raw_encoder, half_precision).to(device)
    model.encoder_registry.remove_encoder("text")
    model.encoder_registry.add_encoder("text", frozen)
    model.expert_registry.set_pipeline(
        text_encoder=frozen, combiner=model.combine, router=model.router,
    )

    # ---- Warm-start combine/router/expert_registry from this stage's own --- #
    # ---- prior progress, if any -- falling back to another stage's finished  #
    # ---- weights only when this stage has never started at all ------------ #
    # "best" first, "latest" as a fallback (e.g. early in a run before any
    # val_loss improvement has landed yet, only "latest" exists) -- this is
    # the generic "give me the best available starting point" lookup used
    # everywhere else in this project (frozen encoders, text_output in the
    # other *_to_text.py scripts). A run resuming its own exact mid-epoch
    # progress needs "latest" specifically and overrides this in train_stage()
    # (see train_stage()'s resume logic) -- build_model() itself doesn't need
    # to know or care whether it's being called for a fresh stage, a resume,
    # or another script reusing these weights entirely.
    #
    # checkpoint_prefix/fallback_prefix (see STAGE1_SOURCES/STAGE2_SOURCES):
    # tries checkpoint_prefix's own files first, then fallback_prefix's if
    # given and nothing was found under checkpoint_prefix -- covers both
    # "this stage hasn't started yet, inherit the prior stage's finished
    # weights" (fallback_prefix hits) and "this stage has its own progress to
    # resume" (checkpoint_prefix hits first, fallback_prefix never touched)
    # with the same lookup, no separate branching needed. Stage 1 passes
    # fallback_prefix=None (starts from scratch, nothing to inherit).
    def _warm_start(module, component_suffix, label):
        prefixes = (checkpoint_prefix, fallback_prefix) if fallback_prefix else (checkpoint_prefix,)
        for prefix in prefixes:
            # Same corrupt-file tolerance as _load_weights_with_fallback (a
            # truncated write from a flaky GPFS save shouldn't crash every
            # subsequent run that warm-starts from it) -- order is "best"
            # then "latest" here rather than _load_weights_with_fallback's
            # "latest"-then-"best", since build_model() wants the generic
            # best available starting point, not this exact run's precise
            # progress.
            for tag in ("best", "latest"):
                path = find_weights(f"{prefix}_{component_suffix}", tag)
                if not path:
                    continue
                try:
                    _load_weights_tolerant(module, path, device)
                    print(f"[t2t] warm-started {label} from {os.path.basename(path)}")
                    return
                except Exception as e:
                    print(f"[t2t] {os.path.basename(path)} is unreadable ({e}); "
                          f"deleting it and trying an older checkpoint")
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        print(f"[t2t] no {label} checkpoint found; using a fresh (randomly initialised) one")

    _warm_start(model.combine, "combine", "combine")
    _warm_start(model.router, "router", "router")
    _warm_start(model.expert_registry, "expert_registry", "expert_registry")

    # Belt-and-suspenders: add_encoder() now matches the registered module's
    # own device (see EncRegistry.py), but re-syncing the whole model here
    # too costs nothing and catches this whole bug class regardless of how
    # a future encoder swap is implemented.
    model = model.to(device)
    return model


# --------------------------------------------------------------------------- #
# Core forward helpers (mirrors dim_tune.py's encode_to_state / teacher
# forcing, extended to also surface the ACT ponder cost)
# --------------------------------------------------------------------------- #
# T2T_DECODER_TOKEN_MEMORY=1 (with the same variable read by createTextOutputExpert): every state returned by encode_to_state carries the
# encoder's token-level output as `state.token_memory`; the decoder's gated token-memory attention reads it from there, so no signature
# between here and the decoder changes. Off by default (nothing is attached).
TOKEN_MEMORY = os.environ.get("T2T_DECODER_TOKEN_MEMORY", "0") == "1"


def _encode_to_state_with_token_memory(model, text, return_gate_logits, return_encoder_memory):
    encodings = model.encode(text, "text")
    if return_gate_logits:
        combined, _, _, gate_stats, memory = model.combine(encodings, return_gate_stats=True, return_memory=True)
    else:
        combined, _, _, memory = model.combine(encodings, return_memory=True)
        gate_stats = None
    _, state = model.router(combined)
    state.token_memory = memory
    if return_gate_logits:
        return state, gate_stats["raw_logits"]
    if return_encoder_memory:
        return state, memory, combined
    return state


def encode_to_state(model, text, return_gate_logits=False, return_encoder_memory=False):
    """``return_gate_logits=True`` additionally returns combine's raw (pre-
    sigmoid, pre-floor) salience logits -- see AdaptiveAttentionPooling's
    return_gate_stats and salience_diversity_loss/salience_margin_loss below.

    ``return_encoder_memory=True`` additionally returns combine.encoder's own
    pre-pooling output AND combine.pool's own output (see
    encoder_koleo_loss/pool_koleo_loss below) -- added once a real harness
    run (slurm-4800583) showed state_sim_within/across and
    unique_pred_fraction repeatedly relapsing into collapse well after the
    ReZero architecture fix (EncCombine.py's LinearAttentionBlock/
    HybridLinearEncoderLayer/AdaptiveAttentionPooling, Logic.py's
    RoutingLogic) landed, with the newly-added gate values themselves
    staying small throughout (so "the gates reopened" wasn't the mechanism
    -- see gate_scale_summary) -- nothing in this file had ever directly
    regularized combine.encoder's/combine.pool's own output; every existing
    anti-collapse term (koleo_loss, decoder_diversity_loss, salience terms)
    acts several layers downstream of them instead, which is a plausible
    reason the underlying (still-trainable) layer weights behind those
    gates could drift toward a collapse-inducing direction with nothing to
    stop them. ``combined`` (combine.pool's output) was already computed by
    every call path below regardless of this flag -- this just also
    returns it, no extra forward pass needed.

    Default False on both keeps every existing call site's plain-tensor
    return untouched; only train_stage's main loop / batch-boundary block
    opt in, since only they need a live gradient path."""
    if TOKEN_MEMORY:
        return _encode_to_state_with_token_memory(model, text, return_gate_logits, return_encoder_memory)
    encodings = model.encode(text, "text")
    if return_gate_logits:
        combined, _, _, gate_stats = model.combine(encodings, return_gate_stats=True)
        _, state = model.router(combined)
        return state, gate_stats["raw_logits"]
    if return_encoder_memory:
        combined, _, _, memory = model.combine(encodings, return_memory=True)
        _, state = model.router(combined)
        return state, memory, combined
    combined, _, _ = model.combine(encodings)
    _, state = model.router(combined)
    return state


def koleo_loss(embeddings, chunk_size=16, eps=1e-8):
    """Sablayrolles et al. 2018: encourages embeddings within a (small) batch to
    spread out uniformly via -log(distance to nearest neighbour). Computed in
    chunks of ``chunk_size`` (DINOv3's "small batches of 16"). Identical to
    enc_pre.py's koleo_loss (already validated there for the vision SSL
    pretraining pipeline) -- duplicated here rather than imported, matching this
    codebase's convention of each *_to_text.py script staying self-contained
    and independently launchable.

    Root-cause fix for the "always True" free-run collapse (see
    HYPERPARAMS["reward"]["koleo_coef"]'s comment and train_stage's call site):
    applied directly to a batch of `state`'s pooled representations, this is
    what actually stopped state's bulk direction from collapsing toward
    near-identical across every input during real training -- something none
    of nine different decoder-side interventions (masking, self-attention
    blocking, cosine attention, boosted cross-attention LR, direct injection)
    managed to do, since none of them addressed the collapse at its source."""
    x = F.normalize(embeddings, dim=-1, eps=eps)
    n = x.size(0)
    if n < 2:
        return torch.zeros((), device=x.device)
    losses = []
    for i in range(0, n, chunk_size):
        chunk = x[i:i + chunk_size]
        if chunk.size(0) < 2:
            continue
        dots = chunk @ chunk.t()
        dots.fill_diagonal_(-2.0)
        nn_idx = dots.argmax(dim=1)
        dist = (chunk - chunk[nn_idx]).pow(2).sum(dim=-1).add(eps).sqrt()
        losses.append(-torch.log(dist).mean())
    if not losses:
        return torch.zeros((), device=x.device)
    return torch.stack(losses).mean()


def salience_diversity_loss(raw_logits, target_std=2.0):
    """Penalizes AdaptiveAttentionPooling's salience_head degenerating into an
    input-independent constant (see EncCombine.py's salience_floor comment and
    this module's collapse postmortem, part 2): koleo_loss alone wasn't
    enough because it operates on L2-normalized pooled state, so a salience
    gate that collapses to the *same* value for every token and every example
    is invisible to it (a shared scale factor cancels out under
    normalization) -- yet real training hit exactly that: gate_salience_mean
    pinned at a single saturated value (1.0, then salience_floor) for dozens
    of epochs straight. This is a hinge on raw_logits' per-example std across
    the query dimension, active only below target_std, so genuinely
    low-entropy inputs (a handful of clearly-salient tokens, rest clearly
    not) aren't penalized -- only the degenerate case where every query slot
    converges to the exact same gate value is."""
    std = raw_logits.squeeze(-1).std(dim=1)   # [B]
    return F.relu(target_std - std).mean()


def salience_margin_loss(raw_logits, margin=6.0):
    """Cheap structural safety net alongside salience_diversity_loss: a hinge
    on |raw_logits| itself, active only beyond `margin` (well past where
    sigmoid's gradient is already vanishing), discouraging the logit from
    saturating deep enough into either tail to become a dead gate in the
    first place. Same defensive spirit as salience_floor, addressing the
    logit rather than only the sigmoid's output range."""
    overflow = (raw_logits.abs() - margin).clamp(min=0)
    return overflow.pow(2).mean()


def teacher_forced_forward(expert, state, tgt_in):
    device = tgt_in.device
    T = tgt_in.size(1)
    emb = expert.token_embedding(tgt_in) * math.sqrt(expert.d_model)
    emb = emb + expert._sincos_pos_embed(T, device)
    tgt_mask = expert._causal_mask(T, device)
    weighted_h, ponder_cost = expert._recursive_decode(emb, state, None, tgt_mask)
    logits = expert.output_proj(weighted_h)
    return logits, ponder_cost


def _scheduled_sampling_tgt_in(expert, state, codec, device, T_in):
    """Free-run (no_grad, greedy) rollout from the model's OWN current policy,
    re-tokenized and padded/truncated to T_in, to condition the (still fully
    differentiable) teacher-forced pass on -- while tgt_out stays the true
    gold continuation. Exposes the supervised loss to the model's own drift,
    which nothing else in compute_task_loss does (every other term
    conditions on the true gold prefix). Greedy (top_k=1), matching
    evaluate_rewards' rationale -- targets the deterministic collapse mode
    actually observed ("True" every time), not stochastic sampling noise."""
    with torch.no_grad():
        gen_text, _ = expert.forward(state, max_length=T_in, top_k=1)
    ids = codec.sp.encode_as_ids(gen_text[0] if gen_text else "")
    ids = [BOS_ID] + ids[: T_in - 1]
    ids = ids + [PAD_ID] * (T_in - len(ids))
    return torch.tensor([ids], dtype=torch.long, device=device)


def compute_task_loss(expert, state, target_text, codec, device, coefs, label_smoothing,
                      source=None, scheduled_sampling_prob=0.0, rng=None,
                      return_probs0=False, brier_coef=None, blank_answer_penalty_coef=None,
                      repetition_penalty_coef=None, content_closeness_coef=None):
    """Composite training objective: teacher-forced CE (the differentiable
    proxy for the exact-match / ROUGE-L reward) plus small length, ponder-cost
    and Brier-calibration terms. See module docstring for the reasoning.
    ``brier_coef``/``blank_answer_penalty_coef``/``repetition_penalty_coef``/
    ``content_closeness_coef``: the resolved scalar weights for their
    respective scheduled terms (see scheduled_coef/HYPERPARAMS["reward"]'s
    "_start"/"_end" pairs) -- train_stage's main loop resolves each itself
    (it has global_step/total_steps in scope) and passes them in, keeping
    this function a pure function of its inputs rather than recomputing
    training progress itself. Callers with no meaningful training-progress
    concept of their own (validate/self_correct_step/tune) leave these at
    their defaults, which each fall back to that term's own "_end" value --
    the "mature model" weight, a reasonable flat constant for a
    non-training-loop call.
    ``source`` selects a longer target cap for tasks whose true answer
    doesn't fit the default (see HYPERPARAMS["global"]["max_target_len_overrides"]);
    left None for callers whose target is never one of those sources (e.g.
    self_correct_step's synthetic 'yes'/'no' verification target).
    ``scheduled_sampling_prob``/``rng``: with this probability, condition on
    the model's own free-run rollout instead of the true gold prefix (see
    _scheduled_sampling_tgt_in) -- left at their defaults (off) by every
    caller except train()'s main loop, so val_loss/tune/self_correct_step
    stay pure teacher-forced measurements.
    ``return_probs0=True`` additionally returns the row's first-position
    output distribution and whether that position is already correct (see
    decoder_diversity_loss/train_stage's call site) -- both reuse tensors
    already computed below for the brier term, no extra forward-pass work.
    Default False keeps every other call site's 2-tuple return untouched."""
    max_len = target_cap_for(source) if source else None
    tgt = codec.encode_target(target_text, device, max_len=max_len)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    if scheduled_sampling_prob > 0 and rng is not None and rng.random() < scheduled_sampling_prob:
        tgt_in = _scheduled_sampling_tgt_in(expert, state, codec, device, tgt_in.size(1))
    logits, ponder_cost = teacher_forced_forward(expert, state, tgt_in)

    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
        ignore_index=PAD_ID, label_smoothing=label_smoothing,
    )

    probs = F.softmax(logits, dim=-1)
    conf, pred_tok = probs.max(dim=-1)
    valid = (tgt_out != PAD_ID).float()
    correct = (pred_tok.detach() == tgt_out).float()
    brier = (((conf - correct) ** 2) * valid).sum() / valid.sum().clamp(min=1)

    length_term = valid.sum() / codec.max_len
    ponder_term = ponder_cost.mean() / expert.max_recursive_steps

    # Blank-answer penalty: directly penalizes P(EOS) at the very first
    # generated position when the gold answer isn't actually empty there.
    # Ordinary CE already penalizes any wrong token at position 0, but
    # treats "predicted EOS" the same as any other wrong token -- this adds
    # an *extra* cost specifically for the "gave up immediately" collapse
    # free-run generation was observed doing (see HYPERPARAMS["reward"]).
    # Covers every id that decodes to '' (PAD, BOS, EOS -- verified against the
    # real tokenizer in multimodal_bpe.model), not EOS alone. Greedy decoding
    # can emit PAD or BOS as its first token, which yields an empty output
    # without stopping generation, and the EOS-only version never penalized
    # that. Found by reading the code after slurm-4829832: the ab_off and ab_on
    # arms both sat on '' outputs with state diverse, so the blank-output
    # collapse was not coming from state.
    empty_decoding_ids = list(coefs["blank_penalty_ids"])
    empty_prob_at_start = probs[:, 0, empty_decoding_ids].sum(dim=-1)
    gold_not_empty = (~torch.isin(tgt_out[:, 0], torch.tensor(empty_decoding_ids, device=device))).float()
    blank_penalty = (empty_prob_at_start * gold_not_empty).mean()

    # Repetition penalty: penalizes the model for assigning high probability
    # to immediately repeating the token it was just fed, at every position
    # -- computed from the same teacher-forced logits, no extra generation
    # pass needed. Skips positions where the gold answer legitimately does
    # repeat the previous token, so this doesn't fight genuinely-repetitive
    # correct answers, only the excess probability mass beyond what's
    # actually correct there. Targets the "yes yes yes..."/"sesese..."
    # collapse free-run generation was observed doing.
    repeat_prob = probs.gather(-1, tgt_in.unsqueeze(-1)).squeeze(-1)
    gold_is_repeat = (tgt_out == tgt_in).float()
    repetition_penalty = ((repeat_prob * (1 - gold_is_repeat)) * valid).sum() / valid.sum().clamp(min=1)

    # Length-closeness bonus: unlike the two penalties above (only active
    # when generation goes badly wrong), this is a small *positive* signal,
    # active at every step, that continuously pulls the model's own
    # predicted output length toward the gold answer's actual length --
    # independent of whether the words themselves are right yet. An easier,
    # content-independent target to satisfy early on (get the length right
    # first, the words later) than waiting for content accuracy alone to
    # improve, and a positive complement to the penalties rather than only
    # ever punishing the worst failure modes.
    #
    # Computed from the model's own per-position P(EOS) under teacher
    # forcing, treated as a per-step hazard rate: P(stops exactly at
    # position t) = P(EOS at t) * P(hasn't already stopped before t) --
    # giving a fully differentiable "expected stopping length" to compare
    # against the gold length (any probability mass that never resolves to
    # EOS within this window is attributed to the window's own length, the
    # natural censored-case convention).
    #
    # Gated by correctness (see HYPERPARAMS["reward"]["length_closeness_gate_threshold"]):
    # ungated, this term rewards ANY short output on rows with a short gold
    # answer regardless of whether the words are right -- diagnosed as one
    # of two mechanisms (the other being an uncalibrated shared RL
    # baseline) behind a real training run's collapse to a fixed,
    # short-but-usually-wrong output ("True", see slurm-4631350
    # postmortem). Only rewards length-shaping on rows the model is
    # already mostly getting right under teacher forcing, using the
    # `correct` tensor already computed above for brier -- no extra
    # forward pass.
    eos_probs = probs[..., EOS_ID]                                       # [B, T]
    survival = torch.cumprod(1.0 - eos_probs, dim=1)                     # P(hasn't stopped by/at t)
    survived_before = torch.cat(
        [torch.ones_like(survival[:, :1]), survival[:, :-1]], dim=1)     # P(hasn't stopped before t)
    p_stop_at = survived_before * eos_probs                              # P(stops exactly at t)
    seq_len = logits.size(1)
    positions = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32).unsqueeze(0)
    expected_length = (p_stop_at * positions).sum(dim=1) + survival[:, -1] * seq_len
    gold_length = valid.sum(dim=1)
    per_row_length_gap = (expected_length - gold_length).abs()           # [B], kept per-row for gating
    row_correct_frac = (correct * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    length_gate = (row_correct_frac >= coefs["length_closeness_gate_threshold"]).float()
    length_closeness_term = (
        (per_row_length_gap * length_gate).sum() / length_gate.sum().clamp(min=1)
    ) / codec.max_len

    # Content-closeness term: bounded ([0, 1]) and linear, unlike CE's
    # unbounded log penalty -- rewards probability mass placed on the
    # correct token at each position, but doesn't let a single
    # genuinely-hard-to-know token (e.g. an obscure trivia_qa/nq_open
    # proper noun a from-scratch model has no realistic path to knowing)
    # produce the same runaway loss magnitude CE alone would. CE remains
    # the dominant, sharper signal for tokens the model actually can
    # learn; this softens the "avalanche" that otherwise makes giving up
    # on content (in favor of the learnable auxiliary terms above) the
    # path of least resistance during optimization.
    p_correct = probs.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1)       # [B, T]: P(correct token) at each position
    content_closeness_term = (
        1.0 - (p_correct * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    ).mean()

    resolved_brier_coef = brier_coef if brier_coef is not None else coefs["brier_coef_end"]
    resolved_blank_penalty_coef = (blank_answer_penalty_coef if blank_answer_penalty_coef is not None
                                   else coefs["blank_answer_penalty_coef_end"])
    resolved_repetition_penalty_coef = (repetition_penalty_coef if repetition_penalty_coef is not None
                                        else coefs["repetition_penalty_coef_end"])
    resolved_content_closeness_coef = (content_closeness_coef if content_closeness_coef is not None
                                       else coefs["content_closeness_coef_end"])
    loss = (
        coefs["task_loss_coef"] * ce
        + coefs["length_penalty_coef"] * length_term
        + coefs["ponder_cost_coef"] * ponder_term
        + resolved_brier_coef * brier
        + resolved_blank_penalty_coef * blank_penalty
        + resolved_repetition_penalty_coef * repetition_penalty
        + coefs["length_closeness_coef"] * length_closeness_term
        + resolved_content_closeness_coef * content_closeness_term
    )
    if return_probs0:
        probs0 = probs[:, 0, :].squeeze(0)
        pos0_correct = bool(correct[0, 0].item())
        return loss, ce.detach().item(), probs0, pos0_correct
    return loss, ce.detach().item()


def decoder_diversity_loss(probs0, recent_buffer, eps=1e-8):
    """Same nearest-neighbour-repulsion idea as koleo_loss (see its
    docstring), applied to the decoder's own first-token output
    distribution instead of the encoder's pooled state -- targets the
    "always predict the same word regardless of input" collapse directly,
    rather than whichever specific token that collapse currently happens to
    favor. Root-cause context: even with koleo_loss (state collapse) and
    the salience-gate diversity terms (gate collapse) both active and
    healthy, a real run (slurm-4695121) still collapsed to unconditionally
    predicting the single word 'The' for every source starting ~85% through
    a 50-epoch run -- the third distinct flavor of the same underlying
    mechanism this file keeps finding (previously 'True', then blank/EOS).
    Every prior fix patched the specific shortcut just observed; this one
    instead makes emitting the same output regardless of input expensive in
    general.

    recent_buffer holds detached probs[:, 0, :] vectors from recently
    processed rows (any source -- shared across the whole stage-1 mix,
    matching how the collapse itself was shared across all three sources).
    Compared against this rolling history instead of a live re-encoded
    batch (unlike koleo_loss) since this row's own probs0 must stay part of
    *this* row's graph for its own backward() call (train_stage does true
    per-row backward accumulation, so nothing later could re-use it) --
    this also means, unlike koleo_loss, no second forward pass is needed at
    all: probs0 is already computed by compute_task_loss's normal forward
    pass. Only ever applied on rows the model's position-0 prediction is
    still wrong on (see train_stage's call site) -- logi_glue legitimately
    has ~46 answers repeated constantly, so many of its rows should cluster
    near "True"/"False" in probability space, and this gate keeps the term
    from fighting that legitimate convergence (see
    length_closeness_gate_threshold's identical gating rationale)."""
    if len(recent_buffer) < 2:
        return torch.zeros((), device=probs0.device)
    x = F.normalize(probs0, dim=-1)
    bank = F.normalize(torch.stack(recent_buffer), dim=-1)
    dots = bank @ x
    nn_idx = dots.argmax()
    dist = (probs0 - recent_buffer[nn_idx]).pow(2).sum().add(eps).sqrt()
    return -torch.log(dist)


def decoder_diversity_batch_contrastive_loss(probs0_batch, gold_first_tokens, temperature, eps=1e-8):
    """P2.2 (see decoder_diversity_contrastive_coef's HYPERPARAMS comment
    for the full motivation): the "positive pull" decoder_diversity_loss
    structurally lacks. That term only ever repels probs0 from a rolling
    history buffer -- it has no notion of which rows' outputs SHOULD
    legitimately agree (e.g. logi_glue's real, frequent True/False repeats)
    vs. which merely happen to collide because the policy is
    content-blind. This term supplies that signal directly, within one
    optimizer-step batch: rows sharing the same gold first token are
    pulled together, rows with a different gold first token are pushed
    apart -- computed on the same L2-normalized probability-simplex
    representation decoder_diversity_loss already uses (not a separate
    embedding).

    Two branches, chosen per-row by whether that row has a same-gold
    partner in this batch:

    - Has a partner: standard batch-local supervised-contrastive loss
      (Khosla et al. 2020) -- pulls toward the positive(s), pushes apart
      from the negatives, via one softmax-normalised ratio.
    - No partner in this batch (the common case for trivia_qa/nq_open,
      whose answers are 97%+ unique -- a typical mixed-source batch often
      has ZERO shared gold tokens among them): falls back to plain mean
      cosine-similarity repulsion against every other row. Without this
      fallback, verified via a synthetic unit test, a row with no positive
      partner contributes EXACTLY ZERO regardless of whether its output
      has collapsed to match an unrelated row's -- precisely the failure
      mode this term exists to catch, and the more common batch
      composition than the "has a partner" branch given this project's
      source mix.

    probs0_batch: [B, V] stacked first-token output distributions, live
    graph -- requires a fresh batch-local forward pass to obtain (unlike
    decoder_diversity_loss's single row, probs0 for every row in the batch
    must be simultaneously live; the main per-row loop's own probs0 tensors
    are already freed by each row's own backward() by the time a batch
    boundary is reached -- see train_stage's call site, mirrors
    koleo_loss's identical "re-encode this batch once more, cheaply, for a
    batch-level term" pattern).
    gold_first_tokens: length-B list/tensor of each row's true first
    target-vocabulary id (tgt_out[:, 0] in compute_task_loss's terms)."""
    B = probs0_batch.size(0)
    if B < 2:
        return torch.zeros((), device=probs0_batch.device)
    x = F.normalize(probs0_batch, dim=-1)
    raw_sim = x @ x.t()                                                   # [B, B], cosine, [-1, 1]
    gold = torch.as_tensor(gold_first_tokens, device=probs0_batch.device)
    self_mask = torch.eye(B, dtype=torch.bool, device=probs0_batch.device)
    pos_mask = (gold.unsqueeze(0) == gold.unsqueeze(1)) & ~self_mask
    has_positive = pos_mask.any(dim=1)                                    # [B]

    losses = torch.zeros(B, device=probs0_batch.device, dtype=probs0_batch.dtype)
    if has_positive.any():
        sim = raw_sim / temperature
        exp_sim = torch.exp(sim - sim.max(dim=1, keepdim=True).values.detach())
        exp_sim = exp_sim.masked_fill(self_mask, 0.0)
        denom = exp_sim.sum(dim=1).clamp(min=eps)
        pos_sum = (exp_sim * pos_mask).sum(dim=1).clamp(min=eps)
        log_prob = torch.log(pos_sum) - torch.log(denom)
        losses = torch.where(has_positive, -log_prob, losses)
    no_positive = ~has_positive
    if no_positive.any():
        mean_sim_to_others = raw_sim.masked_fill(self_mask, 0.0).sum(dim=1) / (B - 1)
        losses = torch.where(no_positive, mean_sim_to_others, losses)
    return losses.mean()


def decoder_mode_mass_loss(probs0_batch, eps=1e-6):
    """Offline-test variant (see mode_mass_coef). Penalizes the probability the
    batch puts on its shared first-token mode, the token the batch-mean
    distribution favors most.

    loss = -log(1 - mean_over_batch p_b[mode]), with the mode detached.

    Why this form: decoder_diversity_loss and the contrastive term both repel
    rows from each other, and both have zero gradient once rows are identical
    (see CHANGELOG_collapse_fix_harness.md, Round 14), so they cannot pull a fully
    collapsed batch apart. This term penalizes the shared mode itself, so its
    gradient is largest exactly at full collapse (p_mode -> 1 gives 1/(1-p_mode)).
    Known cost: it also penalizes legitimate convergence on a common answer
    (logi_glue's ~46 repeated answers), the same tradeoff
    length_closeness_gate_threshold handles elsewhere. Only the offline harness
    test decides whether that costs more than it fixes.

    probs0_batch: [B, V] first-token distributions, live graph."""
    mean = probs0_batch.mean(dim=0)
    mode = int(mean.argmax().item())
    p_mode = probs0_batch[:, mode].mean()
    return -torch.log((1.0 - p_mode).clamp(min=eps))


def decoder_lr_param_groups(model, expert, base_lr, decoder_lr_scale=1.0):
    """Offline-test variant (see T2T_DECODER_LR_SCALE in collapse_fix_harness.py).
    Splits the trainable parameters into the decoder (the text_output expert) and
    everything else, and gives the decoder base_lr * decoder_lr_scale.

    With decoder_lr_scale=1.0 both groups get base_lr, which is the same update as
    one group. The default training path does not call this. Only the harness does.
    Every trainable parameter appears in exactly one group."""
    decoder_ids = {id(p) for p in expert.parameters()}
    decoder, rest = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decoder if id(p) in decoder_ids else rest).append(p)
    groups = [{"params": rest, "lr": base_lr}]
    if decoder:
        groups.append({"params": decoder, "lr": base_lr * decoder_lr_scale})
    return groups


def _buffer_diversity(buffer):
    """Diagnostic only (not a loss, no gradient) -- mean pairwise L2
    distance among decoder_diversity_loss's own rolling buffer entries.
    decoder_div's value alone can't distinguish "the buffer holds a
    genuinely diverse set of outputs and this row's nearest neighbor just
    happens to be close" from "the buffer itself has collapsed to a small,
    fixed set of shortcuts" (repulsion relocating the collapse rather than
    escaping it -- see decoder_diversity_loss's docstring for the collapse
    history this term fights). Logged alongside unique_pred_fraction so a
    future run can tell these two cases apart directly instead of
    re-deriving it from grepping sample-output logs after the fact."""
    if len(buffer) < 2:
        return 0.0
    bank = torch.stack(buffer)
    dists = torch.cdist(bank, bank, p=2)
    mask = ~torch.eye(dists.size(0), dtype=torch.bool, device=dists.device)
    return dists[mask].mean().item()


@torch.no_grad()
def gate_scale_summary(model):
    """Diagnostic only (no gradient) -- mean |value| of the ReZero-style
    residual gates added to EncCombine.py's LinearAttentionBlock/
    HybridLinearEncoderLayer/AdaptiveAttentionPooling and Logic.py's
    RoutingLogic (all init 0, see their own docstrings for the collapse
    investigation this fixed). A real harness run (slurm-4795036) showed
    unique_pred_fraction/state_sim_within/across recovering to genuinely
    healthy values early in training (something no run before these fixes
    ever did), then repeatedly relapsing back toward collapse over the
    following ~7000 steps despite every anti-collapse loss term fully
    ramped -- this logs the gates' own current magnitude so that relapse
    can be directly checked against "did these gates open back up into the
    same regime they started at exactly 0 to avoid" instead of guessing.
    Grouped by role rather than logging all 22 individual scalars: linear-
    attention layers' own attn/ffn gates (8 each), the 2 full-attention
    anchors' attn/ffn gates, pooling's single ffn gate, and the router's
    single state gate."""
    linear_attn, linear_ffn, full_attn, full_ffn = [], [], [], []
    for layer in model.combine.encoder.layers:
        if layer.use_linear_attn:
            linear_attn.append(layer.attn.residual_scale.abs().item())
            linear_ffn.append(layer.ffn_residual_scale.abs().item())
        else:
            full_attn.append(layer.attn_residual_scale.abs().item())
            full_ffn.append(layer.ffn_residual_scale.abs().item())
    return {
        "linear_attn_mean": sum(linear_attn) / len(linear_attn) if linear_attn else float("nan"),
        "linear_ffn_mean": sum(linear_ffn) / len(linear_ffn) if linear_ffn else float("nan"),
        "full_attn_mean": sum(full_attn) / len(full_attn) if full_attn else float("nan"),
        "full_ffn_mean": sum(full_ffn) / len(full_ffn) if full_ffn else float("nan"),
        "pool_ffn": model.combine.pool.ffn_residual_scale.abs().item(),
        "router_state": model.router.state_rezero.abs().item(),
    }


# --------------------------------------------------------------------------- #
# Scheduled supervised/RL blend (see HYPERPARAMS["reward"]'s schedule
# comment). Mirrors reasoning_to_text.py's reasoning_rl_term/_schedule_weights
# -- t2t_rl_term reuses the exact same single-sample REINFORCE mechanism
# (sampled generation + compute_reward_metric + a moving-average baseline),
# just for text_to_text.py specifically. Unlike reasoning_to_text.py, whose
# schedule lets RL reach 100% by the end, this one caps RL's share at
# HYPERPARAMS["reward"]["rl_ceiling"] (25-50%, tunable) so supervised
# learning always stays dominant -- this stage never hands the wheel fully
# to RL the way reasoning_to_text.py's does.
# --------------------------------------------------------------------------- #
def t2t_rl_term(expert, state, row):
    """Single-sample REINFORCE term for one training row: sample a
    generation from the current policy (gradients flow through its
    log-probability, not through the discrete sampling choice itself --
    the standard score-function estimator), score it with
    compute_reward_metric, and return (reward, logprob, entropy) for the
    caller to combine with a per-source baseline. Reward is a plain float
    (no grad needed on it) -- logprob and entropy both need to stay
    tensors. entropy is the sampled generation's summed per-step sampling
    entropy (see TextOutputExpert.forward's return_entropy) -- used as an
    anti-collapse bonus, see HYPERPARAMS["reward"]["entropy_coef"]. Uses
    the same max_target_len_overrides lookup evaluate_rewards already
    does, so a long-target source like asqa isn't unfairly truncated
    mid-answer."""
    max_len = target_cap_for(row["source"])
    gen, _, logprob, entropy = expert.forward(
        state, max_length=max_len, return_logprob=True, return_entropy=True)
    pred = gen[0] if gen else ""
    reward = compute_reward_metric(row["source"], pred, row["target"], row.get("aux", ""))
    return reward, logprob.mean(), entropy.mean()


def _schedule_weights(global_step, total_steps, coefs):
    """Linearly ramp the RL share from 0 up to coefs["rl_ceiling"] by
    training progress (global_step / total_steps, the same progress
    fraction the LR scheduler already uses), with the supervised share
    always the strict complement (1 - rl_w) -- unlike
    reasoning_to_text.py's four independently-configured start/end values,
    this is deliberately a single tunable knob (the ceiling) since RL is
    meant to stay a minority contributor here, never fully take over."""
    p = min(1.0, global_step / max(1, total_steps))
    rl_w = p * coefs["rl_ceiling"]
    return 1.0 - rl_w, rl_w


def scheduled_coef(global_step, total_steps, start, end):
    """Generic linear ramp from ``start`` (step 0) to ``end`` (global_step
    == total_steps), sharing _schedule_weights' exact progress fraction --
    lets any HYPERPARAMS["reward"] coefficient become a schedule (an
    "X_start"/"X_end" pair) instead of a flat constant, moving in sync with
    the RL blend's own ramp. Added for brier_coef specifically (see its
    comment: calibration pressure should stay light while the model is
    still mostly wrong about everything, then grow substantial by the same
    point the RL share does), generalized so other reward-shaping terms
    can be tested as schedules too without each reimplementing this math."""
    p = min(1.0, global_step / max(1, total_steps))
    return start + (end - start) * p


# --------------------------------------------------------------------------- #
# Self-correction: generate, intentionally corrupt, then train the model to
# catch its own mistake (see module docstring).
# --------------------------------------------------------------------------- #
_DECOY_WORDS = ["wrong", "different", "unrelated", "incorrect", "mismatched"]


def corrupt_answer(text, rng):
    """Heuristic single-error corruption: flips a digit for numeric-looking
    answers, otherwise swaps in one decoy word."""
    digit_positions = [i for i, c in enumerate(text) if c.isdigit()]
    if digit_positions:
        i = rng.choice(digit_positions)
        old = text[i]
        choices = [d for d in "0123456789" if d != old]
        return text[:i] + rng.choice(choices) + text[i + 1:]
    words = text.split()
    if not words:
        return text
    i = rng.randrange(len(words))
    words[i] = rng.choice(_DECOY_WORDS)
    return " ".join(words)


def self_correct_step(model, expert, codec, device, question, gold_answer, coefs, rng):
    with torch.no_grad():
        state = encode_to_state(model, question)
        gen_text, _ = expert.forward(state, max_length=HYPERPARAMS["global"]["max_target_len"])
        candidate = (gen_text[0] if gen_text else "").strip() or gold_answer

    corrupted = rng.random() < 0.5
    shown = corrupt_answer(candidate, rng) if corrupted else candidate
    verify_input = (
        f"Question: {question}\nProposed answer: {shown}\n"
        f"Is the proposed answer correct? Reply with exactly 'yes' or 'no'."
    )
    verify_target = "no" if corrupted else "yes"

    v_state = encode_to_state(model, verify_input)
    loss, _ = compute_task_loss(
        expert, v_state, verify_target, codec, device, coefs, label_smoothing=0.0,
    )
    return loss


# --------------------------------------------------------------------------- #
# Validation (teacher-forced CE, drives checkpoint/valloss) + reward metrics
# (free-run generation, logging only)
# --------------------------------------------------------------------------- #
@torch.no_grad()
# --------------------------------------------------------------------------- #
# Validation that cannot be won by memorization, and early stopping (CHANGELOG_text_to_text.md, Round 24)
# --------------------------------------------------------------------------- #
def parse_val_mode(raw):
    mode = (raw or "mixed").strip().lower()
    if mode not in ("mixed", "clean"):
        raise ValueError(f"T2T_VAL_MODE={raw!r}: expected 'mixed' (all validation rows, the default) or 'clean'")
    return mode


# T2T_VAL_MODE=clean: validation loss, the checkpoint choice ('best') and early stopping use only validation rows whose question never occurs in
# the training rows of the same source. 84.5% of the TriviaQA validation questions repeat in training, so on the mixed set a model that
# memorizes more still improves; on the clean set only generalization counts.
VAL_MODE = parse_val_mode(os.environ.get("T2T_VAL_MODE"))
# T2T_EARLY_STOP_PATIENCE=n (0 = off): stop after n consecutive epochs in which no evaluation beat the best validation loss by
# T2T_EARLY_STOP_MIN_DELTA (default 0.002). The best checkpoint is already kept by save_checkpoint.
EARLY_STOP_PATIENCE = int(os.environ.get("T2T_EARLY_STOP_PATIENCE", "0"))
EARLY_STOP_MIN_DELTA = float(os.environ.get("T2T_EARLY_STOP_MIN_DELTA", "0.002"))
# T2T_VAL_BASELINE=1: when a run warm-starts from other weights, measure the starting weights first so 'best' is only written for an
# evaluation that really beats them (implied by clean validation and by early stopping).
VAL_BASELINE = os.environ.get("T2T_VAL_BASELINE", "0") == "1"


def normalize_question(text):
    """Lower-case with whitespace collapsed: the key used to decide that two questions are the same (as eval_clean_val.py)."""
    return " ".join(str(text).lower().split())


def clean_val_rows(train_rows, val_rows):
    """The validation rows whose normalized input is not among the training inputs of the same source."""
    seen = {}
    for r in train_rows:
        seen.setdefault(r["source"], set()).add(normalize_question(r["input"]))
    return [r for r in val_rows if normalize_question(r["input"]) not in seen.get(r["source"], ())]


# --- Stage 2 with a small share of stage-1 QA rows (Round 26) --------------------------------------------------------------------------
# T2T_STAGE2_REPLAY=<fraction> (default unset = off, nothing changes): every stage-2 epoch also trains on `fraction` x (the stage-2 rows) rows
# of stage-1 sources, T2T_STAGE2_REPLAY_SOURCES (default trivia_qa,nq_open: the QA datasets), split evenly between them, so the longer-answer and
# math training does not wash out what stage 1 taught. The rows of an epoch are the next window of a shuffled pool of the sources' stage-1
# training rows, so every epoch sees new ones and a run does not memorize a fixed handful. Validation gets the same share of stage-1 rows
# from the validation file, restricted to questions that never occur in that source's stage-1 training rows (a retention score, not memorization).
def parse_stage2_replay(raw_fraction, raw_sources):
    """None when off, else {"fraction": f, "sources": [names]}. A bad value raises: a typo must not silently turn the mix off."""
    if raw_fraction is None or not str(raw_fraction).strip():
        return None
    try:
        fraction = float(raw_fraction)
    except ValueError:
        raise ValueError(f"T2T_STAGE2_REPLAY must be a number such as 0.1, got {raw_fraction!r}") from None
    if fraction == 0:
        return None
    if not 0 < fraction <= 1:
        raise ValueError(f"T2T_STAGE2_REPLAY must be between 0 and 1 (a share of the stage-2 rows), got {raw_fraction!r}")
    names = [n.strip() for n in (raw_sources or "trivia_qa,nq_open").split(",") if n.strip()]
    bad = [n for n in names if n not in STAGE1_SOURCES]
    if not names or bad or len(set(names)) != len(names):
        raise ValueError(f"T2T_STAGE2_REPLAY_SOURCES must be distinct stage-1 sources {sorted(STAGE1_SOURCES)}, got {raw_sources!r}")
    return {"fraction": fraction, "sources": names}


STAGE2_REPLAY = parse_stage2_replay(os.environ.get("T2T_STAGE2_REPLAY"), os.environ.get("T2T_STAGE2_REPLAY_SOURCES"))


def split_evenly(total, parts):
    """total split into `parts` whole numbers that differ by at most 1 (the first ones get the remainder)."""
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def replay_row_count(fraction, n_stage_rows):
    return max(1, round(fraction * n_stage_rows))


def build_replay_pools(train_rows, sources, seed):
    """{source: that source's stage-1 training rows, shuffled once}. Raises when a source has no rows (the mix would silently shrink)."""
    pools = {}
    for src in sources:
        rows = [r for r in train_rows if r["source"] == src]
        if not rows:
            raise RuntimeError(f"T2T_STAGE2_REPLAY: no training rows of source {src!r} in {TRAIN_CSV}")
        random.Random(seed).shuffle(rows)
        pools[src] = rows
    return pools


def build_window_pools(train_rows, windows, seed):
    """{source: rows} for the windowed sources whose pool is LARGER than their window, each pool in a deterministic shuffled order; a windowed source
    with no more rows than its window stays in every epoch whole."""
    by_source = {}
    for r in train_rows:
        if r["source"] in windows:
            by_source.setdefault(r["source"], []).append(r)
    pools = {}
    for s, rows in sorted(by_source.items()):
        if len(rows) > windows[s]:
            rows = list(rows)
            random.Random(f"{seed}:{s}").shuffle(rows)
            pools[s] = rows
    return pools


def window_rows_for_epoch(pools, windows, epoch):
    """This epoch's rows of the windowed sources: windows[s] consecutive rows of the pool, starting where the previous epochs stopped and wrapping
    around, so every row is used before any is repeated. The number of rows is the same in every epoch."""
    out = []
    for s, pool in sorted(pools.items()):
        n, start = windows[s], (epoch * windows[s]) % len(pool)
        out.extend(pool[start:start + n] if start + n <= len(pool) else pool[start:] + pool[:start + n - len(pool)])
    return out


def replay_rows_for_epoch(pools, total, epoch):
    """Exactly `total` rows for this epoch: each source contributes its share from a window that moves on by that share every epoch
    (wrapping round its pool), so the epochs see different rows and a resumed run rebuilds the same ones from the epoch number alone."""
    out = []
    for (src, rows), n in zip(pools.items(), split_evenly(total, len(pools))):
        start = (epoch * n) % len(rows)
        out.extend(rows[(start + j) % len(rows)] for j in range(n))
    return out


def replay_val_rows(all_train_rows, val_rows, sources, total, seed):
    """Up to `total` validation rows of the replay sources, split evenly, whose normalized question is not among that source's stage-1
    training questions. Returns (rows, {source: how many were available after the filter})."""
    seen = {}
    for r in all_train_rows:
        if r["source"] in sources:
            seen.setdefault(r["source"], set()).add(normalize_question(r["input"]))
    picked, available = [], {}
    for src, n in zip(sources, split_evenly(total, len(sources))):
        rows = [r for r in val_rows if r["source"] == src and normalize_question(r["input"]) not in seen.get(src, ())]
        available[src] = len(rows)
        random.Random(seed).shuffle(rows)
        picked.extend(rows[:n])
    return picked, available


class EarlyStopper:
    """Epoch-level early stopping on the validation loss. note(val) is called at every evaluation (mid-epoch and end of epoch), end_epoch()
    once per epoch; it returns True when `patience` epochs in a row brought no improvement of at least `min_delta`. patience=0 never stops."""

    def __init__(self, patience=0, min_delta=0.0, best=float("inf"), bad_epochs=0, improved=False):
        self.patience, self.min_delta, self.best = patience, min_delta, best
        self.bad_epochs, self.improved = bad_epochs, improved

    @property
    def enabled(self):
        return self.patience > 0

    def note(self, val):
        if val < self.best - self.min_delta:
            self.best, self.improved = val, True
        elif val < self.best:
            self.best = val          # a tiny gain is kept as the reference but does not count as progress

    def end_epoch(self):
        self.bad_epochs = 0 if self.improved else self.bad_epochs + 1
        self.improved = False
        return self.should_stop()

    def should_stop(self):
        return self.enabled and self.bad_epochs >= self.patience

    def state(self):
        return {"best": self.best, "bad_epochs": self.bad_epochs, "improved": self.improved}


def validate(model, expert, codec, device, val_rows, coefs, sample_size):
    model.eval()
    rows = sample_rows(val_rows, min(sample_size, len(val_rows)), seed=0)
    total_ce, n = 0.0, 0
    for r in rows:
        state = encode_to_state(model, r["input"])
        _, ce = compute_task_loss(expert, state, r["target"], codec, device, coefs,
                                  label_smoothing=0.0, source=r["source"])
        total_ce += ce
        n += 1
    model.train()
    return total_ce / max(1, n)


@torch.no_grad()
def gate_health(model, val_rows):
    """Periodic diagnostic (see EncCombine.py's salience_floor/return_gate_stats
    comments): a real trained checkpoint was found with combine's salience gate
    saturated at ~0 for every input, silently zeroing out state regardless of
    content -- this surfaces that failure mode directly in the log (a collapsing
    salience_mean trending toward the floor) instead of requiring a full manual
    investigation to discover, the way evaluate_rewards' sample logging
    originally surfaced the free-run generation collapse. One cheap sample row,
    same encode() call encode_to_state itself makes, just requesting the extra
    diagnostic return value.

    Explicitly toggles eval()/train() itself (rather than relying on
    whatever mode the caller left the model in) since the call site sits
    right after evaluate_rewards, which already restores train() before
    returning -- without this, gate stats were measured with dropout ON
    while the actual collapsed generations this diagnostic is meant to
    explain come from evaluate_rewards' model.eval() pass, a methodology
    mismatch that could make salience look healthier (more variance from
    dropout noise) than it really is."""
    if not val_rows:
        return None
    was_training = model.training
    model.eval()
    with torch.no_grad():
        encodings = model.encode(val_rows[0]["input"], "text")
        _, _, _, stats = model.combine(encodings, return_gate_stats=True)
    if was_training:
        model.train()
    # raw_logits is a differentiable tensor meant for salience_diversity_loss/
    # salience_margin_loss's live gradient path (see train_stage), not for
    # this read-only diagnostic -- drop it so callers that dump gate_health's
    # dict wholesale (the periodic print's gate_str, wandb_log) don't choke
    # on a non-scalar value.
    stats.pop("raw_logits", None)
    return stats


def _source_precision_recall(source, pairs):
    """Macro-averaged classification precision/recall for logi_glue's small,
    constantly-repeated closed label set (see HYPERPARAMS["reward"]'s
    "overwhelming loss composite" postmortem -- precision/recall requested
    as a clearer signal than reward alone for whether the model is
    genuinely discriminating between labels or just favoring one); mean
    ROUGE-L precision/recall (best-matching alias, same lookup
    compute_reward_metric already uses) for open-ended generation sources,
    where a fixed label set doesn't apply. ``pairs`` is a list of
    (pred, target, aux) tuples for one source from evaluate_rewards."""
    if source == "logi_glue":
        norm_pairs = [(normalize_answer(p), normalize_answer(t)) for p, t, _ in pairs]
        labels = sorted(set(t for _, t in norm_pairs))
        precisions, recalls = [], []
        for label in labels:
            tp = sum(1 for p, t in norm_pairs if p == label and t == label)
            pred_pos = sum(1 for p, _ in norm_pairs if p == label)
            actual_pos = sum(1 for _, t in norm_pairs if t == label)
            precisions.append(tp / pred_pos if pred_pos else 0.0)
            recalls.append(tp / actual_pos if actual_pos else 0.0)
        return ((sum(precisions) / len(precisions) if precisions else 0.0),
                (sum(recalls) / len(recalls) if recalls else 0.0))
    precs, recs = [], []
    for pred, target, aux in pairs:
        aliases = [a for a in (aux or "").split("|") if a]
        gold = aliases if aliases else [target]
        best = max((_rouge_l_prf(pred, g) for g in gold),
                  key=lambda prf: prf[2], default=(0.0, 0.0, 0.0))
        precs.append(best[0])
        recs.append(best[1])
    return ((sum(precs) / len(precs) if precs else 0.0),
            (sum(recs) / len(recs) if recs else 0.0))


def _pairwise_state_similarity(pooled_states, pooled_sources):
    """Mean cosine similarity between pooled vectors sharing a source
    ("within_source") vs. not ("across_source") -- see evaluate_rewards'
    docstring for the diagnostic rationale. Standalone (not inlined in
    evaluate_rewards) so diagnose_state_collapse.py's per-stage trace (see
    its own module docstring -- same question, asked at intermediate points
    in the encode_to_state pipeline, not just the final pooled state) can
    reuse the identical computation instead of a second hand-copied version
    silently drifting from this one."""
    state_similarity = {"within_source": float("nan"), "across_source": float("nan")}
    if len(pooled_states) >= 2:
        normed = F.normalize(torch.stack(pooled_states, dim=0), dim=-1)
        sim = normed @ normed.t()
        uniq_sources = sorted(set(pooled_sources))
        label_map = {s: i for i, s in enumerate(uniq_sources)}
        labels = torch.tensor([label_map[s] for s in pooled_sources], device=sim.device)
        same_source = labels.unsqueeze(0) == labels.unsqueeze(1)
        not_self = ~torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
        within_mask = same_source & not_self
        across_mask = ~same_source
        if within_mask.any():
            state_similarity["within_source"] = sim[within_mask].mean().item()
        if across_mask.any():
            state_similarity["across_source"] = sim[across_mask].mean().item()
    return state_similarity


@torch.no_grad()
def common_mode_ratio(pooled):
    """Diagnostic only. For a [B, D] stack of pooled representations: norm of
    the batch-mean vector divided by the mean norm of each row's deviation
    from that mean. Large values mean one shared offset dominates every row.
    That matters for koleo_loss because it L2-normalizes its inputs, whose
    gradient scales as 1/|x|: a big common offset shrinks the gradient on the
    informative residual. Added to test why encoder_koleo sat in the
    collapsed range (~+2.2 to +2.8) for ~2000 steps in slurm-4829741 despite
    its coefficient being active."""
    if pooled.size(0) < 2:
        return float("nan")
    mean = pooled.mean(dim=0)
    dev = (pooled - mean).norm(dim=-1).mean()
    return (mean.norm() / dev.clamp(min=1e-8)).item()


@torch.no_grad()
def evaluate_rewards(model, expert, val_rows, sample_size, seed):
    """Returns (per-source avg reward, unique_pred_fraction,
    most_common_pred_fraction, per-source (precision, recall),
    state_similarity).

    unique_pred_fraction is a direct early-warning tripwire for the "same
    output regardless of input" collapse family (see decoder_diversity_loss
    /HYPERPARAMS["reward"]["decoder_diversity_coef"]'s postmortem) -- a real
    run collapsed to unconditionally predicting the single word "The" for
    ~15% of a 50-epoch run before anyone noticed, since gate_salience_*
    looked fine (that collapse isn't a gate problem) and per-source reward
    looked fine or even *better* (ROUGE-L rewarding a lucky "The ..."
    prefix match on trivia_qa). Counting distinct predictions across this
    same sample (already generated below, just not deduplicated) surfaces
    that regardless of which specific token a future collapse favors or
    whether it happens to score well by coincidence.

    most_common_pred_fraction (fraction of this sample sharing the single
    most frequent prediction string) exists alongside unique_pred_fraction
    because that alone can't tell "32 distinct wrong answers out of 200"
    apart from "199 copies of one fluent default word plus 1 different
    one" -- both read as the same low unique_pred_fraction, but they're
    very different severities. Added after a real run (slurm-4829152)
    showed the decoder had stopped its earlier degenerate repeated-token
    looping (a real improvement) while still printing the exact same
    plausible-looking word -- e.g. "True" -- across logi_glue/trivia_qa/
    nq_open samples at a single checkpoint: the same collapse, now wearing
    a fluent default instead of gibberish, which unique_pred_fraction
    alone reports identically either way.

    precision/recall (see _source_precision_recall) give a second,
    independent read on the same question -- whether the model is
    genuinely discriminating per input or converging on a favorite.

    state_similarity is {"within_source": mean cosine sim between pooled
    `state` of two rows sharing a source, "across_source": same but for two
    rows from different sources} -- a direct test of whether a flat
    unique_pred_fraction floor traces to upstream state-collapse (encoder/
    combine producing near-identical state regardless of input, so
    within/across similarity are both ~1.0) vs. a downstream decoder that
    ignores a genuinely-varying state (across_source clearly lower than
    within_source, since same-source rows are textually more alike to
    begin with). Reuses the same mean-pool-over-sequence-dim state already
    computed for koleo_loss (train_stage's batch-boundary block) rather
    than inventing a new pooling convention."""
    model.eval()
    rows = sample_rows(val_rows, min(sample_size, len(val_rows)), seed=seed)
    by_source = {}
    preds_by_source = {}
    all_preds = []
    pooled_states = []
    pooled_sources = []
    # Print one real (prediction, target) pair per source the first time
    # that source comes up this call -- rewards have been sitting at ~0.0
    # across every source for many epochs despite steadily falling
    # teacher-forced CE, and the only way to tell "the model's free-run
    # generations are genuinely empty/degenerate" apart from "they're just
    # not exact-match-correct yet" is to actually look at what's being
    # generated, not just the aggregate score.
    logged_sources = set()
    for r in rows:
        state = encode_to_state(model, r["input"])
        pooled_states.append(state.mean(dim=1).squeeze(0))
        pooled_sources.append(r["source"])
        # Greedy, not the default temperature=1.0/top_k=50 sampling used for
        # training-time exploration (see self_correct_step) -- reward is an
        # exact-match-style metric measuring whether the model's *best*
        # answer is right, so it must decode the argmax token every step
        # (top_k=1 collapses the post-filter softmax to one candidate,
        # making the subsequent multinomial draw deterministic). Sampling
        # here would silently understate accuracy on any answer the model
        # already gets right most, but not all, of the time.
        max_len = target_cap_for(r["source"])
        gen, _ = expert.forward(state, max_length=max_len, top_k=1)
        pred = gen[0] if gen else ""
        all_preds.append(pred)
        reward = compute_reward_metric(r["source"], pred, r["target"], r.get("aux", ""))
        by_source.setdefault(r["source"], []).append(reward)
        preds_by_source.setdefault(r["source"], []).append((pred, r["target"], r.get("aux", "")))
        if r["source"] not in logged_sources:
            logged_sources.add(r["source"])
            print(f"  [reward-sample] {r['source']}: pred={display_text(pred)!r} target={display_text(r['target'])!r} reward={reward:.3f}")
    model.train()
    unique_pred_fraction = len(set(all_preds)) / len(all_preds) if all_preds else 0.0
    most_common_count = max(Counter(all_preds).values()) if all_preds else 0
    most_common_pred_fraction = most_common_count / len(all_preds) if all_preds else 0.0
    precision_recall = {s: _source_precision_recall(s, pairs) for s, pairs in preds_by_source.items()}

    state_similarity = _pairwise_state_similarity(pooled_states, pooled_sources)

    return ({s: sum(v) / len(v) for s, v in by_source.items()}, unique_pred_fraction,
            most_common_pred_fraction, precision_recall, state_similarity)


# Every TextOutput element pos0_diagnostics reports on, in forward order. Keys
# are the names used in its "elements" output.
DECODER_ELEMENTS = ["token_emb", "self_attn", "xattn", "norm1", "ffn_in", "ffn_out",
                    "norm2", "norm3", "text_out"]


def _decoder_element_modules(expert):
    """Map each DECODER_ELEMENTS name to its module on a TextOutputExpert. Names
    follow nn.TransformerDecoderLayer's own attributes: self_attn, multihead_attn
    (= xattn), linear1 (= ffn_in), linear2 (= ffn_out), norm1..3. token_emb is
    the input embedding, text_out is output_proj (the logits)."""
    dl = expert.decoder_layer
    return {"token_emb": expert.token_embedding, "self_attn": dl.self_attn,
            "xattn": dl.multihead_attn, "norm1": dl.norm1, "ffn_in": dl.linear1,
            "ffn_out": dl.linear2, "norm2": dl.norm2, "norm3": dl.norm3,
            "text_out": expert.output_proj}


@torch.no_grad()
def state_use_gap(expert, states, rows, codec, device):
    """Diagnostic only: does the first generated token depend on the INPUT's state?

    For each row, the teacher-forced cross-entropy of its first gold target token (decoder
    input [BOS]) is computed twice: with the row's own state, and with the state of a different
    row (a cyclic shift by half the list, so no row keeps its own state). If the decoder uses the
    state, the shuffled state is worse for the gold token (gap > 0). If it ignores the state, both
    CEs are the same (gap about 0) and the argmax never changes (argmax_agree = 1).

    This is the input-dependence test the unique_pred_fraction pass criterion does not provide:
    that criterion counts diverse-but-wrong outputs as success and a single majority-class token
    as failure, without asking whether the output follows the input. Round 18/19 of
    CHANGELOG_collapse_fix_harness.md.

    Returns {"ce_true", "ce_shuf", "gap", "argmax_agree", "n"}; NaN values if fewer than 2 rows."""
    n = len(states)
    if n < 2:
        nan = float("nan")
        return {"ce_true": nan, "ce_shuf": nan, "gap": nan, "argmax_agree": nan, "n": n}
    shift = max(1, n // 2)
    bos = torch.tensor([[BOS_ID]], device=device)
    ce_true, ce_shuf, agree = [], [], 0
    for i in range(n):
        gold = codec.encode_target(rows[i]["target"], device)[0, 1].view(1)
        logits_t, _ = teacher_forced_forward(expert, states[i], bos)
        logits_s, _ = teacher_forced_forward(expert, states[(i + shift) % n], bos)
        lt, ls = logits_t[0, 0:1, :], logits_s[0, 0:1, :]
        ce_true.append(F.cross_entropy(lt, gold).item())
        ce_shuf.append(F.cross_entropy(ls, gold).item())
        agree += int(lt.argmax().item() == ls.argmax().item())
    mt, ms = sum(ce_true) / n, sum(ce_shuf) / n
    return {"ce_true": round(mt, 4), "ce_shuf": round(ms, 4), "gap": round(ms - mt, 4),
            "argmax_agree": round(agree / n, 4), "n": n}


def unigram_prior_ce(train_rows, eval_rows, codec, alpha=None, vocab=32000):
    """Out-of-sample cross-entropy (nats) of the gold first target token under the unigram distribution of the training rows'
    first tokens, with add-alpha smoothing over the whole vocabulary. This is what a decoder that knows the answer prior but
    nothing about the input would score on eval_rows; first-token CE below it means the model is doing something the prior cannot.

    alpha=None picks alpha from a grid by leave-one-out cross-entropy on the TRAINING rows alone (no validation labels are used).
    A fixed alpha of 0.1 was tried first and was wrong: with 3,600 training rows it puts about 47% of the probability on words
    never seen, which made the baseline 2.59 nats against a fair 2.09 (alpha 0.003 to 0.01), and a decoder that ignored its input
    appeared to beat it (CHANGELOG_collapse_fix_harness.md, Round 34)."""
    counts = Counter(int(codec.encode_target(r["target"], "cpu")[0, 1]) for r in train_rows)
    total = sum(counts.values())
    if alpha is None:
        best = None
        for a in (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001):
            loo = -sum(c * math.log((c - 1 + a) / (total - 1 + a * vocab)) for c in counts.values()) / max(1, total)
            if best is None or loo < best[0]:
                best = (loo, a)
        alpha = best[1]
    denom = total + alpha * vocab
    ces = [-math.log((counts.get(int(codec.encode_target(r["target"], "cpu")[0, 1]), 0) + alpha) / denom) for r in eval_rows]
    return sum(ces) / max(1, len(ces))


@torch.no_grad()
def first_token_accuracy(expert, states, rows, codec, device):
    """Diagnostic only: greedy first-token accuracy against the gold first target token, with the
    majority baseline over the same rows (always predicting the most common gold first token).

    Added after probe_state_signal.py (CHANGELOG_collapse_fix_harness.md, Round 29): the only
    learnable input -> answer signal in the stage-1 mix is logi_glue's first token (frozen-encoder
    classifier 0.467 +/- 0.019 against a 0.380 majority); the QA sources have none. So the question
    for a decoder is whether it beats the majority baseline on logi_glue, not whether its output is diverse.

    Also returns "ce": the mean cross-entropy of the gold first token, a continuous measure that is far less noisy
    than 0/1 accuracy on 100 rows (see unigram_prior_ce for the baseline to compare it with).

    Returns {"acc", "majority", "margin", "ce", "n"}; NaN if there are no rows."""
    n = len(states)
    if n == 0:
        nan = float("nan")
        return {"acc": nan, "majority": nan, "margin": nan, "ce": nan, "n": 0}
    bos = torch.tensor([[BOS_ID]], device=device)
    gold, pred, ces = [], [], []
    for st, r in zip(states, rows):
        g = int(codec.encode_target(r["target"], device)[0, 1])
        gold.append(g)
        logits, _ = teacher_forced_forward(expert, st, bos)
        pred.append(int(logits[0, 0].argmax().item()))
        ces.append(F.cross_entropy(logits[0, 0:1], torch.tensor([g], device=logits.device)).item())
    acc = sum(int(p == g) for p, g in zip(pred, gold)) / n
    majority = Counter(gold).most_common(1)[0][1] / n
    return {"acc": round(acc, 4), "majority": round(majority, 4), "margin": round(acc - majority, 4),
            "ce": round(sum(ces) / n, 4), "n": n}


@torch.no_grad()
def per_source_report(model, expert, rows, codec, device, seed, n_per_source=60):
    """Per-source first-token accuracy against the majority baseline, plus the state-use gap, on up to
    n_per_source validation rows per source (Rounds 27 to 29 of CHANGELOG_collapse_fix_harness.md; the
    same numbers the offline harness prints as [PER-SOURCE]). Call with the model in eval mode."""
    out = {}
    for src in sorted({r["source"] for r in rows}):
        src_rows = sample_rows([r for r in rows if r["source"] == src],
                               min(n_per_source, sum(1 for r in rows if r["source"] == src)), seed=seed)
        states = [encode_to_state(model, r["input"]) for r in src_rows]
        ft = first_token_accuracy(expert, states, src_rows, codec, device)
        ft["gap"] = state_use_gap(expert, states, src_rows, codec, device)["gap"]
        out[src] = ft
    return out


class CollapseWatchdog:
    """Logging-only collapse detector for long training runs. update() returns a message when the
    free-run output has been nearly constant for `window` consecutive evals, or an informational line
    when logi_glue has stayed at least 5 points above its majority baseline for `window` evals.
    It never stops the run: an abort from rank 0 alone could leave the other ranks waiting at a barrier,
    and that path is untested. Read the [WATCHDOG] lines and scancel by hand."""

    def __init__(self, window=3, unique_floor=0.03):
        self.window, self.unique_floor = window, unique_floor
        self.low_unique = 0
        self.logi_good = 0

    def update(self, step, unique_pred_fraction, per_source):
        self.low_unique = self.low_unique + 1 if unique_pred_fraction < self.unique_floor else 0
        lg = (per_source or {}).get("logi_glue")
        ok = lg is not None and lg["margin"] == lg["margin"] and lg["margin"] >= 0.05
        self.logi_good = self.logi_good + 1 if ok else 0
        msgs = []
        if self.low_unique >= self.window:
            msgs.append(f"COLLAPSE SUSPECTED at step {step}: unique_pred_fraction below {self.unique_floor} for "
                        f"{self.low_unique} consecutive evals. Check [per-source] and the reward samples; "
                        f"scancel if it persists.")
        if self.logi_good >= self.window:
            msgs.append(f"logi_glue accuracy at least 5 points above its majority baseline for {self.logi_good} "
                        f"consecutive evals (step {step}).")
        return msgs


@torch.no_grad()
def pos0_diagnostics(expert, states):
    """Diagnostic only. The first greedy decode step over a sample of rows: which
    token id the argmax lands on, and the mean probability mass on each id that
    decodes to ''. Free-run generation starts from exactly this distribution
    (generated = [BOS]), so this shows what it will emit before generation runs.
    Added to tell apart the empty outputs seen in slurm-4829831/4829832 -- an
    EOS stop, or PAD/BOS emitted without stopping (see compute_task_loss's blank
    penalty, which previously covered EOS alone)."""
    counts = Counter()
    mass = {PAD_ID: 0.0, BOS_ID: 0.0, EOS_ID: 0.0}
    all_logits, margins = [], []
    xattn_queries, xattn_outs = [], []
    captured = {}

    def _capture(module, inputs, output):
        if "q" not in captured:
            captured["q"] = inputs[0][0, 0].detach().clone()
            captured["out"] = output[0][0, 0].detach().clone()

    handle = expert.decoder_layer.multihead_attn.register_forward_hook(_capture)

    # Per-element outputs for every TextOutput element (see DECODER_ELEMENTS).
    # Only the first call per forward is kept: for this token that is the first
    # ACT recursion step, the same one the xattn capture above reads.
    elem_captured = {}
    elem_outs = {name: [] for name in DECODER_ELEMENTS}

    def _elem_hook(name):
        def _hook(module, inputs, output):
            if name not in elem_captured:
                out = output[0] if isinstance(output, tuple) else output
                elem_captured[name] = out[0, 0].detach().clone()
        return _hook

    elem_mods = _decoder_element_modules(expert)
    elem_handles = [elem_mods[name].register_forward_hook(_elem_hook(name))
                    for name in DECODER_ELEMENTS]
    try:
        for state in states:
            captured.clear()
            elem_captured.clear()
            logits, _ = teacher_forced_forward(expert, state, torch.tensor([[BOS_ID]], device=state.device))
            xattn_queries.append(captured["q"])
            xattn_outs.append(captured["out"])
            for name in DECODER_ELEMENTS:
                elem_outs[name].append(elem_captured[name])
            raw = logits[0, 0, :]
            p = F.softmax(raw, dim=-1)
            counts[int(p.argmax().item())] += 1
            for k in mass:
                mass[k] += p[k].item()
            top2 = raw.topk(2).values
            margins.append((top2[0] - top2[1]).item())
            all_logits.append(raw)
    finally:
        for h in elem_handles:
            h.remove()
    n = max(1, len(states))
    # State can only flip the argmax if its effect on the top logit (row_std)
    # is comparable to the top-1 margin. If row_std << margin_mean, the state
    # reaches the decoder but not enough to change the first token.
    handle.remove()

    # Per-element state dependence: mean distance of each row's output from the
    # across-row centroid, divided by the centroid's own norm. 0 means the element
    # ignores the state at this step; larger means it carries more of it.
    # "norm" is the centroid norm (scale). Read the chain in DECODER_ELEMENTS order:
    # the first element whose rel_spread drops toward 0 is where state is lost.
    elements = {}
    for name in DECODER_ELEMENTS:
        if len(states) < 2:
            elements[name] = {"norm": float("nan"), "rel_spread": float("nan")}
            continue
        stack = torch.stack(elem_outs[name]).reshape(len(states), -1).float()
        centre = stack.mean(dim=0)
        spread = (stack - centre).norm(dim=-1).mean().item()
        scale = centre.norm().item()
        elements[name] = {"norm": round(scale, 3),
                          "rel_spread": round(spread / max(scale, 1e-8), 4)}
    mode_id = counts.most_common(1)[0][0]
    row_std = (torch.stack(all_logits)[:, mode_id].std().item() if len(all_logits) > 1 else float("nan"))
    # Share of the decoder's first-step cross-attention OUTPUT that varies across
    # rows, relative to the magnitude of its query (the residual entering that
    # sublayer). Small means the state barely moves the decoder's residual at
    # this step, so the decision is made by the state-independent path. Splits
    # "state lost inside cross-attention" from "state lost downstream of it".
    if len(xattn_outs) > 1:
        out_stack, q_stack = torch.stack(xattn_outs), torch.stack(xattn_queries)
        xattn_row_spread = out_stack.std(dim=0).norm().item()
        query_scale = q_stack.mean(dim=0).norm().item()
        xattn_ratio = xattn_row_spread / max(query_scale, 1e-8)
    else:
        xattn_ratio = float("nan")
    return {"top_ids": counts.most_common(3),
            "mean_p": {"pad": round(mass[PAD_ID] / n, 4),
                       "bos": round(mass[BOS_ID] / n, 4),
                       "eos": round(mass[EOS_ID] / n, 4)},
            "margin_mean": round(sum(margins) / n, 3),
            "row_std_top": round(row_std, 3),
            "xattn_ratio": round(xattn_ratio, 4),
            "elements": elements}


# --------------------------------------------------------------------------- #
# Optuna hyperparameter tuning
# --------------------------------------------------------------------------- #
def _is_oom_error(e):
    """torch.cuda.OutOfMemoryError (a RuntimeError subclass) exists on
    recent torch; fall back to a message match so this still catches OOM on
    older versions that only ever raised a plain RuntimeError for it."""
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(e, oom_cls):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def tune(device):
    import optuna

    print("\n===== TUNING: text_to_text =====")
    ensure_dataset_ready()
    train_rows = load_csv_rows(TRAIN_CSV)
    val_rows = load_csv_rows(VAL_CSV)
    gcfg = HYPERPARAMS["global"]
    tune_train = sample_rows(train_rows, gcfg["tune_train_subset"], seed=1)
    tune_val = sample_rows(val_rows, gcfg["tune_val_subset"], seed=2)
    print(f"[data] tuning on {len(tune_train)} train / {len(tune_val)} val rows")

    codec = SpmCodec(max_len=gcfg["max_target_len"])
    space = HYPERPARAMS["search_space"]
    budget = HYPERPARAMS["tune_budget_batches"]
    d_model = gcfg["d_model"]
    coefs = HYPERPARAMS["reward"]

    os.makedirs(STUDY_DIR, exist_ok=True)
    study = optuna.create_study(
        study_name="text_to_text",
        storage=f"sqlite:///{os.path.join(STUDY_DIR, 'text_to_text.db')}",
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=0),
        load_if_exists=True,
    )

    # Seeded from this study's own pruned-trial history (persists across
    # resubmissions) -- see enc_pre.py's tune() for the full reasoning
    # (identical scheme): every pruned trial here is an OOM, so the
    # smallest batch_size that ever OOM'd is a real observed data point,
    # not a prediction, and nothing else in this search space meaningfully
    # changes memory footprint.
    prior_oom = [
        t.params["batch_size"] for t in
        study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))
        if "batch_size" in t.params
    ]
    known_oom_batch_size = min(prior_oom) if prior_oom else None
    if known_oom_batch_size is not None:
        print(f"  [tune] batch_size >= {known_oom_batch_size} previously OOM'd; "
              f"skipping those without attempting them")

    def objective(trial):
        nonlocal known_oom_batch_size
        hp = {
            "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
            "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
            "weight_decay": trial.suggest_float("weight_decay", *space["weight_decay"], log=True),
            "warmup_steps": trial.suggest_categorical("warmup_steps", space["warmup_steps"]),
            "label_smoothing": trial.suggest_categorical("label_smoothing", space["label_smoothing"]),
        }

        if known_oom_batch_size is not None and hp["batch_size"] >= known_oom_batch_size:
            print(f"  trial {trial.number}: SKIPPED -- batch_size={hp['batch_size']} "
                  f">= known OOM threshold {known_oom_batch_size}")
            raise optuna.TrialPruned()

        model = build_model(device, d_model, gcfg["half_precision_encoder"])
        expert = model.expert_registry.get_expert("text_output")
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=hp["learning_rate"], weight_decay=hp["weight_decay"],
        )

        try:
            model.train()
            accum = 0
            optimizer.zero_grad()
            for step in range(budget):
                row = tune_train[step % len(tune_train)]
                state = encode_to_state(model, row["input"])
                loss, _ = compute_task_loss(expert, state, row["target"], codec, device,
                                            coefs, hp["label_smoothing"], source=row["source"])
                (loss / hp["batch_size"]).backward()
                accum += 1
                if accum == hp["batch_size"]:
                    optimizer.step()
                    optimizer.zero_grad()
                    accum = 0

            val_loss = validate(model, expert, codec, device, tune_val, coefs,
                                sample_size=len(tune_val))
        except Exception as e:
            if not _is_oom_error(e):
                raise
            known_oom_batch_size = min(known_oom_batch_size or hp["batch_size"], hp["batch_size"])
            print(f"  trial {trial.number}: OOM at batch_size={hp['batch_size']} "
                  f"({e}); pruning this trial and continuing with the next one.")
            raise optuna.TrialPruned()
        finally:
            # Always runs, including on a CUDA OOM mid-trial -- otherwise the
            # failed model/optimizer (and torch's fragmented allocator
            # cache) stay resident and the *next* trial OOMs too.
            del model, optimizer
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"  trial {trial.number}: val_loss={val_loss:.4f}  hp={hp}")
        wandb_log({"tune/val_loss": val_loss, **{f"tune/{k}": v for k, v in hp.items()}})
        return val_loss

    # tune_trials is the *target total* completed trials for this study, not
    # "how many more to run" -- otherwise resubmitting after a crash keeps
    # adding tune_trials more forever instead of the search ever finishing.
    # Only COMPLETE trials count (a trial cut short by a crash isn't a
    # completed data point).
    target = HYPERPARAMS["tune_trials"]
    n_done = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
    n_remaining = max(0, target - n_done)
    if n_done:
        print(f"[resume] {n_done} trial(s) already completed")
    if n_remaining == 0:
        print(f"[resume] study already has {n_done} completed trial(s) "
              f">= target tune_trials={target}; nothing to do.")
    else:
        print(f"[resume] running {n_remaining} more trial(s) to reach "
              f"target tune_trials={target}")
        study.optimize(objective, n_trials=n_remaining)

    best_hp = study.best_params
    out = os.path.join(STUDY_DIR, "text_to_text_best_hparams.json")
    with open(out, "w") as f:
        json.dump(best_hp, f, indent=2)
    print(f"\nBest text_to_text hyperparameters: {best_hp}")
    print(f"Saved to {out}")
    return best_hp


def load_best_hparams():
    path = os.path.join(STUDY_DIR, "text_to_text_best_hparams.json")
    if os.path.isfile(path):
        with open(path) as f:
            hp = json.load(f)
        hp.setdefault("lr_min_scale", HYPERPARAMS["defaults"]["lr_min_scale"])
    else:
        print("[train] no tuned hyperparameters found; using defaults")
        hp = dict(HYPERPARAMS["defaults"])
    # 'hp.*' keys of T2T_OVERRIDES win over both the tuned file and the defaults.
    hp.update(_HP_OVERRIDES)
    return hp


# --------------------------------------------------------------------------- #
# Full (resumable) training over the entire compiled dataset
# --------------------------------------------------------------------------- #
def train_stage(device, stage_sources, epochs_key, checkpoint_prefix,
                warm_start_prefix=None, rank=0, world_size=1, replay=None):
    """One of text_to_text's two independently-stoppable training stages (see
    STAGE1_SOURCES/STAGE2_SOURCES/run_stages) -- ``stage_sources`` restricts
    both train_rows/val_rows to that stage's task subset, ``epochs_key``
    selects that stage's own hand-set epoch count out of HYPERPARAMS, and
    ``checkpoint_prefix``/``warm_start_prefix`` give this stage its own
    checkpoint namespace while letting it inherit a prior stage's finished
    weights as its starting point (see build_model's fallback_prefix)."""
    from dist_utils import barrier, broadcast_flag, broadcast_parameters, is_main_process, rank0_first, sync_gradients

    is_distributed = world_size > 1
    main = is_main_process(rank)
    if main:
        print(f"\n===== TRAINING: text_to_text ({checkpoint_prefix}) =====")
        checkpoint_space_preflight(WEIGHTS_DIR, CKPT_PREFLIGHT_GB)
    rank0_first(rank, world_size, ensure_dataset_ready)
    all_train_rows = load_csv_rows(TRAIN_CSV)
    all_val_rows = load_csv_rows(VAL_CSV)
    train_rows = [r for r in all_train_rows if r["source"] in stage_sources]
    val_rows = [r for r in all_val_rows if r["source"] in stage_sources]
    if main:
        print(f"[data] train rows: {len(train_rows)} | val rows: {len(val_rows)}")
    if VAL_MODE == "clean":
        n_all = len(val_rows)
        val_rows = clean_val_rows(train_rows, val_rows)
        if not val_rows:
            raise RuntimeError("T2T_VAL_MODE=clean left no validation rows (every question also occurs in training)")
        if main:
            per = Counter(r["source"] for r in val_rows)
            print(f"[data] T2T_VAL_MODE=clean: validation restricted to {len(val_rows)} of {n_all} rows "
                  f"(questions not in training): {dict(sorted(per.items()))}")

    hp = load_best_hparams()
    gcfg = HYPERPARAMS["global"]
    coefs = HYPERPARAMS["reward"]
    d_model = gcfg["d_model"]

    # T2T_EPOCH_WINDOWS: an oversized source (XSum, 190k rows) contributes a new window of rows to every epoch instead of all of them, so the mix of an
    # epoch stays balanced and every row is still used over the epochs. The replay share below is computed from the epoch's size.
    window_pools, fixed_train_rows = None, None
    if EPOCH_WINDOWS:
        bad = sorted(set(EPOCH_WINDOWS) - set(stage_sources))
        if bad:
            raise ValueError(f"T2T_EPOCH_WINDOWS names source(s) {bad} that this stage does not train on ({sorted(stage_sources)})")
        window_pools = build_window_pools(train_rows, EPOCH_WINDOWS, gcfg["seed"] + 5)
        fixed_train_rows = [r for r in train_rows if r["source"] not in window_pools]
        n_pool = len(train_rows)
        train_rows = fixed_train_rows + window_rows_for_epoch(window_pools, EPOCH_WINDOWS, 0)
        if main:
            print(f"[data] T2T_EPOCH_WINDOWS={EPOCH_WINDOWS}: pools {({k: len(v) for k, v in window_pools.items()})}, {len(train_rows)} of the {n_pool} "
                  f"stage rows per epoch (a new window each epoch; a source of a pool this size is complete after "
                  f"{({k: math.ceil(len(v) / EPOCH_WINDOWS[k]) for k, v in window_pools.items()})} epochs)")
    # T2T_STAGE2_REPLAY (stage 2 only; see parse_stage2_replay): a small share of stage-1 QA rows in every epoch and in validation.
    replay_pools, replay_total, base_train_rows = None, 0, train_rows
    all_sources = sorted(stage_sources)
    if replay:
        replay_total = replay_row_count(replay["fraction"], len(base_train_rows))
        replay_pools = build_replay_pools(all_train_rows, replay["sources"], gcfg["seed"] + 2)
        n_val_extra = replay_row_count(replay["fraction"], len(val_rows))
        extra_val, avail = replay_val_rows(all_train_rows, all_val_rows, replay["sources"], n_val_extra, gcfg["seed"] + 3)
        if not extra_val:
            raise RuntimeError("T2T_STAGE2_REPLAY left no validation rows of the replay sources (every question also occurs in training)")
        val_rows = val_rows + extra_val
        all_sources = sorted(set(stage_sources) | set(replay["sources"]))
        train_rows = base_train_rows + replay_rows_for_epoch(replay_pools, replay_total, 0)
        if main:
            shares = dict(zip(replay["sources"], split_evenly(replay_total, len(replay["sources"]))))
            print(f"[data] T2T_STAGE2_REPLAY={replay['fraction']}: +{replay_total} stage-1 training rows per epoch {shares} "
                  f"(a new window of pools of {({k: len(v) for k, v in replay_pools.items()})} each epoch), "
                  f"+{len(extra_val)} clean validation rows ({Counter(r['source'] for r in extra_val)}; available after the filter {avail}); "
                  f"train rows per epoch {len(train_rows)} | val rows {len(val_rows)}")

    model = build_model(device, d_model, gcfg["half_precision_encoder"],
                        checkpoint_prefix=checkpoint_prefix, fallback_prefix=warm_start_prefix)
    expert = model.expert_registry.get_expert("text_output")
    codec = SpmCodec(max_len=gcfg["max_target_len"])
    if main and RL_MAX_TARGET_TOKENS is not None:
        n_long = sum(1 for r in train_rows if len(codec.sp.encode_as_ids(r["target"])) + 2 > RL_MAX_TARGET_TOKENS)
        print(f"[train] T2T_RL_MAX_TARGET_TOKENS={RL_MAX_TARGET_TOKENS}: {n_long} of {len(train_rows)} training rows have a longer target and train "
              f"supervised only (no sampled generation)")

    # T2T_DECODER_LR_SCALE (default 1.0 = a single parameter group, exactly as before): scale the decoder's
    # learning rate only. Introduced in the offline harness (Round 17) and ported here as an opt-in.
    _dec_scale = float(os.environ.get("T2T_DECODER_LR_SCALE", "1.0"))
    if _dec_scale != 1.0:
        optimizer = torch.optim.AdamW(
            decoder_lr_param_groups(model, expert, hp["learning_rate"], _dec_scale),
            weight_decay=hp["weight_decay"],
        )
        if main:
            print(f"[train] decoder learning rate x{_dec_scale}: {hp['learning_rate'] * _dec_scale:.3g} "
                  f"(rest {hp['learning_rate']:.3g})")
    else:
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=hp["learning_rate"], weight_decay=hp["weight_decay"],
        )

    epochs = HYPERPARAMS[epochs_key]
    batch_size = hp["batch_size"]
    # Per-rank row count: truncated to a multiple of (batch_size * world_size)
    # so every rank's shard is itself an exact multiple of batch_size --
    # every rank then calls optimizer.step()/sync_gradients() the same
    # number of times per epoch (required: a rank calling an all_reduce one
    # more time than the others would hang the whole job waiting on it).
    usable_rows = len(train_rows) - (len(train_rows) % (batch_size * world_size))
    rows_per_rank = usable_rows // world_size
    n_opt_steps_per_epoch = max(1, rows_per_rank // batch_size)
    total_steps = n_opt_steps_per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(hp["warmup_steps"], total_steps, hp["lr_min_scale"]),
    )

    # ---- Resume from the latest checkpoint if present ---------------------- #
    # build_model() already warm-started combine/router/expert_registry from
    # whatever's on disk (preferring 'best'). If t2t_expert_registry's own
    # 'latest' tag carries an embedded training-state payload (see
    # save_checkpoint / ExpertRegistry.store_weights' ``extra`` param), that
    # means *this exact stage* has prior progress to resume -- re-load
    # combine/router/expert_registry from their own 'latest' tag specifically
    # (not whatever build_model() picked, which could be an earlier 'best'
    # checkpoint than the one this optimizer state and step counters are
    # actually consistent with), then restore the optimizer/RNG/counters.
    # Every rank reads the same shared-storage files independently, so no
    # broadcast is needed for anything that was actually loaded from disk;
    # broadcasting unconditionally afterward is still correct and cheap, and
    # covers the one case that does need it (fresh init with nothing on disk
    # at all yet, which would otherwise differ per rank and never receive
    # gradients to converge back together, since frozen params get no
    # updates at all).
    start_epoch, start_row, global_step = 0, 0, 0
    best_val = float("inf")
    # Moving-average baselines for the scheduled RL term's variance
    # reduction (see t2t_rl_term) -- one independent baseline per task
    # source, not a single shared scalar (see
    # HYPERPARAMS["reward"]["rl_baseline_momentum"]'s comment for why: a
    # single global baseline blended 5 near-always-0-reward tasks with
    # logi_glue's real signal, letting logi_glue's REINFORCE gradient
    # dominate the shared generation policy -- see slurm-4631350
    # postmortem). Per-rank-local, never synced across ranks, matching
    # reasoning_to_text.py's identical RL baselines (a small,
    # noise-reduction heuristic, not something requiring exact cross-rank
    # consistency).
    rl_baselines = {src: 0.0 for src in all_sources}
    er_path, training_state = _load_weights_with_fallback(
        model.expert_registry, f"{checkpoint_prefix}_expert_registry", device)
    if training_state:
        for module, name in ((model.combine, f"{checkpoint_prefix}_combine"),
                             (model.router, f"{checkpoint_prefix}_router")):
            _load_weights_with_fallback(module, name, device)
        optimizer.load_state_dict(training_state["optimizer_state"])
        # training_state was loaded via ExpertRegistry.load_weights(...,
        # map_location=device) -- on a GPU rank that remaps every tensor in
        # the checkpoint, including this one, onto the GPU. set_rng_state()
        # rejects anything but a plain CPU torch.ByteTensor, so it must be
        # moved back explicitly regardless of where map_location put it.
        torch.set_rng_state(training_state["rng"].cpu())
        global_step, best_val = training_state["global_step"], training_state["best_val_loss"]
        # .get(...) default: backward-compatible with checkpoints saved
        # before this field existed (or saved under the old single-scalar
        # "rl_baseline" key, from before the per-source baseline change).
        rl_baselines = training_state.get("rl_baselines", {})
        for src in all_sources:
            rl_baselines.setdefault(src, 0.0)
        for _ in range(global_step):          # fast-forward the LR decay schedule
            scheduler.step()
        if _is_epoch_complete(er_path):
            # Only trust that an epoch is truly finished if we're resuming
            # from its literal 'complete' marker checkpoint -- a mid-epoch
            # row checkpoint never implies completion, even if its row
            # number happens to equal that epoch's total row count.
            start_epoch, start_row = training_state["epoch"] + 1, 0
        else:
            start_epoch, start_row = training_state["epoch"], training_state["batch"]
        if main:
            print(f"[resume] {os.path.basename(er_path)} -> epoch {start_epoch}, "
                  f"row {start_row}, step {global_step}")
    if is_distributed:
        broadcast_parameters(model.parameters(), src=0)
    barrier(is_distributed)

    ckpt_every = gcfg["checkpoint_every_batches"]
    eval_every = gcfg["eval_every_batches"]
    self_correct_p = coefs["self_correct_prob"]
    _grad_clip = float(os.environ.get("T2T_GRAD_CLIP", "0"))
    # T2T_EVAL_PER_SOURCE=1 adds a per-source first-token / state-use report and the collapse watchdog at each eval.
    _per_source_eval = os.environ.get("T2T_EVAL_PER_SOURCE", "0") == "1"
    watchdog = CollapseWatchdog()
    val_sample = min(len(val_rows), 500)

    # Early stopping (T2T_EARLY_STOP_PATIENCE) and the baseline of the starting weights (see VAL_BASELINE). Rank 0 alone validates, so
    # rank 0 alone decides; the decision is broadcast at every epoch end (see the epoch loop).
    saved_es = (training_state or {}).get("early_stop", {}) if training_state else {}
    stopper = EarlyStopper(EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, best=saved_es.get("best", best_val),
                           bad_epochs=saved_es.get("bad_epochs", 0), improved=saved_es.get("improved", False))
    if (main and warm_start_prefix and not training_state and best_val == float("inf")
            and (VAL_MODE == "clean" or stopper.enabled or VAL_BASELINE)):
        base = validate(model, expert, codec, device, val_rows, coefs, val_sample)
        best_val = base
        stopper.best = base
        print(f"[baseline] validation loss of the starting weights ({warm_start_prefix}): {base:.4f} "
              f"(mode {VAL_MODE}); a checkpoint is only kept as 'best' if it beats this")
    if stopper.should_stop():
        if main:
            print(f"[early stop] {stopper.bad_epochs} epochs without improvement are already recorded; nothing left to train")
        start_epoch = epochs

    # Rolling history for decoder_diversity_loss (see its docstring) --
    # persists across epochs within this run, same as rl_baselines, but
    # intentionally *not* checkpointed/restored across a resume: it's a
    # short-memory (buffer_size rows) regularizer that self-corrects within
    # a fraction of one epoch regardless of how it starts.
    recent_probs0 = []

    model.train()
    for epoch in range(start_epoch, epochs):
        # Deterministic per-epoch shuffle interleaves every source task --
        # identical on every rank (same seed), then stride-sliced into
        # disjoint per-rank shards (see dist_utils.shard_indices).
        if window_pools or replay_pools:
            if window_pools:
                base_train_rows = fixed_train_rows + window_rows_for_epoch(window_pools, EPOCH_WINDOWS, epoch)
            train_rows = base_train_rows + (replay_rows_for_epoch(replay_pools, replay_total, epoch) if replay_pools else [])
        order = list(range(len(train_rows)))
        random.Random(gcfg["seed"] + epoch).shuffle(order)
        order = order[:usable_rows]
        if is_distributed:
            from dist_utils import shard_indices
            order = shard_indices(order, rank, world_size)
        rng = random.Random(gcfg["seed"] * 1000 + epoch + rank)

        skip_to = start_row if epoch == start_epoch else 0
        accum, batch_idx = 0, skip_to // batch_size
        optimizer.zero_grad()

        for i in range(skip_to, len(order)):
            row = train_rows[order[i]]
            state, salience_logits = encode_to_state(model, row["input"], return_gate_logits=True)
            # See anti_collapse_ramp_steps' comment: these four ramp together
            # over a short, dedicated horizon (NOT total_steps/the RL blend's
            # own progress fraction) so they reach real strength well before
            # the early-training collapse window, not just by the time the
            # full stage finishes.
            ramp_steps = coefs["anti_collapse_ramp_steps"]
            brier_w = scheduled_coef(global_step, ramp_steps,
                                     coefs["brier_coef_start"], coefs["brier_coef_end"])
            blank_penalty_w = scheduled_coef(global_step, ramp_steps,
                                             coefs["blank_answer_penalty_coef_start"],
                                             coefs["blank_answer_penalty_coef_end"])
            repetition_penalty_w = scheduled_coef(global_step, ramp_steps,
                                                  coefs["repetition_penalty_coef_start"],
                                                  coefs["repetition_penalty_coef_end"])
            content_closeness_w = scheduled_coef(global_step, ramp_steps,
                                                 coefs["content_closeness_coef_start"],
                                                 coefs["content_closeness_coef_end"])
            supervised_loss, ce, probs0, pos0_correct = compute_task_loss(
                expert, state, row["target"], codec, device, coefs, hp["label_smoothing"],
                source=row["source"], scheduled_sampling_prob=coefs["scheduled_sampling_prob"],
                rng=rng, return_probs0=True, brier_coef=brier_w,
                blank_answer_penalty_coef=blank_penalty_w,
                repetition_penalty_coef=repetition_penalty_w,
                content_closeness_coef=content_closeness_w,
            )

            if rng.random() < self_correct_p:
                supervised_loss = supervised_loss + coefs["self_correct_coef"] * self_correct_step(
                    model, expert, codec, device, row["input"], row["target"], coefs, rng,
                )

            # Scheduled supervised/RL blend (see HYPERPARAMS["reward"]'s
            # schedule comment). advantage uses this source's baseline
            # *before* this row's update (matching reasoning_to_text.py's
            # identical ordering) -- reward and rl_baselines are plain
            # floats, so none of this touches the autograd graph; only
            # logprob/entropy do. entropy_coef discourages the sampled
            # policy from collapsing to a near-deterministic distribution
            # (see t2t_rl_term/TextOutput.forward's return_entropy).
            sup_w, rl_w = _schedule_weights(global_step, total_steps, coefs)
            source = row["source"]
            if RL_MAX_TARGET_TOKENS is not None and len(codec.sp.encode_as_ids(row["target"])) + 2 > RL_MAX_TARGET_TOKENS:
                # T2T_RL_MAX_TARGET_TOKENS: a long target (a worked solution) skips the sampled generation, the main cost of the row, and trains
                # supervised only; the baseline of its source is left alone.
                sup_w, rl_w = 1.0, 0.0
                pg_loss = torch.zeros((), device=device)
            else:
                reward, logprob, entropy = t2t_rl_term(expert, state, row)
                pg_loss = -(reward - rl_baselines[source]) * logprob - coefs["entropy_coef"] * entropy
                momentum = coefs["rl_baseline_momentum"]
                rl_baselines[source] = momentum * rl_baselines[source] + (1 - momentum) * reward

            # Salience-gate anti-collapse terms (see salience_diversity_loss/
            # salience_margin_loss and the HYPERPARAMS["reward"] comment) --
            # computed on the same forward pass that already produced state,
            # no re-encode needed (unlike koleo_loss below, which does need
            # one, since this loop backward()s per row and salience_logits'
            # own graph is still live right here).
            gate_diversity = salience_diversity_loss(salience_logits)
            gate_margin = salience_margin_loss(salience_logits)

            # Decoder-output anti-collapse term (see decoder_diversity_loss
            # and the module docstring's "The" collapse postmortem) -- only
            # on rows the model isn't already getting right at position 0
            # (see decoder_diversity_loss's gating rationale), same pattern
            # as length_closeness_term's correctness gate above.
            decoder_div = (torch.zeros((), device=device) if pos0_correct
                          else decoder_diversity_loss(probs0, recent_probs0))

            loss = (sup_w * supervised_loss + rl_w * pg_loss
                    + coefs["salience_diversity_coef"] * gate_diversity
                    + coefs["salience_margin_coef"] * gate_margin
                    + coefs["decoder_diversity_coef"] * decoder_div)

            (loss / batch_size).backward()
            recent_probs0.append(probs0.detach())
            if len(recent_probs0) > coefs["decoder_diversity_buffer_size"]:
                recent_probs0.pop(0)
            accum += 1

            if accum == batch_size:
                # Anti-collapse regularizer (see koleo_loss/HYPERPARAMS["reward"]
                # ["koleo_coef"] and the module docstring's collapse postmortem):
                # pushes this batch's pooled state representations apart. Each
                # row's own state graph was already freed by its own backward()
                # call above (this loop does true per-row backward accumulation,
                # not a single batched forward/backward), so this re-encodes the
                # same batch_size rows just processed a second time -- a cheap
                # encode_to_state-only pass, not the full decoder -- purely to
                # get a live graph for this term's gradient, which joins the
                # same optimizer step as everything already accumulated above.
                # koleo_loss (state diversity) and P2.2's contrastive term
                # (decoder_diversity_contrastive_coef, see its HYPERPARAMS
                # comment) both need a fresh, live-graph forward pass over
                # this batch's rows -- each row's own graph from the main
                # loop above is already freed by that row's own backward()
                # call. Shares ONE encode_to_state call per row between both
                # terms (koleo only needs the pooled state; the contrastive
                # term needs that same state fed through the decoder for
                # probs0) rather than re-encoding independently, and combines
                # both into a SINGLE backward() call (not two separate ones)
                # since r_state is a shared upstream tensor for both branches
                # -- backward()ing one first would free graph buffers the
                # other still needs.
                # encoder_koleo/pool_koleo (see HYPERPARAMS["reward"]
                # ["encoder_koleo_coef"]/["pool_koleo_coef"] and
                # encode_to_state's return_encoder_memory comment): same
                # repulsion idea as koleo above, applied to combine.encoder's
                # own pre-pooling output and combine.pool's own output
                # instead of only the final pooled state -- encoder_koleo
                # was the direct fix for the relapse-after-small-gates
                # failure mode (slurm-4800583); pool_koleo is the same fix
                # one stage further downstream, added once a real run
                # (slurm-4829152) confirmed encoder_koleo itself recovers
                # (settles healthy for a long stretch) while state_sim still
                # fully collapses at some of those same checkpoints -- with
                # the encoder confirmed healthy, the remaining collapse has
                # nowhere left to hide except pooling/router. pool_koleo's
                # coefficient is currently 0.0 (its value is still computed
                # and logged; see HYPERPARAMS["reward"]["pool_koleo_coef"]
                # for why it duplicates koleo while the router gate is
                # small). Shares the SAME encode_to_state call per row as
                # koleo/contrastive below (two extra return values, not two
                # extra forward passes).
                koleo_rows = [train_rows[order[j]] for j in range(i - batch_size + 1, i + 1)]
                pooled_states, pooled_memories, pooled_pools, batch_probs0, batch_gold0 = [], [], [], [], []
                for r in koleo_rows:
                    r_state, r_memory, r_combined = encode_to_state(
                        model, r["input"], return_encoder_memory=True)
                    pooled_states.append(r_state.mean(dim=1).squeeze(0))
                    pooled_memories.append(r_memory.mean(dim=1).squeeze(0))
                    pooled_pools.append(r_combined.mean(dim=1).squeeze(0))
                    r_max_len = target_cap_for(r["source"]) if r["source"] in WIDE_TARGET_CAPS else gcfg["max_target_len_overrides"].get(r["source"])
                    r_tgt = codec.encode_target(r["target"], device, max_len=r_max_len)
                    r_logits, _ = teacher_forced_forward(expert, r_state, r_tgt[:, :-1])
                    batch_probs0.append(F.softmax(r_logits, dim=-1)[:, 0, :].squeeze(0))
                    batch_gold0.append(r_tgt[0, 1].item())
                contrastive = decoder_diversity_batch_contrastive_loss(
                    torch.stack(batch_probs0, dim=0), batch_gold0,
                    coefs["decoder_diversity_contrastive_temperature"])
                koleo = koleo_loss(torch.stack(pooled_states, dim=0))
                encoder_koleo = koleo_loss(torch.stack(pooled_memories, dim=0))
                pool_koleo = koleo_loss(torch.stack(pooled_pools, dim=0))
                mode_mass = decoder_mode_mass_loss(torch.stack(batch_probs0, dim=0))
                batch_term_loss = (
                    coefs["koleo_coef"] * koleo
                    + coefs["encoder_koleo_coef"] * encoder_koleo
                    + coefs["pool_koleo_coef"] * pool_koleo
                    + coefs["decoder_diversity_contrastive_coef"] * contrastive
                    + coefs["mode_mass_coef"] * mode_mass
                )
                batch_term_loss.backward()

                sync_gradients(model.parameters(), world_size)
                # T2T_GRAD_CLIP (default 0 = off, as before): global gradient-norm clip after the all-reduce.
                if _grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [q for g in optimizer.param_groups for q in g["params"]], _grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum = 0
                batch_idx += 1
                global_step += 1

                if main and global_step % 50 == 0:
                    # decoder_div/buffer_div: see _buffer_diversity's docstring --
                    # distinguishes "repulsion inactive" (both near 0) from
                    # "repulsion active but just relocating the collapse among a
                    # small fixed set of shortcuts" (decoder_div healthy-looking
                    # while buffer_div stays low) without re-deriving it from
                    # sample-output logs after the fact.
                    buffer_div = _buffer_diversity(recent_probs0)
                    # koleo: see koleo_loss's docstring for expected ranges --
                    # healthy pooled-state diversity is roughly -0.3 to -0.7,
                    # collapsed (near-identical state across the batch) is
                    # roughly +3 to +18. Never logged before despite being
                    # backward()'d every optimizer step, which made "is state
                    # itself collapsing" unanswerable without an ad-hoc probe.
                    gates = gate_scale_summary(model)
                    cm_memory = common_mode_ratio(torch.stack(pooled_memories, dim=0))
                    cm_state = common_mode_ratio(torch.stack(pooled_states, dim=0))
                    print(f"  e{epoch} row{i} step{global_step} "
                          f"source={row['source']} ce={ce:.4f} brier_w={brier_w:.4f} "
                          f"blank_w={blank_penalty_w:.4f} rep_w={repetition_penalty_w:.4f} "
                          f"cc_w={content_closeness_w:.4f} decoder_div={decoder_div.item():.4f} "
                          f"buffer_div={buffer_div:.4f} contrastive={contrastive.item():.4f} "
                          f"koleo={koleo.item():.4f} "
                          f"encoder_koleo={encoder_koleo.item():.4f} "
                          f"mode_mass={mode_mass.item():.4f} "
                          f"pool_koleo={pool_koleo.item():.4f} "
                          f"cm_memory={cm_memory:.3f} cm_state={cm_state:.3f} "
                          f"gate_lin_attn={gates['linear_attn_mean']:.4f} "
                          f"gate_lin_ffn={gates['linear_ffn_mean']:.4f} "
                          f"gate_full_attn={gates['full_attn_mean']:.4f} "
                          f"gate_full_ffn={gates['full_ffn_mean']:.4f} "
                          f"gate_pool_ffn={gates['pool_ffn']:.4f} "
                          f"gate_router={gates['router_state']:.4f} "
                          f"lr={scheduler.get_last_lr()[0]:.2e}")
                    wandb_log({"train/ce_loss": ce, "train/brier_w": brier_w,
                              "train/blank_penalty_w": blank_penalty_w,
                              "train/repetition_penalty_w": repetition_penalty_w,
                              "train/content_closeness_w": content_closeness_w,
                              "train/decoder_div": decoder_div.item(),
                              "train/buffer_div": buffer_div,
                              "train/contrastive": contrastive.item(),
                              "train/koleo": koleo.item(),
                              "train/encoder_koleo": encoder_koleo.item(),
                              "train/pool_koleo": pool_koleo.item(),
                              "train/cm_memory": cm_memory, "train/cm_state": cm_state,
                              **{f"train/gate_{k}": v for k, v in gates.items()},
                              "train/lr": scheduler.get_last_lr()[0],
                              "epoch": epoch, "row": i})

                # Intermediate weight saving after each batch (optimizer step).
                # Eval-step checkpoints already embed val_loss, which strictly
                # subsumes a plain ckpt_every save at the same global_step, so
                # only fall back to the plain save when this step isn't also
                # an eval step (avoids two near-duplicate files for one step).
                # Rank-0-only: no collective involved, so other ranks just
                # move on to their next row instead of waiting.
                if main and global_step % eval_every == 0:
                    val = validate(model, expert, codec, device, val_rows, coefs, val_sample)
                    best_val = min(best_val, val)
                    stopper.note(val)
                    (rewards, unique_pred_fraction, most_common_pred_fraction, precision_recall,
                     state_similarity) = evaluate_rewards(
                        model, expert, val_rows, sample_size=200, seed=global_step)
                    gate = gate_health(model, val_rows)
                    gate_str = (f" gate_salience_mean={gate['salience_mean']:.4f}"
                                f" gate_salience_min={gate['salience_min']:.4f}"
                                f" gate_salience_max={gate['salience_max']:.4f}") if gate else ""
                    pr_str = {k: (round(p, 3), round(r, 3)) for k, (p, r) in precision_recall.items()}
                    # state_similarity: see evaluate_rewards' docstring -- both
                    # numbers near 1.0 (within_source ~= across_source) points
                    # at upstream state-collapse; across_source clearly lower
                    # than within_source points at a downstream decoder
                    # ignoring a genuinely-varying state instead.
                    # most_common_pred_fraction: see evaluate_rewards' docstring
                    # -- distinguishes "many distinct wrong answers" from "one
                    # fluent default word standing in for almost everything,"
                    # which unique_pred_fraction alone can't.
                    print(f"  [val] step {global_step}: val_loss={val:.4f} "
                          f"(best={best_val:.4f}) rewards="
                          f"{ {k: round(v, 3) for k, v in rewards.items()} }{gate_str} "
                          f"unique_pred_fraction={unique_pred_fraction:.3f} "
                          f"most_common_pred_fraction={most_common_pred_fraction:.3f} "
                          f"state_sim_within={state_similarity['within_source']:.4f} "
                          f"state_sim_across={state_similarity['across_source']:.4f} "
                          f"precision_recall={pr_str}")
                    wandb_log({"val/loss": val, "val/unique_pred_fraction": unique_pred_fraction,
                              "val/most_common_pred_fraction": most_common_pred_fraction,
                              "val/state_sim_within": state_similarity["within_source"],
                              "val/state_sim_across": state_similarity["across_source"],
                              **{f"val/reward_{k}": v for k, v in rewards.items()},
                              **{f"val/precision_{k}": p for k, (p, _) in precision_recall.items()},
                              **{f"val/recall_{k}": r for k, (_, r) in precision_recall.items()},
                              **({f"val/gate_{k}": v for k, v in gate.items()} if gate else {})})
                    if _per_source_eval:
                        _was_training = model.training
                        model.eval()
                        ps = per_source_report(model, expert, val_rows, codec, device, seed=global_step)
                        model.train(_was_training)
                        print(f"  [per-source] step {global_step}: " + " ".join(
                            f"{k}:acc={v['acc']}/maj={v['majority']}/margin={v['margin']}/ce={v['ce']}/gap={v['gap']}/n={v['n']}"
                            for k, v in ps.items()), flush=True)
                        wandb_log({f"val/{k}_first_token_margin": v["margin"] for k, v in ps.items()})
                        for msg in watchdog.update(global_step, unique_pred_fraction, ps):
                            print(f"  [WATCHDOG] {msg}", flush=True)
                    save_checkpoint(model, optimizer, epoch, i + 1, global_step, best_val,
                                    val_loss=val, rl_baselines=rl_baselines,
                                    checkpoint_prefix=checkpoint_prefix)
                elif main and global_step % ckpt_every == 0:
                    save_checkpoint(model, optimizer, epoch, i + 1, global_step, best_val,
                                    rl_baselines=rl_baselines, checkpoint_prefix=checkpoint_prefix)

        # ---- End-of-epoch validation + checkpoint --------------------------- #
        # All ranks must reach this point before any starts the next epoch's
        # loop (rank 0's extra validation/checkpoint work makes it slower per
        # epoch than the others).
        barrier(is_distributed)
        start_row = 0
        if not main:
            if stopper.enabled and broadcast_flag(False, is_distributed, device):
                break                                # rank 0 decided to stop
            continue
        val = validate(model, expert, codec, device, val_rows, coefs, val_sample)
        best_val = min(best_val, val)
        stopper.note(val)
        (rewards, unique_pred_fraction, most_common_pred_fraction, precision_recall,
         state_similarity) = evaluate_rewards(
            model, expert, val_rows, sample_size=300, seed=epoch)
        gate = gate_health(model, val_rows)
        gate_str = (f" gate_salience_mean={gate['salience_mean']:.4f}"
                    f" gate_salience_min={gate['salience_min']:.4f}"
                    f" gate_salience_max={gate['salience_max']:.4f}") if gate else ""
        pr_str = {k: (round(p, 3), round(r, 3)) for k, (p, r) in precision_recall.items()}
        print(f"[epoch {epoch}] val_loss={val:.4f} (best={best_val:.4f}) rewards={rewards}{gate_str} "
              f"unique_pred_fraction={unique_pred_fraction:.3f} "
              f"most_common_pred_fraction={most_common_pred_fraction:.3f} "
              f"state_sim_within={state_similarity['within_source']:.4f} "
              f"state_sim_across={state_similarity['across_source']:.4f} "
              f"precision_recall={pr_str}")
        wandb_log({"val/epoch_loss": val, "epoch": epoch,
                  "val/unique_pred_fraction": unique_pred_fraction,
                  "val/most_common_pred_fraction": most_common_pred_fraction,
                  "val/state_sim_within": state_similarity["within_source"],
                  "val/state_sim_across": state_similarity["across_source"],
                  **{f"val/precision_{k}": p for k, (p, _) in precision_recall.items()},
                  **{f"val/recall_{k}": r for k, (_, r) in precision_recall.items()},
                  **({f"val/gate_{k}": v for k, v in gate.items()} if gate else {})})
        stop_now = stopper.end_epoch() if stopper.enabled else False
        save_checkpoint(model, optimizer, epoch, len(order), global_step, best_val,
                        val_loss=val, epoch_complete=True, rl_baselines=rl_baselines,
                        checkpoint_prefix=checkpoint_prefix,
                        extra_state={"early_stop": stopper.state()} if stopper.enabled else None)
        if stopper.enabled:
            broadcast_flag(stop_now, is_distributed, device)
            if stop_now:
                print(f"[early stop] no improvement of at least {stopper.min_delta} in the validation loss for {stopper.bad_epochs} "
                      f"epochs (best {stopper.best:.4f}); stopping after epoch {epoch}. The 'best' checkpoint is kept.")
                break

    barrier(is_distributed)
    if not main:
        return
    # A stage whose LAST save failed has trained weights that are not on disk; the files there are from an earlier interval (or from the first checkpoint).
    # Stripping and "completing" them would present stale weights as the stage's result, so stop instead. (Not behind an option: it only fires on a failure
    # that used to end in a falsely finished stage or in an error one step later.)
    if CKPT_STATE["consecutive"] > 0:
        raise RuntimeError(f"the last {CKPT_STATE['consecutive']} checkpoint save(s) of this stage failed ({CKPT_STATE['total']} in all): the weights on disk are "
                           f"older than the end of training, so the stage is NOT marked complete. Free the space or quota and resubmit the same command.")
    # 'best'/'latest' are maintained continuously by save_checkpoint (see its
    # docstring), so no finalize step is needed here -- just read them. The
    # embedded training-state payload on this stage's expert_registry tags is
    # no longer needed now that training has genuinely finished, so it's
    # stripped out (the file itself stays -- it's a permanent artifact now,
    # not a throwaway).
    _strip_training_state(f"{checkpoint_prefix}_expert_registry")
    best_text_output = find_weights(f"{checkpoint_prefix}_text_output", "best")
    latest_text_output = find_weights(f"{checkpoint_prefix}_text_output", "latest")
    print(f"\n[done] text_to_text {checkpoint_prefix} complete.")
    print(f"[optimal weights] text_output -> {best_text_output or latest_text_output}")
    print(f"[latest weights] text_output -> {latest_text_output}")
    if best_text_output is None and warm_start_prefix and (VAL_MODE == "clean" or stopper.enabled or VAL_BASELINE):
        print(f"[result] no evaluation beat the starting weights ({warm_start_prefix}): keep using {warm_start_prefix}; "
              f"the 'latest' files of {checkpoint_prefix} are not an improvement and should not be used as the next stage's start.")


# --------------------------------------------------------------------------- #
# Stage driver
# --------------------------------------------------------------------------- #
STAGE0_WINNER_PATH = os.path.join(PROJECT_DIR, "stage0_winner.json")


def apply_stage0_winner(path=None, env=None, target=None):
    """Apply the configuration of stage 0's winning candidate (written by screen_stage0.py select) so that stages 1
    and 2 build the same architecture and use the same hyperparameters as the weights they warm-start from.

    config_env entries are set in `env` (default os.environ), and the T2T_OVERRIDES-style 'overrides' are applied to
    HYPERPARAMS (and to the training hyperparameters through _HP_OVERRIDES). Returns the winner dict, or None when there
    is no winner file. Every rank calls this with the same file, so every rank ends up identical.
    T2T_IGNORE_STAGE0_CONFIG=1 skips it (the weights are still used)."""
    env = os.environ if env is None else env
    path = STAGE0_WINNER_PATH if path is None else path
    if env.get("T2T_IGNORE_STAGE0_CONFIG", "0") == "1" or not os.path.isfile(path):
        return None
    with open(path) as f:
        winner = json.load(f)
    for k, v in winner.get("config_env", {}).items():
        env[k] = str(v)
    _HP_OVERRIDES.update(apply_overrides(winner.get("overrides", {}), target=target))
    # The winner is the baseline configuration; what the user passed explicitly in T2T_OVERRIDES wins over it (before Round 24 the winner's
    # values replaced the user's for any key both set, for example hp.learning_rate).
    user = env.get("T2T_OVERRIDES", "")
    if user:
        _HP_OVERRIDES.update(apply_overrides(user, target=target))
    return winner


def run_stages(args, device, rank=0, world_size=1):
    """The tune stage stays single-process (rank 0 only, other ranks idle at
    a barrier) -- many short, independent trials is a different, unrelated
    axis of parallelism from data-parallel training (see dist_utils.py's
    module docstring). Both train stages run on every rank via
    train_stage()'s own distributed handling. train_stage1/train_stage2 each
    get their own stop-and-resubmit boundary, exactly like tune does --
    stage 2 warm-starts from stage 1's finished weights (see
    build_model's fallback_prefix) once resubmitted."""
    from dist_utils import barrier, is_main_process

    is_distributed = world_size > 1
    main = is_main_process(rank)
    progress = load_progress()

    if "tune" not in progress["completed"]:
        if main:
            init_wandb(args.wandb_key, "tune")
            tune(device)
            mark_stage_done("tune")
            finish_wandb()
            print("\n*** Stage 'tune' complete. Stopping for review. "
                  "Re-submit the job to continue with training. ***")
        barrier(is_distributed)
        return

    # Stages 1 and 2 use the architecture and hyperparameters of stage 0's winner (a no-op if there is none).
    winner = apply_stage0_winner()

    if "train_stage1" not in progress["completed"]:
        # Stage 0 (screening) picks the configuration and the warm-start weights. T2T_SKIP_SCREEN=1 bypasses it.
        if "screen" not in progress["completed"] and os.environ.get("T2T_SKIP_SCREEN", "0") != "1":
            if main:
                print("\n*** Stage 0 (screening) has not completed. Run screen_stage0.sh first: it picks the decoder "
                      "configuration and writes the weights that stage 1 starts from. Set T2T_SKIP_SCREEN=1 to run "
                      "stage 1 without it. Stopping. ***")
            barrier(is_distributed)
            return
        has_stage0 = bool(find_weights("t2t_stage0_expert_registry", "best") or find_weights("t2t_stage0_expert_registry", "latest"))
        stage1_init = STAGE1_INIT_PREFIX or ("t2t_stage0" if has_stage0 else None)
        if STAGE1_INIT_PREFIX and not (find_weights(f"{STAGE1_INIT_PREFIX}_expert_registry", "best")
                                       or find_weights(f"{STAGE1_INIT_PREFIX}_expert_registry", "latest")):
            raise RuntimeError(f"T2T_STAGE1_INIT_PREFIX={STAGE1_INIT_PREFIX!r}: no {STAGE1_INIT_PREFIX}_expert_registry_(best|latest)_epoch_*.pt "
                               f"in {WEIGHTS_DIR}")
        if main:
            if winner:
                print(f"[stage0] winner {winner['candidate']} (score {winner['score']:.3f}); config_env={winner['config_env']} "
                      f"overrides={winner['overrides']}")
            print(f"[stage0] stage 1 warm start from: {stage1_init} (stage-0 weights present: {has_stage0}; "
                  f"T2T_STAGE1_INIT_PREFIX={STAGE1_INIT_PREFIX})")
            init_wandb(args.wandb_key, "train_stage1")
        train_stage(device, stage_sources=STAGE1_SOURCES, epochs_key="epochs_stage1",
                   checkpoint_prefix=STAGE1_PREFIX, warm_start_prefix=stage1_init,
                   rank=rank, world_size=world_size)
        if main:
            mark_stage_done("train_stage1")
            finish_wandb()
            print("\n*** Stage 'train_stage1' complete. Stopping for review. "
                  "Re-submit the job to continue with stage 2. ***")
        barrier(is_distributed)
        return

    if "train_stage2" not in progress["completed"]:
        if STAGE2_INIT_PREFIX and not (find_weights(f"{STAGE2_INIT_PREFIX}_expert_registry", "best")
                                       or find_weights(f"{STAGE2_INIT_PREFIX}_expert_registry", "latest")):
            raise RuntimeError(f"T2T_STAGE2_INIT_PREFIX={STAGE2_INIT_PREFIX!r}: no {STAGE2_INIT_PREFIX}_expert_registry_(best|latest)_epoch_*.pt "
                               f"in {WEIGHTS_DIR}")
        stage2_init = STAGE2_INIT_PREFIX or extended_stage1_prefix() or STAGE1_PREFIX
        if main:
            print(f"[stage2] warm start from: {stage2_init}" + (" (T2T_STAGE2_INIT_PREFIX)" if STAGE2_INIT_PREFIX else
                  " (the base tag's stage-1 weights: the dataset extends it)" if extended_stage1_prefix() else " (the stage-1 weights)"))
            if stage2_set() == "wide":
                print(f"[stage2] sources: {sorted(stage2_sources())} (T2T_STAGE2_SET=wide)")
            marker = write_text_escape_marker(STAGE2_PREFIX)
            if marker:
                print(f"[stage2] text layer {text_escape_settings()}: marker written to {marker}")
            init_wandb(args.wandb_key, "train_stage2")
        train_stage(device, stage_sources=stage2_sources(), epochs_key="epochs_stage2",
                   checkpoint_prefix=STAGE2_PREFIX, warm_start_prefix=stage2_init,
                   rank=rank, world_size=world_size, replay=STAGE2_REPLAY)
        if main:
            mark_stage_done("train_stage2")
            finish_wandb()

    if main:
        print("\nAll text_to_text stages complete.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Text-to-text tuning/training.")
    p.add_argument("--token", default="_", help="Hugging Face token.")
    p.add_argument("--wandb_key", default="_", help="Weights & Biases API key.")
    p.add_argument("--prepare_data_only", action="store_true",
                   help="Compile + split the CSV dataset, then exit.")
    p.add_argument("--reset_progress", action="store_true",
                   help="Clear stage progress (does not delete weights/data).")
    return p.parse_args()


def main():
    # Degrades to single-process (rank 0, world_size 1) automatically when
    # not launched via torchrun -- see dist_utils.py's module docstring.
    from dist_utils import cleanup_distributed, init_distributed, is_main_process, rank0_first

    args = parse_args()
    rank, world_size, local_rank, is_distributed, device = init_distributed()
    main_process = is_main_process(rank)
    print(f"[device] {device}" + (f" (rank {rank}/{world_size})" if is_distributed else ""))

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    if args.token and args.token != "_":
        try:
            from huggingface_hub import login
            login(token=args.token)
        except Exception as e:
            if main_process:
                print(f"[hf] login skipped: {e}")

    if args.reset_progress:
        if main_process:
            save_progress({"completed": []})
            print("[progress] reset.")
        cleanup_distributed(is_distributed)
        return

    if args.prepare_data_only:
        rank0_first(rank, world_size, ensure_dataset_ready)
        if main_process:
            print("[data] Preparation complete.")
        cleanup_distributed(is_distributed)
        return

    run_stages(args, device, rank=rank, world_size=world_size)
    cleanup_distributed(is_distributed)


if __name__ == "__main__":
    sys.exit(main())
