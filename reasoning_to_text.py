"""
Reasoning-expert training for the ensemble multimodal research model.

Overview
--------
Unlike text_to_text.py / ocr_to_text.py / image_to_text.py (which all use
``MultimodalModel(text_only=True)`` and never touch the reasoning expert at
all -- confirmed by direct inspection before writing this file), this script
is the *first* place in the repo that trains models/Experts/Reasoning.py's
``ReasoningExpert`` and the router/expert-registry selection mechanism it
depends on. Two things the reasoning expert already had, verified by reading
Reasoning.py/Logic.py/ExpRegistry.py directly before writing any of this:

    - A genuine TRM ("Two-layer Transformer decoder" core, ``TRMBlock``)
      with ACT halting, reused recursively.
    - A VAE bolt-on (``ReasoningVAE`` + ``ReasoningExpert.set_vae()``),
      inert until attached -- exactly the "post-training attachment"
      described in Reasoning.py's own docstring.

Two things it did *not* have, and that this script had to build:

    - Any loss function at all on ReasoningExpert (it only ever returned
      ``(None, state)`` with no gradient-usable ponder/KL access -- see the
      small addition in Reasoning.py: ``last_ponder_cost_raw`` /
      ``last_kl_loss_raw``, non-detached siblings of the existing detached
      logging attributes, added because forward()'s return signature is a
      fixed contract OverallModel.py depends on and couldn't be changed).
    - Any expert-selection *loss*. ``ExpRegistry.score()``/``compare()``
      already compute a route-vector-vs-expert-embedding similarity
      (confirmed genuinely present), but nothing in the repo ever turned
      that into a training signal -- see ``selection_loss`` below, a
      standard cross-entropy over ``expert_registry.score(route_vec)``
      against a per-row "which expert *should* this have routed to" label
      that this script constructs from each row's source (reasoning tasks
      -> "reasoning", non-reasoning tasks -> "text_output"), since no such
      ground-truth label exists anywhere in the model itself.
    - A reasoning-chain-text-vs-hidden-state comparison (did not exist
      anywhere in the repo at all) -- see ``trajectory_imitation_loss``.

Two-phase curriculum (VAE bolts onto the already-trained TRM, not from
scratch)
------------------------------------------------------------------------
    1. traj_gen              -> offline: Qwen2.5-VL-7B generates a
                                 reasoning trajectory (chain-of-thought text
                                 + final answer) for every row that needs
                                 the reasoning expert, cached to a resumable
                                 JSONL sidecar (see generate_trajectories()).
    2. tune                  -> ONE Optuna search, reused for both the TRM
                                 and VAE training stages -- the VAE stage is
                                 a light structural bolt-on at a near-frozen
                                 base LR (see vae_lr_scale), not an
                                 independent architecture needing its own
                                 hyperparameter search.
    3. reasoning_train_trm   -> full resumable training, TRM only
                                 (expert.vae is None the whole stage).
    4. reasoning_train_vae   -> resumes from stage 3's finished checkpoint
                                 (warm-starting combine/router/expert_registry
                                 too, not just the reasoning expert -- see
                                 that stage's train() call for the VAE
                                 cold-start path, which reads the TRM stage's
                                 own per-component tagged files directly),
                                 attaches
                                 ReasoningVAE, and trains with two LR groups:
                                 the base TRM/ACT/BAR/MemoryLookback params at
                                 ``learning_rate * vae_lr_scale`` (near-frozen,
                                 per the task spec), the new VAE params at the
                                 full tuned learning_rate.
    5. reasoning_rl          -> small REINFORCE fine-tune with no expert
                                 trajectories at all (no Qwen dependency),
                                 optimizing the same task reward metrics
                                 directly. Needs TextOutputExpert.forward()
                                 to expose a sampled sequence's log-prob,
                                 which it didn't -- see the small,
                                 backward-compatible ``return_logprob=False``
                                 addition in TextOutput.py (existing 2-tuple
                                 return unchanged unless a caller opts in).

Tasks (entire datasets, interleaved, no per-source caps -- same
"think-on-its-feet" reasoning as text_to_text.py/image_to_text.py):

    - logi_glue    (FOLIO + PrOntoQA configs of logicreasoning/logi_glue --
                    NOT the four configs text_to_text.py's load_logi_glue
                    uses; same already-verified {input, answer_text} schema
                    reused directly from that function's own docstring, see
                    LOGI_GLUE_HF/LOGI_GLUE_CONFIGS below). Reasoning expert
                    used. Reward: binary accuracy (exact_match).
    - numinamath   (AI-MO/NuminaMath-CoT). Reasoning expert used. Reward:
                    "close match or ROUGE-L" -- close_match (numeric
                    tolerance / exact) first, else a continuous ROUGE-L
                    partial-credit score (see compute_reward_metric).
    - geoqa        (best-effort HF mirror id, unverified -- see the
                    GEOQA_HF comment, same caveat as image_to_text.py).
                    Reasoning expert used, needs the vision encoder too.
                    Reward: exact match.
    - truthfulqa   (truthfulqa/truthful_qa, "generation" config). Reasoning
                    expert *skipped* -- routed straight to text_output, per
                    the task spec. Reward: exact match.
    - commonsenseqa (tau/commonsense_qa). Reasoning expert *skipped*, MCQ
                    accuracy (exact_match on the gold option letter, same
                    scheme as image_to_text.py's ai2d/scienceqa).

Which sources skip the reasoning expert is exactly the same signal used to
build the expert-selection loss's ground-truth label (REASONING_SOURCES /
NO_REASONING_SOURCES below) -- one flag serves both purposes, since "does
this row need reasoning" and "what's the correct expert for this row" are
the same fact.

Reward composition (see compute_task_loss): task CE + length penalty +
text_output's own ponder cost (identical to the other three scripts) +
brier calibration -- coefficient intentionally *larger* here (0.15 vs.
0.02-0.05 elsewhere, per explicit instruction: this stage's answers involve
genuine uncertainty, unlike the mostly-short/low-ambiguity answers the other
stages calibrate against) -- plus, only when the reasoning expert was used:
the reasoning expert's own ACT ponder cost ("number of iterations"), a flat
"expert was called" cost ("requiring experts called"), the VAE's KL term
(zero when no VAE is attached, so this term is always safe to include
unconditionally), the expert-selection loss, and (when a Qwen trajectory is
available and passes its ROUGE-L quality gate) the SRL imitation loss.

Self-correction training (generate an answer, corrupt it half the time,
train the model to say whether the shown answer is right) is the same
pattern as the other three *_to_text.py scripts, routed through the
reasoning expert first when the row needs it -- see self_correct_step.

Supervised/RL loss schedule (TRM + VAE stages only -- see
HYPERPARAMS["reward"]'s schedule comment and reasoning_rl_term):
every training row's full supervised composite above is additionally
blended, every step, with a single-sample REINFORCE term reusing the same
sampled-generation + compute_reward_metric mechanism reasoning_rl's own
stage uses -- both objectives train simultaneously rather than in disjoint
stages, with each side's weight linearly scheduled by training progress
(supervised dominant early, RL dominant late) so neither an
over-constraining supervised signal nor an abruptly-introduced RL signal
(gradient collapse) wins by default. reasoning_rl (stage 5) is deliberately
left untouched by this and stays pure REINFORCE.

Phased curriculum (CHANGELOG_reasoning_to_text.md, Round 1)
------------------------------------------------------------
The five stages above no longer run once over one mixed dataset. The reasoning expert is trained in four PHASES, chosen per
run with the environment variable R2T_PHASE, each continuing from the previous phase's finished weights:

    trm_text    TRM only (no VAE), text rows        stages: traj_gen, tune, train
    trm_ocr     TRM only, OCR page + text rows      stages: traj_gen, train           (needs the frozen OCR encoder)
    vae_text    VAE attached (the added module),    stages: train                     (base TRM near-frozen, VAE at full lr)
                text rows
    vae_image   VAE attached, image + text rows     stages: traj_gen, train           (needs the frozen vision encoder)
    rl          the small REINFORCE-only stage      stages: train

Each phase has its own data folder, progress file (reasoning_to_text_progress_<phase>.json) and weight prefix
(reasoning_<phase>_*). Resubmitting the launcher with the same R2T_PHASE runs that phase's next unfinished stage, exactly as
before. A phase refuses to start unless its predecessor finished (R2T_COLD_START=1 overrides); the first phase starts from
R2T_INIT_PREFIX (for example t2t_stage2_long_l1: its text_output, combine and router) or, without it, from scratch.
R2T_REPLAY (default 0.25) mixes rows of the earlier phases into a later phase so what was learned is not forgotten.
R2T_SELECTOR=fixed sends every row through the reasoning expert and switches the selection loss off (the educational agent's
fixed selector: Logic.FixedSequenceRouter swapped into the same MultimodalModel, CHANGELOG_Logic.md Round 2).

Checkpoint naming, resumability, distributed training, the Optuna
target-total/OOM-soft-fail machinery, and _prune_other_tagged_files' resume-
miss safety check are all identical in spirit and code to the other three
*_to_text.py scripts (duplicated, not imported -- established project
convention).

Round 5 additions (CHANGELOG_reasoning_to_text.md; all opt-in, none changes a command that worked before)
-----------------------------------------------------------------------------------------------------
The phases above write one- to ten-token answers, while the decoder they train was made fluent on worked solutions of up to 512 tokens by
text_to_text.py. In the fit mock the decoder's cross-entropy on real long text rose from 11 to 27 nats across the phases (Logs/RUNS_CATALOG.md
section 27a). These options keep that ability and let the reasoning module use it:

    R2T_TEXT_REPLAY=0.25   every epoch also trains on 0.25 x (the phase's own rows) text rows from a text_to_text dataset, a new window of them each
                           epoch, and validation gets the same share of rows whose question was not trained on. R2T_TEXT_REPLAY_TAG=wide-full picks the
                           dataset (default long), R2T_TEXT_REPLAY_SOURCES the sources (notation of t2t_replay.parse_sources: names, `old`, `wide`; default
                           `old` plus `wide` when the dataset has license-clean wide sources; a source that needed a license switch is replayed only when
                           named), R2T_TEXT_REPLAY_POOL=20000 the rows kept per source, R2T_T2T_DATA_DIR where the data is. Replayed rows are named t2t_<source>,
                           keep their own target caps (up to 512 tokens), are converted to this phase's character space, go through the text decoder
                           without the reasoning expert (unless R2T_SELECTOR=fixed), are weighted 1 whatever the supervised schedule says, and skip the
                           self-correction and sampled-generation (RL) terms, whose 32-token generations are meaningless for a long target. The rl
                           phase does not replay text.
    R2T_OVERRIDES='{"reward.trajectory_decoder_coef": 0.5}'
                           the decoder also writes the worked solution (the dataset's own for NuminaMath and GSM8K, Qwen's elsewhere, only when it passes the
                           same ROUGE gate as the imitation term) from the reasoning-refined state: teacher-forced cross-entropy on the whole trajectory,
                           skipped for a trajectory longer than global.max_trajectory_target_len (384 tokens; never cut, a cut target teaches a false
                           early stop), on a share reward.trajectory_decoder_prob (1.0) of the eligible rows, outside the supervised/RL schedule.
    R2T_OVERRIDES='{"decoder_lr_scale": 0.1}'
                           the text_output decoder trains at 0.1 x the learning rate of the rest (text_to_text.py trained it at 0.3 x through the stage-0
                           winner's T2T_DECODER_LR_SCALE, which this script did not apply). Default 1.0 = one parameter group, as before. Do not change it
                           between a run and its resume: the optimizer state would not match (the resume stops with an error).
    The text layer. Unset, R2T_TEXT_ESCAPE follows the weights the phase starts from (its own, else its predecessor phase's, else R2T_INIT_PREFIX's):
    the marker file `<prefix>_text_escape.json` that text_to_text.py and ocr_to_text.py write beside weights trained under the layer (text_escape.py).
    Inputs, targets, aliases and trajectories are then written in that character space and the reward is judged on the plain text; the phase writes
    its own marker so the next phase follows. R2T_TEXT_ESCAPE=0 or 1 states it explicitly; a value that contradicts the starting weights stops the run.

Round 7 additions (CHANGELOG_reasoning_to_text.md, CHANGELOG_r2t_data.md; all opt-in: with none of them set nothing above changes)
-----------------------------------------------------------------------------------------------------------------------------------

    R2T_MIX=v2             the user's mixes of 2026-11-10 (r2t_data.py): the same five phases, names, order and weight prefixes, other sources, other data folders and progress
                           files (`reasoning_to_text_progress_<phase>_v2.json`). One dataset per modality, rows tagged base / extra: trm_text trains on the base text rows (NuminaMath,
                           GSM8K, CommonsenseQA, LogiGlue, TruthfulQA, MetaMathQA, OpenMathInstruct-2, RuleTaker, StrategyQA, DROP, QASC, FinQA), vae_text on base + extra (+ a new
                           NuminaMath slice, AQuA-RAT, MathInstruct, hendrycks_math, HotpotQA, TAT-QA); trm_ocr on DocVQA (all of it, from the OCR stage's extended folder,
                           R2T_DOCVQA_DIR), rendered logic / math / DROP / FinQA / TAT-QA pages, TAT-DQA (pages rendered by render_tatdqa_pages.py, R2T_TATDQA_PAGES) and step
                           checking on a rendered solution; vae_image on the image stage's dataset (the same IMG2T_* variables, base + the IMG2T_EXTRA slice); rl on a sample of those
                           image rows plus DeepScaleR, OpenR1-Math, Eurus-2-RL-Data and Big-Math-RL-Verified. A problem is validation by a hash of its text in every phase. No Qwen
                           trajectories: the worked solutions are the datasets' own (traj_gen is skipped; a phase has fewer stages). Caps: R2T_OVERRIDES data.<source>_cap.
    R2T_FULL_RES=1         image rows go to the vision encoder at their own size and aspect ratio (longest side at most R2T_FULL_RES_MAX_SIDE, default 1024) instead of the 224 squash.
    R2T_CKPT_EVERY / R2T_EVAL_EVERY   optimizer steps between checkpoints (default 1) and between evaluations (default 300): at these data sizes both dominate the step time.
    Each epoch also logs `[epoch N] trained R rows per rank in M min (x rows/s per rank, y rows/s overall ...)`.
"""

import argparse
import glob
import hashlib
import io
import json
import math
import os
import pickle
import random
import re
import string
import sys
import time
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
import t2t_replay          # text rows of a text_to_text dataset for the replay (CHANGELOG_t2t_replay.md); stdlib only
import stage_gates         # recorded acceptance tests the next stage requires (CHANGELOG_stage_gates.md)
import text_escape        # the reversible unknown-token layer (CHANGELOG_text_escape.md); stdlib only
import img2t_data         # the image stage's one-copy-per-image store and its downloader (CHANGELOG_img2t_data.md); stdlib at import
import r2t_data           # the v2 mixes, R2T_MIX=v2 (CHANGELOG_r2t_data.md); stdlib at import

# R2T_SCRATCH_DIR / R2T_STATE_DIR / R2T_WEIGHTS_DIR move the data, the progress files and the weights (tests use temporary
# directories; the defaults are the cluster paths and are unchanged).
SCRATCH_DIR = os.environ.get("R2T_SCRATCH_DIR") or os.path.join(os.environ.get("CLUSTER_SCRATCH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "scratch"), "")
DATA_DIR = os.path.join(SCRATCH_DIR, "reasoning_to_text_data")
STATE_DIR = os.environ.get("R2T_STATE_DIR", PROJECT_DIR)
STUDY_DIR = os.path.join(STATE_DIR, "studies", "reasoning_to_text")
# All weight files -- including the resumable "_wrapper" checkpoints --
# live here on barn, never on scratch. scratch is reserved strictly for
# datasets/HF cache. Shared with every other *_to_text.py / enc_pre.py.
WEIGHTS_DIR = os.environ.get("R2T_WEIGHTS_DIR", os.path.join(PROJECT_DIR, "weights"))
HF_CACHE = os.path.join(DATA_DIR, "hf_cache")
# PROGRESS_PATH, COMPILED_DIR, TRAIN_DIR, VAL_DIR and TRAJECTORY_JSONL depend on the phase: see "Phases" below.
# Resumable JSONL sidecar for Qwen-generated trajectories, keyed by row_id
# (assigned once at compile time -- see compile_dataset). Not an arrow
# dataset: arrow datasets aren't efficiently appendable/updatable in place,
# and this needs to survive a killed/resubmitted job mid-generation the same
# way every other long-running stage in this project does.

TOKENIZER_PATH = os.path.join(MODELS_DIR, "Encoders", "multimodal_bpe.model")
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# Same {input, answer_text} schema as text_to_text.py's load_logi_glue --
# see that function's docstring for how it was verified. Different configs
# here (FOLIO + PrOntoQA specifically, per this stage's task spec) from
# text_to_text.py's four (proofwriter/logiQA/logicNLI/babi_task_16).
LOGI_GLUE_HF = "logicreasoning/logi_glue"
# Config names are lowercase on the hub ('folio'/'prontoqa'), not 'FOLIO'/
# 'PrOntoQA' -- confirmed against the dataset's own BuilderConfig list.
LOGI_GLUE_CONFIGS = ["folio", "prontoqa"]
NUMINAMATH_HF = "AI-MO/NuminaMath-CoT"
# geoqa moved off HF entirely (MathLLMs/GeoQA doesn't exist on the Hub) to
# Geometry3K, its original official academic source -- see
# GEOMETRY3K_GDRIVE_FOLDER_ID/load_geoqa's comments for the full rationale
# (same swap as image_to_text.py's identical GeoQA -> Geometry3K change;
# duplicated here rather than imported per this project's established
# self-contained-scripts convention).
GEOMETRY3K_GDRIVE_FOLDER_ID = "1d05WYXtlgKIoaPpK1v94LYph_heiXM7Z"
TRUTHFULQA_HF = "truthfulqa/truthful_qa"
TRUTHFULQA_CONFIG = "generation"
COMMONSENSEQA_HF = "tau/commonsense_qa"
GSM8K_HF = "openai/gsm8k"
DOCVQA_HF = "lmms-lab/DocVQA"
DOCVQA_CONFIG = "DocVQA"
CHARTQA_HF = "HuggingFaceM4/ChartQA"
AI2D_HF = "lmms-lab/ai2d"
SCIENCEQA_HF = "derek-thomas/ScienceQA"

# Which sources route through the reasoning expert -- also doubles as the
# ground-truth "correct expert" label for the selection loss (see module
# docstring).
REASONING_SOURCES = {"logi_glue", "numinamath", "gsm8k", "docvqa", "rendered_logic", "rendered_math", "geoqa", "chartqa"}
NO_REASONING_SOURCES = {"truthfulqa", "commonsenseqa", "ai2d", "scienceqa"}

# --------------------------------------------------------------------------- #
# Phases (see the module docstring)
# --------------------------------------------------------------------------- #
TEXT_SOURCES = ["logi_glue", "numinamath", "gsm8k", "truthfulqa", "commonsenseqa"]
OCR_SOURCES = ["docvqa", "rendered_logic", "rendered_math"]
IMAGE_SOURCES = ["geoqa", "ai2d", "scienceqa", "chartqa"]
# Which encoder a source's image goes through (sources not listed here have no image).
OCR_IMAGE_SOURCES = set(OCR_SOURCES)

PHASES = {
    "trm_text": {"sources": TEXT_SOURCES, "data_phase": "trm_text", "vae": False, "predecessor": None,
                 "stages": ("traj_gen", "tune", "train"), "replay": ()},
    "trm_ocr": {"sources": OCR_SOURCES, "data_phase": "trm_ocr", "vae": False, "predecessor": "trm_text",
                "stages": ("traj_gen", "train"), "replay": ("trm_text",)},
    # vae_text trains on the same rows as trm_text (same data folder), with a replay of OCR rows.
    "vae_text": {"sources": TEXT_SOURCES, "data_phase": "trm_text", "vae": True, "predecessor": "trm_ocr",
                 "stages": ("train",), "replay": ("trm_ocr",)},
    "vae_image": {"sources": IMAGE_SOURCES, "data_phase": "vae_image", "vae": True, "predecessor": "vae_text",
                  "stages": ("traj_gen", "train"), "replay": ("trm_text", "trm_ocr")},
    # The small RL stage reuses the image phase's data (and replay).
    "rl": {"sources": IMAGE_SOURCES, "data_phase": "vae_image", "vae": True, "predecessor": "vae_image",
           "stages": ("train",), "replay": ("trm_text", "trm_ocr")},
}


def parse_phase(raw):
    phase = (raw or "trm_text").strip()
    if phase not in PHASES:
        raise ValueError(f"R2T_PHASE={raw!r}: expected one of {list(PHASES)}")
    return phase


def parse_selector(raw):
    sel = (raw or "learned").strip().lower()
    if sel not in ("learned", "fixed"):
        raise ValueError(f"R2T_SELECTOR={raw!r}: expected 'learned' or 'fixed'")
    return sel


# R2T_MIX=v2 (CHANGELOG_reasoning_to_text.md Round 7; unset = the original mixes above, unchanged): the user's mixes of 2026-11-10. The phases keep their names, order and
# weight prefixes; their sources, data folders (r2t_data.py: one dataset per modality, tiers base / extra) and progress files (`..._<phase>_v2.json`) change.
MIX = r2t_data.parse_mix(os.environ.get("R2T_MIX"))
# R2T_MIX=v3 (CHANGELOG_reasoning_to_text.md Round 10): the v2 data layer with the phases trm_text, trmvae_text (the two matched text arms), ocr_reason, rl_text, image_reason, rl_image.
# R2T_ARCH=trm|trmvae names the architecture the phases after the arms continue from (the user's pick after comparing the arms).
ARCH = r2t_data.parse_arch(os.environ.get("R2T_ARCH"))
MIX_TAG = r2t_data.data_layer(MIX) if MIX else None        # the name data folders, markers and progress files carry (v3 shares v2's)
RL_TEXT_FROM = r2t_data.parse_rl_text_from(os.environ.get("R2T_RL_TEXT_FROM"))        # Round 17: "arm" = the text-only RL phase continues from the text arm and needs no OCR
if MIX:
    PHASES = r2t_data.reasoning_phases(MIX, ARCH, RL_TEXT_FROM if RL_TEXT_FROM == "arm" else None)
# the sources of the v2 mixes are classified here too (a source in neither set raises at compile time in the original path; the v2 path classifies by these sets)
REASONING_SOURCES |= r2t_data.REASONING_V2
NO_REASONING_SOURCES |= r2t_data.NO_REASONING_V2
OCR_IMAGE_SOURCES |= r2t_data.OCR_IMAGE_SOURCES_V2
IMAGE_SOURCE_NAMES = set(IMAGE_SOURCES) | set(r2t_data.IMAGE_SOURCES_V2)

PHASE = parse_phase(os.environ.get("R2T_PHASE"))
PHASE_CFG = PHASES[PHASE]
SELECTOR = parse_selector(os.environ.get("R2T_SELECTOR"))
REPLAY_FRACTION = float(os.environ.get("R2T_REPLAY", "0.25"))
INIT_PREFIX = os.environ.get("R2T_INIT_PREFIX") or None
COLD_START = os.environ.get("R2T_COLD_START", "0") == "1"


# Recursion v2 (CHANGELOG_reasoning_to_text.md Round 12). The settings of the phase trm2_text, parsed whatever the phase is so that eval_reasoning_text.py and analyze_reasoning_module.py
# can switch a model to them: R2T_TRM_DEPTH = the depths one training call draws from, "lo-hi" (default 2-6); R2T_TRM_EVAL_DEPTH = the depth of validation and evaluation (default 4, the
# step budget of the first arm); R2T_TRM_DEEP_SUP = the weight of the deep-supervision term (default 0.5; 0 turns it off). Nothing changes for any other phase.
def _parse_depth_range(raw):
    text = (raw or "2-6").strip()
    try:
        lo, hi = (int(x) for x in (text.split("-") if "-" in text else (text, text)))
    except ValueError:
        raise ValueError(f"R2T_TRM_DEPTH={raw!r}: expected 'lo-hi' or a single integer, e.g. 2-6")
    if not 1 <= lo <= hi:
        raise ValueError(f"R2T_TRM_DEPTH={raw!r}: expected 1 <= lo <= hi")
    return lo, hi


TRM_DEPTH = _parse_depth_range(os.environ.get("R2T_TRM_DEPTH"))
TRM_EVAL_DEPTH = int(os.environ.get("R2T_TRM_EVAL_DEPTH") or 4)
if TRM_EVAL_DEPTH < 1:
    raise ValueError(f"R2T_TRM_EVAL_DEPTH={TRM_EVAL_DEPTH}: expected at least 1")
DEEP_SUP_COEF = float(os.environ.get("R2T_TRM_DEEP_SUP") or 0.5)
if DEEP_SUP_COEF < 0:
    raise ValueError(f"R2T_TRM_DEEP_SUP={DEEP_SUP_COEF}: expected 0 or more")


# The depth-trained arms by the name the evaluation scripts use (Round 15): trm2 = fixed-depth recursion; trm3 = the same plus the question's tokens as context for the block; trm3p = that
# with one step only (the ablation: the tokens without recursion). `depth`: None = the variables above, else (train range, evaluation depth).
ARM_SETTINGS = {"trm2": {"context": False, "depth": None}, "trm3": {"context": True, "depth": None}, "trm3p": {"context": True, "depth": ((1, 1), 1)},
                "cot": {"context": True, "depth": "cot", "guide": True},
                "cot_rl": {"context": True, "depth": "cot", "guide": True}}          # the same block after the text-only RL stage (weights reasoning_rl_text_*)


# The readable, steerable chain of thought (phase cot_text, arm "cot"; Logs/REASONING_COT_DESIGN.md). K = R2T_COT_STEPS steps: the decoder reads steps 1..K-1 as short thoughts (the
# headline of a chunk of the worked solution, at most R2T_COT_THOUGHT_TOKENS tokens) and step K as the answer; R2T_COT_THOUGHT_COEF weighs the thought loss; on R2T_COT_GUIDE_PROB of the
# rows some thought steps are guided by their own headline; on R2T_COT_COUNTER_PROB of the rows a second pass guides one step with ANOTHER row's headline and trains it to say that one
# (a row's own headline can be written from the question alone, so only the second pass makes the block depend on a guide); R2T_COT_RL_COEF weighs the supervised readout batches inside RL.
def _cot_number(name, default, cast, ok, expected):
    raw = os.environ.get(name)
    try:
        value = cast(raw) if raw not in (None, "") else default
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected {expected}")
    if not ok(value):
        raise ValueError(f"{name}={raw!r}: expected {expected}")
    return value


COT_STEPS = _cot_number("R2T_COT_STEPS", 4, int, lambda v: v >= 2, "an integer of at least 2 (thought steps plus the answer step)")
COT_THOUGHT_TOKENS = _cot_number("R2T_COT_THOUGHT_TOKENS", 48, int, lambda v: v >= 8, "an integer of at least 8")
COT_THOUGHT_COEF = _cot_number("R2T_COT_THOUGHT_COEF", 1.0, float, lambda v: v >= 0, "a number, 0 or more")
COT_GUIDE_PROB = _cot_number("R2T_COT_GUIDE_PROB", 0.5, float, lambda v: 0 <= v <= 1, "a probability between 0 and 1")
COT_COUNTER_PROB = _cot_number("R2T_COT_COUNTER_PROB", 0.5, float, lambda v: 0 <= v <= 1, "a probability between 0 and 1")
COT_RL_COEF = _cot_number("R2T_COT_RL_COEF", 1.0, float, lambda v: v >= 0, "a number, 0 or more")


def cot_depth():
    return (COT_STEPS, COT_STEPS), COT_STEPS


def apply_recursion(reasoning_expert, on, context=False, depth=None, guide=False):
    """on=True: the fixed-depth recursion of the trm2/trm3 arms (depths and evaluation depth from the variables above, or `depth` = (train range, evaluation depth)); on=False: the original ACT
    loop. `context`: the block also reads the question's token-level features (the routed state carries them as `context_tokens`, see encode_to_state). A model holds one arm's weights at
    a time, so the evaluation scripts call this with every arm they load."""
    if depth == "cot":
        depth = cot_depth()
    if on:
        reasoning_expert.configure_recursion(*(depth if depth else (TRM_DEPTH, TRM_EVAL_DEPTH)))
    else:
        reasoning_expert.disable_recursion()
    if on and context:
        reasoning_expert.configure_context(require=True)
    else:
        reasoning_expert.disable_context()
    if on and guide:
        reasoning_expert.configure_guidance()
    else:
        reasoning_expert.disable_guidance()


def apply_arm(reasoning_expert, arm):
    """The settings of an evaluation arm by name (cb, dec, trm and trmvae keep the original ACT loop and no context)."""
    cfg = ARM_SETTINGS.get(arm)
    apply_recursion(reasoning_expert, cfg is not None, bool(cfg and cfg["context"]), cfg["depth"] if cfg else None, bool(cfg and cfg.get("guide")))


def phase_prefix(phase):
    """Weight-file prefix of a phase: reasoning_trm_text, reasoning_trm_ocr, reasoning_vae_text, reasoning_vae_image, reasoning_rl."""
    return "reasoning_rl" if phase == "rl" else f"reasoning_{phase}"       # v3: reasoning_rl_text and reasoning_rl_image (two RL runs must not share files)


def phase_data_dir(phase):
    return os.path.join(DATA_DIR, PHASES[phase]["data_phase"])


def phase_progress_path(phase):
    return os.path.join(STATE_DIR, f"reasoning_to_text_progress_{phase}{'_' + MIX_TAG if MIX else ''}.json")


STAGE_PREFIX = phase_prefix(PHASE)
OCR_ENCODER_COMPONENT = os.environ.get("R2T_OCR_ENCODER_COMPONENT") or "ocr_read_encoder"     # the repaired encoder (CHANGELOG_ocr_to_text.md Round 11); `ocr_encoder` = the first one
ALIGNED_PREFIX = os.environ.get("R2T_ALIGNED_PREFIX") or None       # the OCR stage's weights (OCR2T_STAGE_PREFIX) that ocr_reason combines with the reasoning expert of its predecessor
GUIDED_VAE_IMPLEMENTED = True                  # the guided prior of arm B (CHANGELOG_reasoning_to_text.md Round 10)
RL_PHASES = ("rl", "rl_text", "rl_image")
IS_RL = PHASE in RL_PHASES
PROGRESS_PATH = phase_progress_path(PHASE)
COMPILED_DIR = os.path.join(phase_data_dir(PHASE), "compiled")
TRAIN_DIR = os.path.join(phase_data_dir(PHASE), "train")
VAL_DIR = os.path.join(phase_data_dir(PHASE), "val")
if MIX:                                    # not folders: load_rows reads "v2:<phase>:<split>" and asks r2t_data for that phase's rows
    TRAIN_DIR, VAL_DIR = f"v2:{PHASE}:train", f"v2:{PHASE}:val"
# Resumable JSONL sidecar for Qwen-generated trajectories, keyed by row_id (per data folder, so vae_text shares trm_text's).
TRAJECTORY_JSONL = os.path.join(phase_data_dir(PHASE), "trajectories.jsonl")


def phase_modalities(phase):
    """The encoders a phase needs: 'text' always, 'ocr' when it has OCR rows or replays them, 'vision' for image rows."""
    cfg = PHASES[phase]
    sources = set(cfg["sources"])
    for r in cfg["replay"]:
        sources |= set(PHASES[r]["sources"])
    mods = {"text"}
    if sources & OCR_IMAGE_SOURCES:
        mods.add("ocr")
    if sources & IMAGE_SOURCE_NAMES:
        mods.add("vision")
    return mods


def is_control():
    """True in the decoder-only control phase (dec_text): the same training as the arms, with the reasoning expert never called."""
    return PHASE_CFG.get("reasoning") is False


def row_needs_reasoning(row):
    """Whether a row goes through the reasoning expert. The fixed selector (educational agent) sends every row through it; the control phase sends none."""
    if is_control():
        return False
    return True if SELECTOR == "fixed" else row["source"] in REASONING_SOURCES


# =========================================================================== #
# Hyperparameters
# =========================================================================== #
HYPERPARAMS = {
    "global": {
        "d_model": 1024,
        "seed": 42,
        "max_input_len": 96,
        # Word caps per source that replace max_input_len (96 cut the statement, question and options off long logic prompts, see
        # CHANGELOG_text_to_text.md Round 22). Rendered pages carry their long text in the image, so their question stays short.
        "max_input_len_overrides": {"logi_glue": 384, "numinamath": 256, "gsm8k": 192, "rendered_logic": 96, "rendered_math": 96},
        "doc_image_size": 896,       # OCR page size (enc_pre.py's OCR pretraining size, as in ocr_to_text.py)
        "max_target_len": 32,
        # Token cap when encoding a Qwen-generated reasoning-chain string
        # through the frozen text encoder for the SRL imitation loss --
        # separate from max_target_len since chains are much longer than a
        # final answer.
        "max_trajectory_len": 256,
        # Token cap of a worked solution used as a DECODER target (reward.trajectory_decoder_coef > 0; Round 5). A longer solution is skipped, never cut.
        "max_trajectory_target_len": 384,
        "image_size": 224,           # for geoqa (see image_to_text.py's identical reasoning)
        "val_fraction": 0.05,
        "tune_train_subset": 2000,
        "tune_val_subset": 400,
        "checkpoint_every_batches": 1,
        "eval_every_batches": 300,
        "half_precision_encoder": True,
    },

    "reward": {
        "task_loss_coef": 1.0,
        "length_penalty_coef": 0.01,
        "ponder_cost_coef": 0.01,          # text_output's own ponder cost, same as the other 3 scripts
        "reasoning_ponder_coef": 0.02,     # reasoning expert's ACT ponder cost -- "number of iterations"
        "expert_call_coef": 0.01,          # flat cost for invoking the reasoning expert -- "requiring experts called"
        "kl_coef": 0.01,                   # VAE KL term; always 0 contribution when expert.vae is None
        # LARGER than the other three *_to_text.py scripts (0.02-0.05) --
        # requested explicitly for this stage: reasoning/math/logic answers
        # carry real uncertainty, unlike the short/low-ambiguity answers the
        # other stages calibrate confidence against.
        "brier_coef": 0.15,
        "selection_coef": 0.3,             # expert-selection contrastive (cross-entropy) loss weight
        "self_correct_coef": 0.2,
        "self_correct_prob": 0.15,
        "trajectory_coef": 0.5,            # SRL imitation loss weight
        # "Error checking for plain text is a straightforward comparison
        # with ROUGE-L" -- gates whether a Qwen trajectory is trusted for
        # imitation at all; a low-ROUGE trajectory (Qwen got the final
        # answer wrong) is skipped rather than actively taught.
        "trajectory_quality_threshold": 0.3,

        # ---- Degenerate-output penalties (see compute_task_loss) --------- #
        # See text_to_text.py's identical addition: discovered via
        # evaluate_rewards' sample logging that free-run greedy generation
        # can collapse to either an empty answer (immediate EOS) or a
        # single token repeated until the length cap, both scoring 0
        # reward regardless of how good val_loss looks. Both terms are
        # computed from the same teacher-forced logits already available.
        "blank_answer_penalty_coef": 0.3,
        "repetition_penalty_coef": 0.3,

        # ---- Supervised/RL loss schedule (TRM + VAE stages only; the -- #
        # ---- reasoning_rl stage stays pure REINFORCE, unchanged) -------- #
        # Every training row already gets the full supervised composite
        # above (task CE, selection, ponder, KL, trajectory-imitation,
        # self-correct); this schedule *additionally* blends in a small,
        # single-sample REINFORCE term (see reasoning_rl_term) reusing the
        # same sampled-generation + compute_reward_metric machinery
        # reasoning_rl's own stage uses, so both objectives train the
        # model simultaneously instead of in disjoint stages. The relative
        # weight of each linearly interpolates by training progress
        # (global_step / total_steps, the same progress fraction the LR
        # scheduler already uses): supervised dominates early -- grounding
        # the model in valid, well-formed outputs before it can usefully
        # explore -- and RL's share grows across training so the model
        # isn't purely supervised-constrained by the end ("stifling
        # growth"/creativity, per explicit task requirement). Ramping
        # continuously rather than hard-switching between stages is
        # deliberate: introducing a strong RL signal abruptly, with no
        # supervised grounding at all, is exactly what risks the gradient
        # collapse this was designed to avoid. Tune these 5 directly --
        # they're intentionally plain constants here rather than part of
        # HYPERPARAMS["search_space"]/Optuna's tuned trials, matching every
        # other loss-composition coefficient above (only the *training
        # regime* knobs -- batch size/LR/weight decay/warmup/label
        # smoothing -- are Optuna-tuned; loss *composition* is hand-set).
        # Optuna's short tune-stage probe (tune_budget_batches, far fewer
        # steps than a real epoch) still calibrates correctly against this
        # schedule without needing its own change: it necessarily samples
        # only the early, supervised-heavy part of the schedule, which is
        # exactly the LR-sensitive regime that matters most for picking a
        # stable learning rate (see text_to_text.py's LR-instability
        # postmortem this session for why that regime specifically is the
        # one to calibrate against).
        "supervised_coef_start": 1.0,
        "supervised_coef_end": 0.3,
        "rl_coef_start": 0.0,
        "rl_coef_end": 1.0,
        "rl_baseline_momentum": 0.9,        # same smoothing as reasoning_rl's own baseline

        # Anti-collapse regularizer on combine/router's raw pooled output (see
        # koleo_loss and train()'s call site) -- ported from text_to_text.py
        # after an extended investigation there found the "always True"
        # free-run collapse traced back to state's pooled representation
        # collapsing toward a near-identical direction during real training,
        # regardless of any decoder-side mechanism tried (nine variants,
        # including masking, self-attention blocking, cosine attention, a
        # boosted cross-attention LR, and a direct injection -- none worked).
        # koleo_loss, applied directly to state, was the one thing that fixed
        # it, verified over thousands of real training rows. Same architecture
        # (EncCombine.py's EncodingCombination + Logic.py's RoutingLogic) is
        # shared by every *_to_text.py script, so the same risk applies here.
        "koleo_coef": 1.0,

        # Round 5 (0 = off, the old behaviour): the text decoder also writes the worked solution of a row from its reasoning-refined state
        # (teacher-forced cross-entropy over the whole trajectory), so that the decoder keeps the long-form writing it learned in text_to_text.py
        # and the reasoning module can have it transcribe a train of thought. Added outside the supervised/RL schedule. _prob is the share of the
        # eligible rows that get the term at a step (cost control: a trajectory is up to 384 tokens, an answer about 8).
        "trajectory_decoder_coef": 0.0,
        "trajectory_decoder_prob": 1.0,
    },

    # Bumped from 3: each training row now does an extra sampled-generation
    # forward pass (for the RL term above) alongside the existing
    # teacher-forced one, and the schedule above needs enough total steps
    # for its late-training, RL-dominant regime to actually get meaningful
    # exposure rather than being cut off just as it ramps up.
    "epochs": 5,
    # One tune stage covers both the TRM and VAE training stages -- see
    # module docstring for why (VAE is a light bolt-on, not an independent
    # architecture needing its own search).
    "tune_trials": 12,
    "tune_budget_batches": 250,
    # "Near frozen" LR multiplier applied to the TRM/ACT/BAR/MemoryLookback
    # params specifically during the VAE stage (the VAE's own params train
    # at the full tuned learning_rate) -- see reasoning_train's optimizer
    # param groups.
    "vae_lr_scale": 0.01,
    # Round 5: learning-rate scale of the text_output decoder alone (all phases but rl). 1.0 = one parameter group, exactly as before. text_to_text.py
    # trained the decoder at 0.3 x through T2T_DECODER_LR_SCALE of the stage-0 winner; this script applied no such scale.
    "decoder_lr_scale": 1.0,

    "rl": {
        # "A small stage of RL" per the task spec -- a lightweight, standard
        # single-sample REINFORCE with a moving-average baseline, not
        # PPO/GAE or any heavier RL infrastructure, proportionate to "small".
        "iters": 1500,
        "batch_size": 8,
        "learning_rate": 5e-6,
        "baseline_momentum": 0.9,
        # Same anti-collapse regularizer as HYPERPARAMS["reward"]["koleo_coef"]
        # (see koleo_loss) -- own entry here since reasoning_rl reads from this
        # dict, not HYPERPARAMS["reward"]. reasoning_rl still trains
        # combine/router (loaded/saved as reasoning_rl_combine/
        # reasoning_rl_router), so the same collapse risk applies.
        "koleo_coef": 1.0,
    },

    "defaults": {
        "batch_size": 8,
        "learning_rate": 2e-4,
        "weight_decay": 1e-2,
        "warmup_steps": 200,
        "lr_min_scale": 0.1,
        "label_smoothing": 0.0,
    },
    "search_space": {
        "batch_size": [4, 8, 16],
        "learning_rate": (5e-5, 1e-3),
        "weight_decay": (1e-5, 1e-1),
        "warmup_steps": [0, 100, 300],
        "label_smoothing": [0.0, 0.1],
    },

    "data": {
        # None = use the entire available split for every source, per the task spec (entire datasets, interleaved) -- except
        # NuminaMath-CoT, which is about 860k rows (98% of the old mix): a seeded reservoir sample of this many rows with a
        # \\boxed{} answer is used instead (None = all of them).
        "logi_glue_cap": None,
        "numinamath_cap": 100000,
        "gsm8k_cap": None,
        "docvqa_cap": 5000,           # trajectories for document pages are expensive; DocVQA is the extractive baseline
        "rendered_cap": 5000,         # per rendered source (rendered_logic, rendered_math)
        "geoqa_cap": None,
        "ai2d_cap": None,
        "scienceqa_cap": None,
        "chartqa_cap": None,
        "truthfulqa_cap": None,
        "commonsenseqa_cap": None,
    },

    "trajectory": {
        "qwen_model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "max_new_tokens": 512,
        # At most this many trajectories are generated per traj_gen run (the stage is resumable, so rerun to continue); rows
        # that already carry a trajectory (NuminaMath, GSM8K: the dataset's own solution) are never sent to Qwen.
        "max_rows": 20000,
    },
}

STAGES = list(PHASE_CFG["stages"])      # of the selected phase (R2T_PHASE)
# caps of the v2 sources (data.<name>_cap through R2T_OVERRIDES, like the original ones); the keys exist in every mix so an override never fails on the name
for _k, _v in r2t_data.DEFAULT_CAPS.items():
    HYPERPARAMS["data"].setdefault(_k, _v)


# --------------------------------------------------------------------------- #
# R2T_OVERRIDES: a JSON dict of dotted keys replacing hyperparameters without editing this file (same idea as text_to_text.py's
# T2T_OVERRIDES). 'data.numinamath_cap', 'epochs', 'reward.brier_coef', 'global.eval_every_batches', 'rl.iters', 'trajectory.max_rows',
# 'tune_trials', ... walk HYPERPARAMS and replace the value (cast to its type); 'hp.batch_size', 'hp.learning_rate', ... set the training
# hyperparameters that otherwise come from the tuned file or the defaults. An unknown key raises, so a typo cannot silently do nothing.
# --------------------------------------------------------------------------- #
_HP_OVERRIDES = {}


def _coerce_like(existing, value, key):
    if isinstance(existing, dict):
        raise ValueError(f"R2T_OVERRIDES[{key!r}] names a whole section; override its values with dotted keys such as '{key}.<name>'")
    if existing is None:
        return value
    if isinstance(existing, bool):
        if not isinstance(value, bool):
            raise ValueError(f"R2T_OVERRIDES[{key!r}]: expected a bool, got {value!r}")
        return value
    if isinstance(existing, int):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
            raise ValueError(f"R2T_OVERRIDES[{key!r}]: expected an integer, got {value!r}")
        return int(value)
    if isinstance(existing, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"R2T_OVERRIDES[{key!r}]: expected a number, got {value!r}")
        return float(value)
    if isinstance(existing, tuple):
        return tuple(value)
    return value


def apply_overrides(raw, target=None):
    """Apply a JSON dict of dotted-key overrides to HYPERPARAMS (or `target`); 'hp.*' keys are returned for load_best_hparams."""
    target = HYPERPARAMS if target is None else target
    hp_overrides = {}
    if not raw:
        return hp_overrides
    spec = json.loads(raw) if isinstance(raw, str) else dict(raw)
    for key, value in spec.items():
        parts = key.split(".")
        if parts[0] == "hp":
            if len(parts) != 2 or parts[1] not in target["defaults"]:
                raise KeyError(f"R2T_OVERRIDES: unknown training hyperparameter {key!r}; known: {sorted('hp.' + k for k in target['defaults'])}")
            hp_overrides[parts[1]] = _coerce_like(target["defaults"][parts[1]], value, key)
            continue
        node = target
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"R2T_OVERRIDES: unknown key {key!r} (no {part!r}); top-level keys: {sorted(target)}")
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f"R2T_OVERRIDES: unknown key {key!r}; available here: {sorted(node) if isinstance(node, dict) else 'none'}")
        node[parts[-1]] = _coerce_like(node[parts[-1]], value, key)
    return hp_overrides


_HP_OVERRIDES = apply_overrides(os.environ.get("R2T_OVERRIDES", ""))


# --------------------------------------------------------------------------- #
# Text replay (R2T_TEXT_REPLAY*, Round 5): rows of a text_to_text dataset mixed into every epoch of a phase so that the decoder keeps the long-form
# writing it learned there. Off by default.
# --------------------------------------------------------------------------- #
T2T_DATA_DIR = os.environ.get("R2T_T2T_DATA_DIR", os.path.join(SCRATCH_DIR, "text_to_text_data"))
TEXT_REPLAY_TAG = os.environ.get("R2T_TEXT_REPLAY_TAG", "long")
TEXT_REPLAY_PREFIX = "t2t_"          # replayed rows are named t2t_<source>: this script has its own sources called logi_glue and gsm8k
TEXT_REPLAY_POOL = int(os.environ.get("R2T_TEXT_REPLAY_POOL", str(t2t_replay.DEFAULT_POOL_CAP)))


def parse_text_replay(raw_fraction, raw_sources, meta):
    """None when off, else {"fraction": f, "sources": [names]}; a bad value raises (a typo must not silently turn the mix off)."""
    if raw_fraction is None or not str(raw_fraction).strip():
        return None
    try:
        fraction = float(raw_fraction)
    except ValueError:
        raise ValueError(f"R2T_TEXT_REPLAY must be a number such as 0.25, got {raw_fraction!r}") from None
    if fraction == 0:
        return None
    if not 0 < fraction <= 2:
        raise ValueError(f"R2T_TEXT_REPLAY must be between 0 and 2 (text rows per row of the phase), got {raw_fraction!r}")
    return {"fraction": fraction, "sources": t2t_replay.parse_sources("R2T_TEXT_REPLAY_SOURCES", raw_sources, meta, default=t2t_replay.default_sources_text(meta))}


TEXT_REPLAY_META = t2t_replay.meta_for(T2T_DATA_DIR, TEXT_REPLAY_TAG)
TEXT_REPLAY = parse_text_replay(os.environ.get("R2T_TEXT_REPLAY"), os.environ.get("R2T_TEXT_REPLAY_SOURCES"), TEXT_REPLAY_META)


# --------------------------------------------------------------------------- #
# The text layer (text_escape.py; Round 5): the character space this phase trains in follows the weights it starts from
# --------------------------------------------------------------------------- #
_LAYER = {}


def own_weights_exist():
    return bool(find_weights(f"{STAGE_PREFIX}_expert_registry", "best") or find_weights(f"{STAGE_PREFIX}_expert_registry", "latest"))


def start_weights():
    """(prefix, label) of the weights this phase starts from: its own when it has some (a resume), else its predecessor phase's, else R2T_INIT_PREFIX
    (the first phase), else (None, 'a fresh start')."""
    if own_weights_exist():
        return STAGE_PREFIX, f"this phase's own {STAGE_PREFIX}_* weights"
    pred = PHASE_CFG["predecessor"]
    if pred is not None:
        return phase_prefix(pred), f"phase {pred}'s {phase_prefix(pred)}_* weights"
    if INIT_PREFIX:
        return INIT_PREFIX, f"{INIT_PREFIX}_* (R2T_INIT_PREFIX)"
    return None, "a fresh start"


def text_layer():
    """None (the layer is off) or {'version': 'v1', 'digits': bool}. R2T_TEXT_ESCAPE unset follows the marker beside the starting weights
    (<prefix>_text_escape.json, written by text_to_text.py, ocr_to_text.py and this script); an explicit value that contradicts them raises."""
    if "layer" not in _LAYER:
        prefix, label = start_weights()
        _LAYER["layer"] = text_escape.resolve_layer("R2T_TEXT_ESCAPE", os.environ.get("R2T_TEXT_ESCAPE"), os.environ.get("R2T_TEXT_ESCAPE_DIGITS"),
                                                    text_escape.read_marker(WEIGHTS_DIR, prefix), label)
    return _LAYER["layer"]


def reset_text_layer():
    _LAYER.clear()


def display_text(text):
    """Text as a person should read it (the layer undone when it is on); only for logs."""
    return text_escape.unescape(text) if (text and text_layer()) else text


def rows_to_layer(rows):
    """The compiled datasets are stored as they were built, in plain text (they hold images and take hours to rebuild); with the layer on, the
    questions, answers and aliases are written in its character space as the rows are loaded. Trajectories are long and are converted where they are
    used (row_trajectory), not here. Shallow copies: images are shared. Off: the rows are returned unchanged."""
    layer = text_layer()
    if not layer:
        return rows
    out = []
    for r in rows:
        r = dict(r)
        r["input"] = text_escape.convert(r["input"], None, layer)
        r["target"] = text_escape.convert(r["target"], None, layer)
        r["aux"] = text_escape.convert_aliases(r.get("aux", ""), None, layer)
        out.append(r)
    return out


def text_replay_row(r):
    """A t2t_replay row with the fields this script's rows carry (no image, no trajectory) and the flag the training loop looks at."""
    return {**r, "row_id": None, "trajectory": "", "traj_answer": "", "text_replay": True}


def row_trajectory(row):
    """(worked solution, its final answer) of a row, in the phase's character space."""
    text, answer = row.get("trajectory") or "", row.get("traj_answer") or ""
    layer = text_layer()
    if not layer:
        return text, answer
    return text_escape.convert(text, None, layer), text_escape.convert(answer, None, layer)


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
            project="reasoning_to_text", name=stage, reinit=True, config=HYPERPARAMS,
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
def load_progress():
    if os.path.isfile(PROGRESS_PATH):
        with open(PROGRESS_PATH) as f:
            return json.load(f)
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
# Greppable weight naming + lookup (shared weights/ directory -- identical
# scheme to every other script in this project, see any of their module
# docstrings for the full rationale).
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
_VALLOSS_RE = re.compile(r"valLoss(\d+\.\d+)")


def _is_epoch_complete(path):
    return bool(_COMPLETE_RE.search(os.path.basename(path)))


def _epoch_batch(path):
    name = os.path.basename(path)
    m_epoch = _EPOCH_RE.search(name)
    epoch = int(m_epoch.group(1)) if m_epoch else -1
    if _is_epoch_complete(path):
        return (epoch, float("inf"))
    m_batch = _BATCH_RE.search(name)
    batch = int(m_batch.group(1)) if m_batch else -1
    return (epoch, batch)


def _valloss(path):
    m = _VALLOSS_RE.search(os.path.basename(path))
    return float(m.group(1)) if m else float("inf")


def find_weights(component, tag):
    files = glob.glob(os.path.join(WEIGHTS_DIR, f"{component}_{tag}_epoch_*.pt"))
    if not files:
        return None
    key = _valloss if tag == "best" else _epoch_batch
    return min(files, key=key) if tag == "best" else max(files, key=key)


def _is_schema_mismatch(e):
    """A checkpoint whose parameters differ from the current architecture (a flag such as the FFN gate, extra decoder layers or the
    VAE changes the set of keys). Normal and recoverable: never a reason to delete the file."""
    msg = str(e)
    return ("Missing key(s) in state_dict" in msg or "Unexpected key(s) in state_dict" in msg
            or "Expert name/order mismatch" in msg)


def _looks_corrupt(e):
    """True only for a file that is really unreadable (a truncated or damaged write). Anything else, including an error nobody
    anticipated, is raised and the file is kept: before Round 1 of CHANGELOG_reasoning_to_text.md this script deleted a weight
    file on ANY load error, which would have destroyed a text_to_text checkpoint over a schema mismatch."""
    msg = str(e)
    if "Weights only load failed" in msg or "Unsupported global" in msg:
        return False        # a valid file that the safe unpickler refuses (newer torch): not damage
    if isinstance(e, (EOFError, IndexError, pickle.UnpicklingError, zipfile.BadZipFile)):
        return True         # IndexError: torch.load on a truncated or garbage pickle stream ("pop from empty list")
    return any(m in msg for m in ("PytorchStreamReader", "not a zip archive", "unexpected EOF", "Unexpected end of",
                                  "invalid load key", "failed finding central directory"))


def _load_tolerant(module, path, device):
    """module.load_weights(path), and on a pure schema mismatch a retry with strict=False (matching keys load, new parameters keep
    their fresh initialisation). Returns whatever load_weights returns."""
    try:
        return module.load_weights(path, map_location=device)
    except Exception as e:
        if not _is_schema_mismatch(e):
            raise
        print(f"[reasoning] {os.path.basename(path)}'s schema does not match the current architecture ({str(e)[:160]}); "
              f"retrying with strict=False instead of treating this as corruption")
        return module.load_weights(path, map_location=device, strict=False)


def _load_weights_with_fallback(module, component, device):
    """Try 'latest' then 'best' for this component, loading into ``module`` via its own ``load_weights`` (a schema mismatch is
    loaded with strict=False, see _load_tolerant). Only a file that is really corrupt (_looks_corrupt) is deleted, and the next
    tag is tried; any other error is raised with the file kept. Returns (path, load_weights' return value), or (None, None) if
    no tag exists -- for ExpertRegistry that return value is the embedded ``extra`` training-state payload (see
    ExpertRegistry.store_weights), None for everything else."""
    for tag in ("latest", "best"):
        path = find_weights(component, tag)
        if not path:
            continue
        try:
            return path, _load_tolerant(module, path, device)
        except Exception as e:
            if not _looks_corrupt(e):
                raise
            print(f"[resume] {os.path.basename(path)} is unreadable ({e}); "
                  f"deleting it and trying an older checkpoint")
            try:
                os.remove(path)
            except OSError:
                pass
    return None, None


def _peek_extra(component, device):
    """Read-only peek at whether this component's checkpoint carries an
    embedded training-state payload, without applying anything to a module.
    Used only to decide *how* to load a stage (e.g. whether a VAE needs
    attaching first, for a VAE-shaped checkpoint) before the real,
    module-applying load via _load_weights_with_fallback happens -- calling
    that eagerly here would apply state into a not-yet-VAE-attached
    reasoning expert and fail on a genuine VAE-stage resume."""
    for tag in ("latest", "best"):
        path = find_weights(component, tag)
        if not path:
            continue
        try:
            return path, torch.load(path, map_location=device).get("extra")
        except Exception:
            continue
    return None, None


def _prune_other_tagged_files(component, tag, keep_path):
    """See enc_pre.py / text_to_text.py / ocr_to_text.py / image_to_text.py
    for the full rationale (identical): refuses to delete a file
    representing *more* progress than keep_path, loudly warning instead of
    silently destroying it, since that's exactly the failure mode a missed
    resume (stale filesystem view, two jobs on the same stage) can trigger."""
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
    component with its embedded training-state payload removed -- called
    once a stage has genuinely finished, since the optimizer/RNG/counters
    are meaningless past that point but the weights themselves are the
    permanent, reusable artifact and must stay (unlike the old wrapper
    file, which was simply deleted outright). See text_to_text.py's
    identical helper for the full rationale."""
    for tag in ("latest", "best"):
        f = find_weights(component, tag)
        if not f:
            continue
        checkpoint = torch.load(f, map_location="cpu")
        if "extra" not in checkpoint:
            continue
        del checkpoint["extra"]
        _atomic_torch_save(checkpoint, f)


def _atomic_torch_save(obj, path, retries=3, backoff_seconds=5.0):
    """See any other script's identical function for the traceback that
    motivated this."""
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


# R2T_CKPT_MAX_FAILS=n (default 0 = off, as before) and R2T_CKPT_PREFLIGHT_GB=g (default 0 = off): the checkpoint guards of text_to_text.py
# (CHANGELOG_text_to_text.md Round 31) for this stage. save_checkpoint swallows a save that fails after its own retries, so a full disk or an
# exhausted quota is survived silently: the f1 run of text_to_text trained 12 epochs over 18 hours and kept nothing after its first checkpoint.
# With n > 0 the n-th CONSECUTIVE failed save raises; with g > 0, rank 0 writes and deletes g GB in the weights folder before training so a
# folder that cannot hold a checkpoint stops the job in its first minute (statvfs does not show a GPFS quota; real bytes do). Independent of both,
# a stage whose LAST save failed is not completed: its files on disk are older than the end of training.
def _parse_nonneg_number(name, raw, integer=False):
    raw = (raw or "").strip()
    if not raw:
        return 0
    kind = "integer" if integer else "number"
    try:
        val = int(raw) if integer else float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative {kind}, got {raw!r}")
    if val < 0:
        raise ValueError(f"{name} must be a non-negative {kind}, got {raw!r}")
    return val


CKPT_MAX_FAILS = _parse_nonneg_number("R2T_CKPT_MAX_FAILS", os.environ.get("R2T_CKPT_MAX_FAILS"), integer=True)
CKPT_PREFLIGHT_GB = _parse_nonneg_number("R2T_CKPT_PREFLIGHT_GB", os.environ.get("R2T_CKPT_PREFLIGHT_GB"))
CKPT_STATE = {"consecutive": 0, "total": 0}       # this process's save_checkpoint calls: failures in a row since the last success, and in all


def checkpoint_space_preflight(directory, gigabytes, chunk_mb=256):
    """Write `gigabytes` GB of zeros into `directory` (fsynced, then deleted); a RuntimeError names the cause when the filesystem cannot take them."""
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
                           f"is stopped before it trains. Free space or quota (a checkpoint set is several GB and a save needs the old and the new one) "
                           f"and resubmit.") from e
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    print(f"[checkpoint] preflight: {gigabytes} GB written to and removed from {directory}: the weights folder can take a checkpoint")


def _checkpoint_failed(err, where):
    """Count one failed save; raises when the run of failures has reached R2T_CKPT_MAX_FAILS; otherwise returns the suffix of the log line."""
    CKPT_STATE["consecutive"] += 1
    CKPT_STATE["total"] += 1
    if CKPT_MAX_FAILS and CKPT_STATE["consecutive"] >= CKPT_MAX_FAILS:
        raise RuntimeError(f"[checkpoint] {CKPT_STATE['consecutive']} consecutive checkpoint saves failed (R2T_CKPT_MAX_FAILS={CKPT_MAX_FAILS}); the last "
                           f"at {where}: {err}. A full disk or an exhausted quota is the usual cause. The files on disk are from the last successful "
                           f"save; free the space and resubmit the same command to resume from them.") from err
    return f" ({CKPT_STATE['consecutive']} in a row; the job stops at {CKPT_MAX_FAILS})" if CKPT_MAX_FAILS else ""


def _checkpoint_ok():
    CKPT_STATE["consecutive"] = 0


def _require_last_checkpoint_saved():
    """Called at the end of a stage, before the training state is stripped and the stage is reported complete."""
    if CKPT_STATE["consecutive"] > 0:
        raise RuntimeError(f"the last {CKPT_STATE['consecutive']} checkpoint save(s) of this stage failed ({CKPT_STATE['total']} in all): the weights on disk are "
                           f"older than the end of training, so the stage is NOT marked complete. Free the space or quota and resubmit the same command.")


def save_checkpoint(prefix, model, optimizer, epoch, batch, global_step, best_val_loss,
                    val_loss=None, epoch_complete=False, rl_baseline=0.0):
    """Persist ``combine``/``router``/``expert_registry`` (the *whole*
    registry -- since ExpertRegistry.experts is an nn.ModuleDict, this
    already recursively includes the reasoning expert's own parameters, VAE
    included once attached) as standalone, directly-loadable files under
    the 'latest' tag, always, and also under 'best' when val_loss improves.
    There is no separate resumable-wrapper file: the optimizer state and
    epoch/batch/step counters are stored as an ``extra`` payload embedded
    in ``{prefix}_expert_registry``'s *'latest' tag only* (see
    ExpertRegistry.store_weights) -- 'best' always stays a clean, minimal
    weights-only file. Also persists two more standalone, permanently-
    reusable artifacts (mirroring how encoders/text_output get their own
    file in every other script) so a later script/stage can load just the
    trained reasoning core or just the text-output head without needing
    the whole registry: ``{prefix}_expert`` (reasoning_expert.store_weights)
    and ``{prefix}_text_output`` (text_output.store_weights) -- these two
    predate this refactor and already had their own store_weights/
    load_weights; nothing else changes about them here. Same for
    ``{prefix}_combine``/``{prefix}_router``, added specifically so the
    reasoning_rl stage can warm-start combine/router from the VAE stage's
    *finished* state instead of restarting them from scratch.

    Stage-prefixed (not a shared "reasoning_expert_registry" name across
    stages) deliberately: the TRM and VAE stages each restart their own
    epoch counter at 0, and _prune_other_tagged_files' resume-miss safety
    check compares (epoch, batch) to decide what's "more progress" -- a
    shared name across two independently-numbered stages would make that
    check misfire (an early VAE-stage checkpoint looking "less advanced"
    than the TRM stage's final one, even though the VAE stage is the one
    that should now be treated as current).

    A save that still fails after atomic_torch_save's own retries (a
    sustained GPFS write outage, not a transient blip) is logged and
    swallowed rather than raised: this is a rank-0-only periodic save, and
    letting it propagate kills the entire distributed job over what's
    recoverable by just trying again at the next checkpoint interval."""
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    training_state = {
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "batch": batch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "rng": torch.get_rng_state(),
        # Scheduled RL term's moving-average baseline (see
        # HYPERPARAMS["reward"]'s schedule comment / reasoning_rl_term) --
        # resumed so a resubmitted job doesn't lose its variance-reduction
        # warm-up every time.
        "rl_baseline": rl_baseline,
    }
    text_output = model.expert_registry.get_expert("text_output")
    reasoning_expert = model.expert_registry.get_expert("reasoning")

    tags = ["latest"]
    if val_loss is not None and val_loss <= best_val_loss:
        tags.append("best")

    try:
        for tag in tags:
            rp = weight_path(f"{prefix}_expert", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            tp = weight_path(f"{prefix}_text_output", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            cp = weight_path(f"{prefix}_combine", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            rtp = weight_path(f"{prefix}_router", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            erp = weight_path(f"{prefix}_expert_registry", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)

            reasoning_expert.store_weights(WEIGHTS_DIR, os.path.basename(rp))
            text_output.store_weights(WEIGHTS_DIR, os.path.basename(tp))
            model.combine.store_weights(WEIGHTS_DIR, os.path.basename(cp))
            model.router.store_weights(WEIGHTS_DIR, os.path.basename(rtp))
            model.expert_registry.store_weights(
                WEIGHTS_DIR, os.path.basename(erp),
                extra=training_state if tag == "latest" else None,
            )

            _prune_other_tagged_files(f"{prefix}_expert", tag, rp)
            _prune_other_tagged_files(f"{prefix}_text_output", tag, tp)
            _prune_other_tagged_files(f"{prefix}_combine", tag, cp)
            _prune_other_tagged_files(f"{prefix}_router", tag, rtp)
            _prune_other_tagged_files(f"{prefix}_expert_registry", tag, erp)
    except (RuntimeError, OSError) as e:
        suffix = _checkpoint_failed(e, f"epoch {epoch} batch {batch} step {global_step}")
        print(f"[checkpoint] save_checkpoint failed at epoch {epoch} batch {batch} "
              f"step {global_step} even after retries ({e}); skipping this "
              f"checkpoint and continuing training -- will try again at the "
              f"next interval." + suffix)
    else:
        _checkpoint_ok()


# --------------------------------------------------------------------------- #
# Incremental LR decay (shared design with every other script in this
# project)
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
# Answer normalisation, exact match, close match, ROUGE-L (self-contained,
# no extra deps -- identical to text_to_text.py / image_to_text.py)
# --------------------------------------------------------------------------- #
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text):
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction, gold_answers):
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(g) for g in gold_answers if g)


def _try_float(s):
    try:
        return float(str(s).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def numeric_exact_match(prediction, gold_answers):
    """Equal as numbers (7 == 7.0, 1,234 == 1234 after the dataset loader strips commas), else equal as normalised strings."""
    pred_num = _try_float(prediction)
    if pred_num is not None:
        for g in gold_answers:
            gold_num = _try_float(g)
            if gold_num is not None and abs(pred_num - gold_num) < 1e-6:
                return True
    return exact_match(prediction, gold_answers)


def close_match(prediction, gold_answers, tol=0.05):
    """See image_to_text.py's close_match for the full rationale (ChartQA's
    relaxed-accuracy scheme, reused here for numinamath's numeric answers)."""
    pred_num = _try_float(prediction)
    if pred_num is not None:
        for g in gold_answers:
            gold_num = _try_float(g)
            if gold_num is None:
                continue
            if gold_num == 0:
                if pred_num == 0:
                    return True
            elif abs(pred_num - gold_num) / abs(gold_num) <= tol:
                return True
    return exact_match(prediction, gold_answers)


def _lcs_len(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l_f1(pred_text, ref_text):
    pred, ref = normalize_answer(pred_text).split(), normalize_answer(ref_text).split()
    if not pred or not ref:
        return 0.0
    lcs = _lcs_len(pred, ref)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(pred), lcs / len(ref)
    return 2 * p * r / (p + r)


def compute_reward_metric(source, pred_text, target_text, aux):
    """Task-specific reward/metric, dispatched off the 'source' column.
    Itself non-differentiable (plain string/number comparisons), but IS
    used as a training signal: reasoning_rl's own REINFORCE stage scores a
    sampled generation with it directly, and the TRM/VAE stages' scheduled
    RL term (see reasoning_rl_term / HYPERPARAMS["reward"]'s schedule
    comment) reuses it the same way -- the reward value itself carries no
    gradient (it's a python float), only the sampled generation's
    log-probability does, per the standard REINFORCE/score-function
    estimator. Also used for pure logging/validation (evaluate_rewards)."""
    if text_layer():          # judged on the plain text (the layer only changes how characters are written), as text_to_text.py does
        pred_text, target_text = text_escape.unescape(pred_text), text_escape.unescape(target_text)
        aux = text_escape.unescape_aliases(aux or "")
    aliases = [a for a in (aux or "").split("|") if a]
    gold = aliases if aliases else [target_text]
    if source == "numinamath":
        # "Close match or ROUGE-L": try the numeric-tolerance/exact check
        # first; fall back to a continuous ROUGE-L partial-credit score
        # rather than a binary 0/1 for anything close-but-not-matching, so
        # this reward isn't all-or-nothing on free-form math answers.
        if close_match(pred_text, gold):
            return 1.0
        return max((rouge_l_f1(pred_text, g) for g in gold), default=0.0)
    if source in ("gsm8k", "rendered_math"):
        # GSM8K answers are exact integers: numeric equality (7 == 7.0), no tolerance.
        return 1.0 if numeric_exact_match(pred_text, gold) else 0.0
    if source == "chartqa":
        return 1.0 if close_match(pred_text, gold) else 0.0       # ChartQA's relaxed accuracy: 5% on numbers, else exact
    # the v2 sources (CHANGELOG_r2t_data.md): worked-solution math sets and the RL math sets by a LaTeX-normalised number / string match; the financial-report sets
    # (FinQA, TAT-QA, TAT-DQA and their rendered pages) by numbers within 1 % with the scale words ignored; the ten-answer image sets by VQA accuracy
    if source in r2t_data.MATH_ANSWER_SOURCES:
        return r2t_data.math_answer_match(pred_text, gold)
    if source in r2t_data.TAT_SOURCES:
        return r2t_data.tat_match(pred_text, gold)
    if source in ("vqav2", "textvqa"):
        pred = normalize_answer(pred_text)
        return min(1.0, sum(1 for a in gold if normalize_answer(a) == pred) / 3.0) if pred else 0.0
    # logi_glue (binary accuracy), geoqa/truthfulqa/docvqa (exact match), and
    # commonsenseqa (MCQ accuracy -- target is already just the gold
    # option's letter, see _format_mcq/_mcq_answer_letter in
    # image_to_text.py's identical scheme) all collapse to exact_match.
    return 1.0 if exact_match(pred_text, gold) else 0.0


# --------------------------------------------------------------------------- #
# Target tokenisation (reuse the project's shared SentencePiece model)
# --------------------------------------------------------------------------- #
class SpmCodec:
    def __init__(self, model_path=TOKENIZER_PATH, max_len=32):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.max_len = max_len

    def encode_target(self, text, device):
        ids = self.sp.encode_as_ids(text)[: self.max_len - 2]
        ids = [BOS_ID] + ids + [EOS_ID]
        return torch.tensor([ids], dtype=torch.long, device=device)


class RowCodec:
    """A drop-in for SpmCodec (encode_target, max_len) that also gives a replayed text row its own, longer token cap (for_row): a worked solution
    of 400 tokens cut at 32 would teach the decoder to stop after 30 tokens. Rows of the phase's own sources use the short codec, as before."""

    def __init__(self, max_len, caps=None):
        self.short = SpmCodec(max_len=max_len)
        self.max_len = max_len
        self.longs = {src: SpmCodec(max_len=cap) for src, cap in (caps or {}).items()}

    @property
    def sp(self):
        return self.short.sp

    def encode_target(self, text, device):
        return self.short.encode_target(text, device)

    def for_row(self, row):
        return self.longs.get(row.get("source"), self.short)


# --------------------------------------------------------------------------- #
# Row helpers + image loading + MCQ formatting (mirrors image_to_text.py)
# --------------------------------------------------------------------------- #
def _truncate_words(text, max_words):
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def input_len_cap(source):
    g = HYPERPARAMS["global"]
    return g["max_input_len_overrides"].get(source, g["max_input_len"])


def _mkrow(question, answers, source, image=None, row_id=None, trajectory="", traj_answer=""):
    question = _truncate_words(str(question).strip(), input_len_cap(source))
    answers = [str(a).strip() for a in answers if a is not None and str(a).strip()]
    if not question or not answers:
        return None
    return {"input": question, "target": answers[0], "source": source,
           "aux": "|".join(dict.fromkeys(answers)), "image": image,
           "row_id": row_id, "trajectory": trajectory or "", "traj_answer": traj_answer or ""}


def extract_boxed(text):
    """The content of the last \\boxed{...} in `text` (braces balanced), or None. NuminaMath-CoT solutions end with one."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth, out = start + len("\\boxed{"), 1, []
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip() or None
        out.append(c)
        i += 1
    return None


def _as_pil(img):
    """A row's image as a PIL image: PIL stays, a {"bytes": ...} dict (rendered pages, or an arrow struct) is decoded."""
    if img is None:
        return None
    if isinstance(img, img2t_data.ImageRef):               # the v2 stores: a pointer into images.bin
        return img.pil()
    if isinstance(img, dict):
        if img.get("bytes") is None:
            return None
        from PIL import Image
        return Image.open(io.BytesIO(img["bytes"]))
    return img


def image_group(img):
    """A fingerprint of a row's image (MD5 of a 16 x 16 grey thumbnail), "" for a row without one. The questions of one DocVQA page, one chart or
    one diagram all carry the same image; the train/validation split keeps rows with the same fingerprint on the same side (split_by_group), so
    the validation loss is not measured on pages the model has trained on."""
    pil = _as_pil(img)
    if pil is None:
        return ""
    try:
        return hashlib.md5(pil.convert("L").resize((16, 16)).tobytes()).hexdigest()[:16]
    except Exception:
        return ""


def split_by_group(rows, val_fraction, rng):
    """(train_rows, val_rows) of one source: about `val_fraction` of the rows go to validation, whole groups at a time (rows with the same
    "group"); a row without a group is its own group, so a source with no images is split row by row exactly as before. `rng` shuffles
    the groups (deterministic for a seeded random.Random)."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get("group") or f"__row{i}", []).append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    target = max(1, int(len(rows) * val_fraction))
    train_rows, val_rows = [], []
    for k in keys:
        (val_rows if len(val_rows) < target else train_rows).extend(groups[k])
    return train_rows, val_rows


def _load_doc_image_tensor(img, size):
    """PIL image -> float tensor [1, 3, size, size] in [0, 1], resized to fit preserving the aspect ratio and padded with white,
    exactly as ocr_to_text.py / enc_pre.py do (the frozen OCR encoder was pretrained on pages built that way)."""
    from PIL import Image
    import numpy as np

    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, (0, 0))
    arr = torch.from_numpy(np.asarray(canvas, dtype="float32") / 255.0)
    return arr.permute(2, 0, 1).unsqueeze(0)


def _row_image_tensor(row, image_size, device):
    """The row's image as a batch-of-one tensor on `device`, tagged with the encoder it belongs to (`.modality` = "ocr" for
    document pages, "vision" for everything else), or None for a text row."""
    img = _as_pil(row.get("image"))
    if img is None:
        return None
    if row["source"] in OCR_IMAGE_SOURCES:
        t = _load_doc_image_tensor(img, HYPERPARAMS["global"]["doc_image_size"]).to(device)
        t.modality = "ocr"
    else:
        t = _load_image_tensor(img, image_size).to(device)
        t.modality = "vision"
    return t


def _wrap_lines(draw, text, font, max_width):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split():
            cand = w if not cur else cur + " " + w
            if draw.textlength(cand, font=font) <= max_width:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def render_page(text, size=896, font_px=22, margin=40):
    """Render `text` as black text on a white page. Returns {"bytes": PNG, "path": None}, or None when the text does not fit on one
    page (a row whose page is cut off would be unanswerable, so it is dropped). Stored as PNG bytes so thousands of rendered rows
    do not sit in memory as full-size images."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=font_px)
    except TypeError:                      # Pillow before 10.1 has no sized default font
        font = ImageFont.load_default()
        font_px = 11
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    lines = _wrap_lines(draw, text, font, size - 2 * margin)
    line_h = font_px + 6
    if margin + len(lines) * line_h > size - margin:
        return None
    for i, line in enumerate(lines):
        draw.text((margin, margin + i * line_h), line, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


_MCQ_LETTERS = "ABCDEFGH"


def _format_mcq(question, choices):
    opts = "\n".join(f"{_MCQ_LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return f"{question}\n{opts}\nAnswer with the option's letter."


def _mcq_answer_letter(answer, choices):
    """See image_to_text.py's identical function for the full rationale."""
    n = len(choices)
    if isinstance(answer, str):
        stripped = answer.strip()
        if len(stripped) == 1 and stripped.upper() in _MCQ_LETTERS[:n]:
            return stripped.upper()
        for i, c in enumerate(choices):
            if str(c).strip().lower() == stripped.lower():
                return _MCQ_LETTERS[i]
        return None
    try:
        idx = int(answer)
    except (TypeError, ValueError):
        return None
    if 0 <= idx < n:
        return _MCQ_LETTERS[idx]
    if 1 <= idx <= n:
        return _MCQ_LETTERS[idx - 1]
    return None


def _switch01(name, raw):
    text = (raw or "").strip()
    if text in ("", "0"):
        return False
    if text == "1":
        return True
    raise ValueError(f"{name} must be 0 or 1, got {raw!r}")


FULL_RES = _switch01("R2T_FULL_RES", os.environ.get("R2T_FULL_RES"))
FULL_RES_MAX_SIDE = int(os.environ.get("R2T_FULL_RES_MAX_SIDE") or 1024)
if FULL_RES_MAX_SIDE < 64:
    raise ValueError("R2T_FULL_RES_MAX_SIDE must be at least 64")
if os.environ.get("R2T_FULL_RES_MAX_SIDE") and not FULL_RES:
    raise ValueError("R2T_FULL_RES_MAX_SIDE set without R2T_FULL_RES=1 (it would be silently ignored)")


def _load_image_tensor(img, size):
    """See image_to_text.py's identical function for the full rationale."""
    from PIL import Image
    import numpy as np

    img = img.convert("RGB")
    if FULL_RES:                   # R2T_FULL_RES=1 (as IMG2T_FULL_RES in image_to_text.py): the image's own size and aspect ratio, at most FULL_RES_MAX_SIDE on a side
        w, h = img.size
        if max(w, h) > FULL_RES_MAX_SIDE:
            scale = FULL_RES_MAX_SIDE / float(max(w, h))
            img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
    else:
        img = img.resize((size, size))
    arr = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0)
    return arr.permute(2, 0, 1).unsqueeze(0)


def sample_rows(rows, n, seed):
    rng = random.Random(seed)
    if n >= len(rows):
        return list(rows)
    return rng.sample(rows, n)


# --------------------------------------------------------------------------- #
# Per-source loaders. Each is wrapped in compile_dataset()'s per-source
# try/except (see SOURCE_LOADERS) so one bad/renamed dataset id or schema
# guess doesn't take the other sources down with it.
# --------------------------------------------------------------------------- #
def load_logi_glue(cap):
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
                row = _mkrow(inp, [answer], "logi_glue")
                if row:
                    rows.append(row)
                    n += 1
                if cap is not None and len(rows) >= cap:
                    break
            print(f"[data]   logi_glue/{cfg}[{split}]: {n} rows")
            if cap is not None and len(rows) >= cap:
                break
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("logi_glue yielded no usable rows")
    return rows


def load_numinamath(cap):
    """NuminaMath-CoT, as a seeded reservoir sample of `cap` rows (None = all of the ~860k). The target is the final \\boxed{} answer
    (rows without one are dropped) and the dataset's own chain-of-thought solution is the trajectory, so no Qwen generation is
    needed for these rows. Before Round 1 of CHANGELOG_reasoning_to_text.md the target was the whole solution, cut to 32 tokens."""
    from datasets import load_dataset

    ds = load_dataset(NUMINAMATH_HF, split="train", streaming=True, cache_dir=HF_CACHE)
    rng = random.Random(HYPERPARAMS["global"]["seed"])
    rows, seen = [], 0
    for r in ds:
        question = r.get("problem") or r.get("question")
        solution = r.get("solution")
        if not question or not solution:
            continue
        answer = extract_boxed(solution)
        if not answer:
            continue
        row = _mkrow(question, [answer], "numinamath", trajectory=solution, traj_answer=answer)
        if row is None:
            continue
        seen += 1
        if cap is None or len(rows) < cap:
            rows.append(row)
        else:
            j = rng.randrange(seen)
            if j < cap:
                rows[j] = row
    print(f"[data]   numinamath: kept {len(rows)} of {seen} rows with a boxed answer")
    if not rows:
        raise RuntimeError("numinamath yielded no usable rows")
    return rows


def load_gsm8k(cap):
    """GSM8K train (grade-school word problems). The target is the number after '####'; the worked solution (calculator
    annotations removed) is the trajectory."""
    from datasets import load_dataset

    ds = load_dataset(GSM8K_HF, "main", split="train", cache_dir=HF_CACHE)
    rows = []
    for r in ds:
        question, full = r.get("question"), r.get("answer")
        if not question or not full or "####" not in full:
            continue
        chain, _, final = full.rpartition("####")
        final = final.strip().replace(",", "")
        chain = re.sub(r"<<.*?>>", "", chain).strip()
        row = _mkrow(question, [final], "gsm8k", trajectory=chain, traj_answer=final)
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("gsm8k yielded no usable rows")
    return rows


def _download_geometry3k():
    """See image_to_text.py's identical function for the full rationale
    (including the proxy-filtering fallback -- scp train.zip/val.zip/
    test.zip directly to DATA_DIR/geometry3k_raw/ if gdown can't get
    through a restrictive cluster proxy) -- duplicated here (own DATA_DIR)
    per this project's self-contained-scripts convention."""
    raw_dir = os.path.join(DATA_DIR, "geometry3k_raw")
    os.makedirs(raw_dir, exist_ok=True)
    already_extracted = any(os.path.isdir(os.path.join(raw_dir, s))
                            for s in ("train", "val", "test"))
    if not already_extracted:
        missing = [s for s in ("train", "val", "test")
                  if not os.path.isfile(os.path.join(raw_dir, f"{s}.zip"))]
        if missing:
            import gdown
            gdown.download_folder(id=GEOMETRY3K_GDRIVE_FOLDER_ID, output=raw_dir,
                                  quiet=False, use_cookies=False)
        import zipfile
        for split in ("train", "val", "test"):
            zpath = os.path.join(raw_dir, f"{split}.zip")
            if os.path.isfile(zpath):
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(raw_dir)
    return raw_dir


def load_geoqa(cap):
    """Geometry3K -- see image_to_text.py's identical load_geoqa for the
    full schema rationale (confirmed against the InterGPS repo's own
    annotation-tool example data.json). Formatted as an MCQ (_format_mcq/
    _mcq_answer_letter, same as this file's truthfulqa/commonsenseqa use
    elsewhere) since Geometry3K's answer is always one of 4 lettered
    choices. image=None isn't possible here (unlike this function's other
    callers) -- every problem folder has an image, rows without one are
    skipped outright rather than falling back to text-only."""
    from PIL import Image as PILImage

    raw_dir = _download_geometry3k()
    rows = []
    for split in ("train", "val", "test"):
        split_dir = os.path.join(raw_dir, split)
        if not os.path.isdir(split_dir):
            continue
        n = 0
        for problem_id in sorted(os.listdir(split_dir)):
            problem_dir = os.path.join(split_dir, problem_id)
            data_path = os.path.join(problem_dir, "data.json")
            if not os.path.isdir(problem_dir) or not os.path.isfile(data_path):
                continue
            with open(data_path) as f:
                d = json.load(f)
            question, choices, answer = d.get("problem_text"), d.get("choices"), d.get("answer")
            if not question or not choices or not answer:
                continue
            img_path = next((p for name in ("img_problem.png", "img_diagram.png")
                            if os.path.isfile(p := os.path.join(problem_dir, name))), None)
            if img_path is None:
                continue
            letter = _mcq_answer_letter(answer, choices)
            if letter is None:
                continue
            img = PILImage.open(img_path).convert("RGB")
            row = _mkrow(_format_mcq(question, choices), [letter], "geoqa", image=img)
            if row:
                rows.append(row)
                n += 1
            if cap is not None and len(rows) >= cap:
                break
        print(f"[data]   geoqa (Geometry3K)/{split}: {n} rows")
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("geoqa yielded no usable rows")
    return rows


def load_truthfulqa(cap):
    from datasets import load_dataset

    ds = load_dataset(TRUTHFULQA_HF, TRUTHFULQA_CONFIG, split="validation", cache_dir=HF_CACHE)
    rows = []
    for r in ds:
        question = r.get("question")
        best = r.get("best_answer")
        aliases = r.get("correct_answers") or []
        if not question or not best:
            continue
        row = _mkrow(question, [best] + list(aliases), "truthfulqa")
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("truthfulqa yielded no usable rows")
    return rows


def load_commonsenseqa(cap):
    from datasets import load_dataset

    rows = []
    for split in ("train", "validation"):
        try:
            ds = load_dataset(COMMONSENSEQA_HF, split=split, streaming=True, cache_dir=HF_CACHE)
        except Exception as e:
            print(f"[data] SKIP commonsenseqa split '{split}' ({e})")
            continue
        n = 0
        for r in ds:
            question = r.get("question")
            choices = r.get("choices") or {}
            # tau/commonsense_qa's "choices" is {"label": [...], "text": [...]}
            # (parallel lists), not a plain list like image_to_text.py's
            # ai2d/scienceqa -- handled specifically here.
            labels, texts = choices.get("label") or [], choices.get("text") or []
            answer_key = r.get("answerKey")
            if not question or not texts or not labels or not answer_key:
                continue
            if answer_key not in labels:
                continue
            gold_idx = labels.index(answer_key)
            letter = _MCQ_LETTERS[gold_idx] if gold_idx < len(_MCQ_LETTERS) else None
            if letter is None:
                continue
            row = _mkrow(_format_mcq(question, texts), [letter], "commonsenseqa")
            if row:
                rows.append(row)
                n += 1
            if cap is not None and len(rows) >= cap:
                break
        print(f"[data]   commonsenseqa[{split}]: {n} rows")
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("commonsenseqa yielded no usable rows")
    return rows


def load_docvqa(cap):
    """DocVQA (the extractive baseline of the OCR phase); identical to ocr_to_text.py's loader."""
    from datasets import load_dataset

    rows = []
    for split in ("validation", "train"):
        try:
            ds = load_dataset(DOCVQA_HF, DOCVQA_CONFIG, split=split, streaming=True, cache_dir=HF_CACHE)
        except Exception as e:
            print(f"[data] SKIP docvqa split '{split}' ({e})")
            continue
        n = 0
        for r in ds:
            img, question = r.get("image"), r.get("question")
            answers = r.get("answers") or ([r["answer"]] if r.get("answer") else [])
            if img is None or not question or not answers:
                continue
            row = _mkrow(question, answers, "docvqa", image=img)
            if row:
                rows.append(row)
                n += 1
            if cap is not None and len(rows) >= cap:
                break
        print(f"[data]   docvqa[{split}]: {n} rows")
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("docvqa yielded no usable rows")
    return rows


def _split_question(text):
    """A logi_glue prompt -> (page text, short question). The context goes on the page; the 'Question: ... Options ...' tail stays
    as the text question. A prompt without that marker goes entirely on the page."""
    marker = "\nQuestion:"
    if marker in text:
        page, q = text.split(marker, 1)
        return page.strip(), "Question:" + q
    return text, "Answer the question about the page."


def _render_rows(src_rows, source, cap, split_fn):
    rng = random.Random(HYPERPARAMS["global"]["seed"] + 7)
    order = list(range(len(src_rows)))
    rng.shuffle(order)
    size = HYPERPARAMS["global"]["doc_image_size"]
    rows = []
    for i in order:
        r = src_rows[i]
        page_text, question = split_fn(r["input"])
        png = render_page(page_text, size=size)
        if png is None:
            continue
        row = _mkrow(question, [r["target"]], source, image=png, trajectory=r.get("trajectory", ""),
                     traj_answer=r.get("traj_answer", ""))
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    return rows


def load_rendered_logic(cap):
    """Text-phase logic problems rendered onto OCR pages (synthetic: exact labels, no download). The same questions are seen as text
    in phase 1 and as page images in phase 2."""
    rows = _render_rows(load_logi_glue(None), "rendered_logic", cap, _split_question)
    if not rows:
        raise RuntimeError("rendered_logic yielded no usable rows")
    print(f"[data]   rendered_logic: {len(rows)} pages")
    return rows


def load_rendered_math(cap):
    """GSM8K problems rendered onto OCR pages; the text question just points at the page."""
    rows = _render_rows(load_gsm8k(None), "rendered_math", cap,
                        lambda t: (t, "Solve the problem on the page. Reply with only the final number."))
    if not rows:
        raise RuntimeError("rendered_math yielded no usable rows")
    print(f"[data]   rendered_math: {len(rows)} pages")
    return rows


def load_chartqa(cap):
    from datasets import load_dataset

    rows = []
    for split in ("train", "val"):
        try:
            ds = load_dataset(CHARTQA_HF, split=split, streaming=True, cache_dir=HF_CACHE)
        except Exception as e:
            print(f"[data] SKIP chartqa split '{split}' ({e})")
            continue
        n = 0
        for r in ds:
            img = r.get("image")
            question = r.get("query") or r.get("question")
            label = r.get("label")
            if label is None:
                label = r.get("answer")
            answers = label if isinstance(label, list) else ([label] if label else [])
            if img is None:
                continue
            row = _mkrow(question, answers, "chartqa", image=img)
            if row:
                rows.append(row)
                n += 1
            if cap is not None and len(rows) >= cap:
                break
        print(f"[data]   chartqa[{split}]: {n} rows")
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("chartqa yielded no usable rows")
    return rows


def load_ai2d(cap):
    from datasets import load_dataset

    try:
        ds = load_dataset(AI2D_HF, split="test", streaming=True, cache_dir=HF_CACHE)
    except Exception as e:
        raise RuntimeError(f"could not load '{AI2D_HF}' ({e})") from e
    rows = []
    for r in ds:
        img, question = r.get("image"), r.get("question")
        choices = r.get("options") or r.get("choices")
        answer = r.get("answer")
        if answer is None:
            answer = r.get("correct_answer")
        if not question or not choices or answer is None or img is None:
            continue
        letter = _mcq_answer_letter(answer, choices)
        if letter is None:
            continue
        row = _mkrow(_format_mcq(question, choices), [letter], "ai2d", image=img)
        if row:
            rows.append(row)
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("ai2d yielded no usable rows")
    return rows


def load_scienceqa(cap):
    from datasets import load_dataset

    rows = []
    for split in ("train", "validation"):
        try:
            ds = load_dataset(SCIENCEQA_HF, split=split, streaming=True, cache_dir=HF_CACHE)
        except Exception as e:
            print(f"[data] SKIP scienceqa split '{split}' ({e})")
            continue
        n = 0
        for r in ds:
            img = r.get("image")
            if img is None:
                continue     # text-only ScienceQA rows are not usable in the image phase
            question, choices, answer = r.get("question"), r.get("choices"), r.get("answer")
            if not question or not choices or answer is None:
                continue
            letter = _mcq_answer_letter(answer, choices)
            if letter is None:
                continue
            hint = r.get("hint")
            q_text = f"{question}\n{hint}" if hint else question
            row = _mkrow(_format_mcq(q_text, choices), [letter], "scienceqa", image=img)
            if row:
                rows.append(row)
                n += 1
            if cap is not None and len(rows) >= cap:
                break
        print(f"[data]   scienceqa[{split}]: {n} rows")
        if cap is not None and len(rows) >= cap:
            break
    if not rows:
        raise RuntimeError("scienceqa yielded no usable rows")
    return rows


SOURCE_LOADERS = {
    "logi_glue": lambda cfg: load_logi_glue(cfg["data"]["logi_glue_cap"]),
    "numinamath": lambda cfg: load_numinamath(cfg["data"]["numinamath_cap"]),
    "gsm8k": lambda cfg: load_gsm8k(cfg["data"]["gsm8k_cap"]),
    "truthfulqa": lambda cfg: load_truthfulqa(cfg["data"]["truthfulqa_cap"]),
    "commonsenseqa": lambda cfg: load_commonsenseqa(cfg["data"]["commonsenseqa_cap"]),
    "docvqa": lambda cfg: load_docvqa(cfg["data"]["docvqa_cap"]),
    "rendered_logic": lambda cfg: load_rendered_logic(cfg["data"]["rendered_cap"]),
    "rendered_math": lambda cfg: load_rendered_math(cfg["data"]["rendered_cap"]),
    "geoqa": lambda cfg: load_geoqa(cfg["data"]["geoqa_cap"]),
    "ai2d": lambda cfg: load_ai2d(cfg["data"]["ai2d_cap"]),
    "scienceqa": lambda cfg: load_scienceqa(cfg["data"]["scienceqa_cap"]),
    "chartqa": lambda cfg: load_chartqa(cfg["data"]["chartqa_cap"]),
}


# --------------------------------------------------------------------------- #
# Compile (download + normalise + shuffle) and split (train/val, stratified
# per source -- like text_to_text.py/image_to_text.py)
# --------------------------------------------------------------------------- #
def compile_dataset():
    if os.path.isdir(COMPILED_DIR) and os.listdir(COMPILED_DIR):
        print(f"[data] compiled dataset already present at {COMPILED_DIR}")
        return
    os.makedirs(DATA_DIR, exist_ok=True)

    all_rows = []
    for name in PHASE_CFG["sources"]:
        loader = SOURCE_LOADERS[name]
        try:
            rows = loader(HYPERPARAMS)
            print(f"[data] {name}: {len(rows)} rows")
            all_rows.extend(rows)
        except Exception as e:
            print(f"[data] SKIP source '{name}' -- could not prepare ({e})")

    if not all_rows:
        raise RuntimeError("No reasoning_to_text data sources could be prepared.")

    # Every source must be classified as reasoning-expert-needing or not --
    # an unclassified source would silently get needs_reasoning=False
    # everywhere (REASONING_SOURCES membership is the only check used at
    # training time), which is a much quieter failure than this explicit
    # check catching it now, at compile time.
    unclassified = {r["source"] for r in all_rows} - REASONING_SOURCES - NO_REASONING_SOURCES
    if unclassified:
        raise RuntimeError(
            f"Source(s) {sorted(unclassified)} aren't in REASONING_SOURCES or "
            f"NO_REASONING_SOURCES -- classify them before training (see module "
            f"docstring's task list).")

    # Rows of one page / chart / diagram share a "group" so the split below can keep them on one side (image_group).
    for row in all_rows:
        row["group"] = image_group(row.get("image"))

    # Inbuilt shuffling of the entire compiled dataset (interleaves sources).
    random.Random(HYPERPARAMS["global"]["seed"]).shuffle(all_rows)

    # row_id assigned once, after the final shuffle, and never reassigned --
    # traj_gen's resumable JSONL sidecar keys on this, so it must stay
    # stable for as long as the compiled dataset itself does (it's only
    # ever regenerated if COMPILED_DIR is deleted).
    for i, row in enumerate(all_rows):
        row["row_id"] = i

    from datasets import Dataset
    Dataset.from_list(all_rows).save_to_disk(COMPILED_DIR)
    print(f"[data] wrote {len(all_rows)} compiled rows -> {COMPILED_DIR}")


def split_dataset():
    if os.path.isdir(TRAIN_DIR) and os.path.isdir(VAL_DIR):
        print("[data] train/val split already present")
        return

    from datasets import Dataset, load_from_disk

    rows = list(load_from_disk(COMPILED_DIR))
    rows = _merge_trajectories(rows)
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)

    rng = random.Random(HYPERPARAMS["global"]["seed"] + 1)
    val_frac = HYPERPARAMS["global"]["val_fraction"]
    train_rows, val_rows = [], []
    print("[data] per-source train/val split:")
    for source, srows in sorted(by_source.items()):
        rng.shuffle(srows)
        src_train, src_val = split_by_group(srows, val_frac, rng)
        val_rows.extend(src_val)
        train_rows.extend(src_train)
        shared = ({r["group"] for r in src_train if r.get("group")} & {r["group"] for r in src_val if r.get("group")})
        print(f"[data]   {source}: {len(src_train)} train / {len(src_val)} val "
              f"({len(srows)} total; images in both splits: {len(shared)})")

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    Dataset.from_list(train_rows).save_to_disk(TRAIN_DIR)
    Dataset.from_list(val_rows).save_to_disk(VAL_DIR)
    print(f"[data] split -> train={len(train_rows)} val={len(val_rows)}")


_V2_ENV = {}


def v2_env():
    """The r2t_data.Env of the v2 mixes: the Hub (plain HTTP downloads, retried), the original loaders of the four sources that stay as they were (gsm8k,
    commonsenseqa, truthfulqa, logi_glue), the OCR stage's DocVQA folder (R2T_DOCVQA_DIR), the rendered TAT-DQA pages (R2T_TATDQA_PAGES) and the image stage's store
    (named by the same IMG2T_* variables the image stage runs with)."""
    if "env" not in _V2_ENV:
        from huggingface_hub import HfApi

        def list_files(repo):
            return img2t_data._retry(lambda: HfApi().list_repo_files(repo, repo_type="dataset"), f"listing {repo}")

        mode = img2t_data.parse_mode(os.environ, HYPERPARAMS["global"]["seed"])
        img = (os.path.join(SCRATCH_DIR, "image_to_text_data", img2t_data.data_slug(mode)), mode) if mode is not None else None
        _V2_ENV["env"] = r2t_data.Env(
            os.path.join(DATA_DIR, "v2"), seed=HYPERPARAMS["global"]["seed"], caps={k: HYPERPARAMS["data"].get(k) for k in r2t_data.DEFAULT_CAPS},
            word_caps=dict(HYPERPARAMS["global"]["max_input_len_overrides"]), fetch=img2t_data.make_hub_fetch(HF_CACHE), list_files=list_files,
            download=lambda url, dest: img2t_data.download_file(url, dest, what=os.path.basename(dest)),
            legacy={"gsm8k": lambda: load_gsm8k(None), "commonsenseqa": lambda: load_commonsenseqa(None), "truthfulqa": lambda: load_truthfulqa(None),
                    "logi_glue": lambda: load_logi_glue(None)},
            docvqa_dir=os.environ.get("R2T_DOCVQA_DIR") or None, tatdqa_pages=os.environ.get("R2T_TATDQA_PAGES") or None, img=img,
            doc_image_size=HYPERPARAMS["global"]["doc_image_size"], mix=MIX)
    return _V2_ENV["env"]


def ensure_v2_ready(phase=None):
    """Builds what the phase's data needs (the text folder for trm_text and vae_text, the ocr folder for trm_ocr, the RL text sets for rl); the image phases read the
    image stage's store, which must be built already (image_prepare_data.sh with the same IMG2T_* variables, including IMG2T_EXTRA)."""
    phase = phase or PHASE
    env, folder = v2_env(), PHASES[phase]["data_phase"]
    if folder == "text":
        r2t_data.build_folder(env, "text")
    elif folder == "ocr":
        r2t_data.build_folder(env, "ocr")
    elif folder == "rl_text":                                           # v3 rl_text: no image data at all
        r2t_data.build_folder(env, "rl_text")
    else:
        if env.img is None:
            raise RuntimeError(f"phase {phase} reads the image stage's dataset: set IMG2T_SOURCES (and IMG2T_CAP, IMG2T_EXTRA, ...) exactly as the image stage ran with")
        if not img2t_data.ext_done(*env.img):
            raise RuntimeError(f"the image stage's dataset {env.img[0]} is not built for these options: run image_prepare_data.sh with the same IMG2T_* variables")
        if folder == "rl":
            r2t_data.build_folder(env, "rl_text")


def load_rows(path):
    if isinstance(path, str) and path.startswith("v2:"):                 # R2T_MIX=v2: "v2:<phase>:<split>"
        _, phase, split = path.split(":")
        return rows_to_layer(r2t_data.load_phase_rows(v2_env(), phase, split))
    from datasets import load_from_disk
    return rows_to_layer(list(load_from_disk(path)))


def replay_rows(phase, n_own, fraction, seed):
    """Rows of the earlier phases mixed into `phase`'s training set so what they taught is not forgotten: `fraction` of the phase's own
    row count in total, split evenly over the phases in PHASES[phase]["replay"] (their training splits). Phases whose data is not
    there are skipped with a warning."""
    sources = PHASES[phase]["replay"]
    if not sources or fraction <= 0 or n_own <= 0:
        return []
    per = max(1, int(round(n_own * fraction / len(sources))))
    out = []
    for i, p_name in enumerate(sources):
        if MIX:                                                          # the earlier phases' rows: a missing build is an error, not a silent skip
            rows = load_rows(f"v2:{p_name}:train")
            out.extend(sample_rows(rows, min(per, len(rows)), seed + i))
            continue
        path = os.path.join(phase_data_dir(p_name), "train")
        if not os.path.isdir(path):
            print(f"[replay] WARNING: no training split for phase {p_name!r} at {path}; skipping its replay")
            continue
        rows = load_rows(path)
        out.extend(sample_rows(rows, min(per, len(rows)), seed + i))
    return out


def phase_train_rows():
    """This phase's own training rows plus their replay."""
    own = load_rows(TRAIN_DIR)
    extra = replay_rows(PHASE, len(own), REPLAY_FRACTION, HYPERPARAMS["global"]["seed"])
    return own + extra, len(own), len(extra)


def predecessor_complete(phase, state_dir=None):
    """Whether the phase before `phase` has finished its training stage (its progress file lists 'train')."""
    pred = PHASES[phase]["predecessor"]
    if pred is None:
        return True
    path = phase_progress_path(pred) if state_dir is None else os.path.join(state_dir, f"reasoning_to_text_progress_{pred}{'_' + MIX_TAG if MIX else ''}.json")
    if not os.path.isfile(path):
        return False
    with open(path) as f:
        return "train" in json.load(f).get("completed", [])


def ensure_dataset_ready():
    if MIX:
        ensure_v2_ready()
        return
    compile_dataset()
    split_dataset()


# --------------------------------------------------------------------------- #
# Trajectory generation (Qwen2.5-VL-7B) -- offline, resumable via a JSONL
# sidecar keyed by row_id. Runs as its own stage (traj_gen), fully separate
# from the training model: Qwen is loaded, used, and released (del +
# empty_cache) before this stage returns, so it never coexists in memory
# with the training model in any later stage.
# --------------------------------------------------------------------------- #
def _load_completed_trajectory_ids():
    completed = {}
    if os.path.isfile(TRAJECTORY_JSONL):
        with open(TRAJECTORY_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue    # a partially-flushed last line from a killed job -- skip it
                completed[rec["row_id"]] = rec
    return completed


def _append_trajectory(row_id, trajectory, traj_answer):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(TRAJECTORY_JSONL, "a") as f:
        f.write(json.dumps({"row_id": row_id, "trajectory": trajectory,
                           "traj_answer": traj_answer}) + "\n")


def _merge_trajectories(rows):
    """Join the JSONL sidecar's generated trajectories back onto compiled
    rows by row_id -- called by split_dataset() so train/val rows carry
    whatever trajectories exist at split time (a resubmitted traj_gen job
    that generates more afterward has no effect on an already-written
    split; re-run split_dataset by clearing TRAIN_DIR/VAL_DIR if that
    matters for a given run)."""
    completed = _load_completed_trajectory_ids()
    if not completed:
        return rows
    for row in rows:
        rec = completed.get(row["row_id"])
        if rec:
            row["trajectory"] = rec["trajectory"]
            row["traj_answer"] = rec["traj_answer"]
    return rows


def _load_qwen(model_id):
    """Requires a transformers version with Qwen2.5-VL support
    (Qwen2_5_VLForConditionalGeneration) -- if this import fails, traj_gen
    reports it clearly rather than crashing on some other cryptic path."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor


def _qwen_generate_trajectory(model, processor, question, image, max_new_tokens):
    content = []
    if image is not None:
        content.append({"type": "image"})
    content.append({
        "type": "text",
        "text": (f"{question}\n\nThink step by step, then give your final answer "
                 f"on its own last line as 'Final Answer: <answer>'."),
    })
    messages = [{"role": "user", "content": content}]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [image.convert("RGB")] if image is not None else None
    inputs = processor(text=[text_prompt], images=images, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_only = generated[:, inputs["input_ids"].shape[1]:]
    output_text = processor.batch_decode(gen_only, skip_special_tokens=True)[0]

    if "Final Answer:" in output_text:
        chain, _, answer = output_text.rpartition("Final Answer:")
    else:
        chain, answer = output_text, output_text
    return chain.strip(), answer.strip()


def generate_trajectories(device):
    if MIX:
        print("\n[traj_gen] R2T_MIX=v2: the worked solutions are the datasets' own; no Qwen trajectories are generated.")
        return
    print("\n===== TRAJ_GEN: reasoning trajectories (Qwen2.5-VL-7B) =====")
    ensure_dataset_ready()
    from datasets import load_from_disk

    rows = list(load_from_disk(COMPILED_DIR))
    # Rows that already carry a trajectory (NuminaMath, GSM8K: the dataset's own solution) never go to Qwen.
    reasoning_rows = [r for r in rows if r["source"] in REASONING_SOURCES and not r.get("trajectory")]
    print(f"[traj_gen] phase {PHASE}: {len(reasoning_rows)} row(s) need a Qwen trajectory "
          f"(sources: {sorted(set(r['source'] for r in reasoning_rows))})")

    already_done = _load_completed_trajectory_ids()
    tcfg = HYPERPARAMS["trajectory"]
    remaining = [r for r in reasoning_rows if r["row_id"] not in already_done]
    n_remaining_total = len(remaining)
    remaining = remaining[:tcfg["max_rows"]]
    print(f"[traj_gen] {len(already_done)} already generated (resuming); "
          f"{n_remaining_total} remaining, generating {len(remaining)} in this run (max_rows={tcfg['max_rows']})")
    if not remaining:
        print("[traj_gen] nothing left to generate.")
        return

    model, processor = _load_qwen(tcfg["qwen_model_id"])
    try:
        for i, row in enumerate(remaining):
            chain, answer = _qwen_generate_trajectory(
                model, processor, row["input"], _as_pil(row["image"]), tcfg["max_new_tokens"],
            )
            _append_trajectory(row["row_id"], chain, answer)
            if (i + 1) % 50 == 0:
                print(f"  [traj_gen] {i + 1}/{len(remaining)} generated "
                      f"(row_id={row['row_id']}, source={row['source']})")
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"[traj_gen] done -- {len(remaining)} trajectory(ies) written to "
          f"{TRAJECTORY_JSONL}")


# --------------------------------------------------------------------------- #
# Frozen encoders (loaded from enc_pre.py's best checkpoints -- identical to
# image_to_text.py's build_model, just also instantiating the reasoning
# expert, which needs text_only=False)
# --------------------------------------------------------------------------- #
class FrozenEncoderWrapper(nn.Module):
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

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self


class FrozenTextEncoderWrapper(FrozenEncoderWrapper):
    def forward_tokens(self, *args, **kwargs):
        return self.encoder.forward_tokens(*args, **kwargs)


def apply_stage0_winner_env(path=None, env=None):
    """Set the environment of stage 0's winning configuration (screen_stage0.py select writes stage0_winner.json) before the model is
    built, so the decoder has the same parameters as the text_to_text weights this script warm-starts from (the winner uses the FFN
    gate, scaled embedding init, a logit cap, ...). The same rule as text_to_text.apply_stage0_winner's environment half; training
    hyperparameters of that script (learning rate, ...) do not apply here. R2T_IGNORE_STAGE0_CONFIG=1 skips it."""
    env = os.environ if env is None else env
    path = path or os.path.join(PROJECT_DIR, "stage0_winner.json")
    if env.get("R2T_IGNORE_STAGE0_CONFIG", "0") == "1" or not os.path.isfile(path):
        return None
    with open(path) as f:
        winner = json.load(f)
    for k, v in winner.get("config_env", {}).items():
        if v is not None:
            env[k] = str(v)
    return winner


def _find_best_or_latest(component):
    return find_weights(component, "best") or find_weights(component, "latest")


def _checkpoint_has_guided_vae(path):
    """Whether the VAE in an expert_registry checkpoint is the guided one (it has the prior adapter)."""
    try:
        state_dict = torch.load(path, map_location="cpu")["state_dict"]
    except Exception:
        return False
    return any(".vae.prior_adapter." in k for k in state_dict)


def _checkpoint_has_vae(path):
    """Whether an expert_registry checkpoint holds a reasoning VAE (so one must be attached before loading it)."""
    try:
        state_dict = torch.load(path, map_location="cpu")["state_dict"]
    except Exception:
        return False
    return any(".vae." in k for k in state_dict)


def _checkpoint_has_guidance(path):
    """Whether an expert_registry checkpoint holds the steering weights of the chain of thought; None when the file cannot be read. Loading tolerates missing weights, so a checkpoint
    without them would load silently and leave the guide path random."""
    try:
        state_dict = torch.load(path, map_location="cpu")["state_dict"]
    except Exception:
        return None
    return any(".guide_proj." in k for k in state_dict)


def warm_start_model(model, device, phase, d_model):
    """Load the starting weights of `phase`: the first phase from R2T_INIT_PREFIX (text_output, combine, router of a text_to_text run,
    for example t2t_stage2_long_l1; none = from scratch), every later phase from its predecessor's finished checkpoint (the whole
    expert registry, which holds the reasoning expert, its VAE once attached, and text_output, plus combine and router). A missing
    predecessor or a missing R2T_INIT_PREFIX file stops with a clear message (R2T_COLD_START=1 allows a cold start). Loading is
    schema-tolerant and never deletes a file (see _load_tolerant)."""
    cfg = PHASES[phase]
    pred = cfg["predecessor"]
    reasoning = model.expert_registry.get_expert("reasoning")
    text_output = model.expert_registry.get_expert("text_output")
    if pred is None:
        if not INIT_PREFIX:
            print("[reasoning] no R2T_INIT_PREFIX: combine, router and text_output start from scratch")
            return
        for module, comp in ((text_output, "text_output"), (model.combine, "combine"), (model.router, "router")):
            path = _find_best_or_latest(f"{INIT_PREFIX}_{comp}")
            if path is None:
                raise RuntimeError(f"R2T_INIT_PREFIX={INIT_PREFIX!r}: no {INIT_PREFIX}_{comp}_(best|latest)_epoch_*.pt in {WEIGHTS_DIR}")
            _load_tolerant(module, path, device)
            print(f"[reasoning] {comp} warm-started from {os.path.basename(path)}")
        return
    if INIT_PREFIX:
        print(f"[reasoning] R2T_INIT_PREFIX only applies to the first phase; phase {phase} continues from phase {pred}")
    pp = phase_prefix(pred)
    registry_path = _find_best_or_latest(f"{pp}_expert_registry")
    if registry_path is None:
        if COLD_START:
            print(f"[reasoning] WARNING: no {pp}_expert_registry checkpoint; R2T_COLD_START=1, starting from scratch")
            return
        raise RuntimeError(f"phase {phase} continues from {pp}_* in {WEIGHTS_DIR}, but no {pp}_expert_registry checkpoint exists: "
                           f"run R2T_PHASE={pred} first (R2T_COLD_START=1 starts from scratch anyway)")
    if pred == "cot_text":                           # the readable chain of thought has its own gate: the trace is readable, steerable and the accuracy is not given up
        stage_gates.require("cot_readout", [registry_path], how_to_run="sbatch eval_cot.sh (Logs/REASONING_COT_DESIGN.md)")
    if pred in ("trm_text", "trmvae_text"):          # v3: the phases after the arms continue from the architecture the matched evaluation chose
        stage_gates.require("reasoning_text", [registry_path], how_to_run="sbatch eval_reasoning_text.sh (the matched evaluation of the two arms; its record names the chosen architecture)")
    if _checkpoint_has_vae(registry_path):
        reasoning.set_vae(ReasoningVAEForStage(d_model, guided=_checkpoint_has_guided_vae(registry_path)).to(device))
    _load_tolerant(model.expert_registry, registry_path, device)
    print(f"[reasoning] expert registry warm-started from {os.path.basename(registry_path)}")
    for module, comp in ((model.combine, "combine"), (model.router, "router")):
        path = _find_best_or_latest(f"{pp}_{comp}")
        if path:
            _load_tolerant(module, path, device)
            print(f"[reasoning] {comp} warm-started from {os.path.basename(path)}")
    if ALIGNED_PREFIX and cfg.get("needs_aligned"):
        _load_aligned(model, device)


def _load_aligned(model, device):
    """ocr_reason's composite warm start (CHANGELOG_reasoning_to_text.md Round 10): the OCR stage ran from the chosen text architecture's weights but its registry holds no reasoning expert, so
    after the predecessor is loaded (reasoning expert, VAE, everything) the aligned run's combine, router and registry (text_output, eos; its keys overwrite those of the predecessor, the
    reasoning keys it lacks stay) are loaded over it. The stage's own gate ('ocr_stage': it reads pages) must have passed for exactly these three files."""
    files = {c: _find_best_or_latest(f"{ALIGNED_PREFIX}_{c}") for c in ("combine", "router", "expert_registry")}
    missing = [c for c, f in files.items() if f is None]
    if missing:
        raise RuntimeError(f"R2T_ALIGNED_PREFIX={ALIGNED_PREFIX!r}: no {ALIGNED_PREFIX}_{missing[0]}_(best|latest)_epoch_*.pt in {WEIGHTS_DIR}")
    stage_gates.require("ocr_stage", list(files.values()),
                        how_to_run=f"sbatch eval_ocr_docvqa.sh --stage-prefix {ALIGNED_PREFIX}  (needs OCR2T_STAGE_PREFIX={ALIGNED_PREFIX} in the environment)")
    for module, comp in ((model.combine, "combine"), (model.router, "router"), (model.expert_registry, "expert_registry")):
        _load_tolerant(module, files[comp], device)
        print(f"[reasoning] {comp} of the aligned OCR run {ALIGNED_PREFIX} loaded from {os.path.basename(files[comp])} (the reasoning expert keeps the predecessor's weights)")


def _frozen(encoder, half_precision, device, wrapper=None):
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return (wrapper or FrozenEncoderWrapper)(encoder, half_precision).to(device)


def build_model(device, d_model, half_precision, phase=None):
    phase = phase or PHASE
    apply_stage0_winner_env()
    from models.OverallModel import MultimodalModel
    from models.Encoders.TextEncoder import createTextEnc
    from models.Encoders.VisionEncoder import createVisionEncoder

    # text_only=False: unlike the other *_to_text.py scripts this one needs the reasoning expert.
    # R2T_SELECTOR=fixed: the same MultimodalModel with only the router swapped for Logic.FixedSequenceRouter (the educational agent;
    # CHANGELOG_Logic.md Round 2). Its registry then holds eos, text_output and reasoning (local_mem and internet_search are dropped, as
    # they are not used), exactly the registry OverallModel.createEducationalAgent builds, so checkpoints written here load into the agent.
    model = MultimodalModel(dim=d_model, text_only=False,
                            router_type="fixed_sequence" if SELECTOR == "fixed" else "learned").to(device)
    if SELECTOR == "fixed":
        for name, attr in (("local_mem", "local_mem_expert"), ("internet_search", "internet_search_expert")):
            model.remove_expert(name)
            if hasattr(model, attr):
                delattr(model, attr)
    mods = phase_modalities(phase)
    allow_random = os.environ.get("R2T_ALLOW_RANDOM_ENCODER", "0") == "1"

    # ---- Frozen text encoder (enc_pre.py's text_train stage) --------------- #
    raw_text = createTextEnc(dim=d_model).to(device)
    best_text = find_weights("text_encoder", "best") or find_weights("text_encoder", "latest")
    if best_text:
        raw_text.load_weights(best_text, map_location=device)
        print(f"[reasoning] frozen text encoder loaded from {os.path.basename(best_text)}")
    else:
        print("[reasoning] WARNING: no trained text encoder found in "
              f"{WEIGHTS_DIR}; using a randomly initialised (untrained) text encoder")
    frozen_text = _frozen(raw_text, half_precision, device, FrozenTextEncoderWrapper)
    model.encoder_registry.remove_encoder("text")
    model.encoder_registry.add_encoder("text", frozen_text)

    # ---- Frozen vision encoder (enc_pre.py's image_train stage), image phases only ---- #
    if "vision" in mods:
        raw_vision = createVisionEncoder(dim=d_model).to(device)
        best_vision = find_weights("image_encoder", "best") or find_weights("image_encoder", "latest")
        if best_vision:
            raw_vision.load_weights(best_vision, map_location=device)
            print(f"[reasoning] frozen vision encoder loaded from {os.path.basename(best_vision)}")
        elif allow_random:
            print("[reasoning] WARNING: no trained vision encoder; R2T_ALLOW_RANDOM_ENCODER=1, using an untrained one")
        else:
            raise RuntimeError(f"phase {phase} needs the frozen vision encoder (image_encoder_(best|latest)_epoch_*.pt from enc_pre.py's "
                               f"image_train stage) in {WEIGHTS_DIR}; none found. A random vision encoder would make the phase "
                               f"meaningless (R2T_ALLOW_RANDOM_ENCODER=1 overrides, for smoke tests only).")
        model.encoder_registry.remove_encoder("vision")
        model.encoder_registry.add_encoder("vision", _frozen(raw_vision, half_precision, device))
    else:
        # not used in this phase, and frozen like the others all the same: no gradient, and never in training mode
        unused = model.encoder_registry.get_encoder("vision")
        model.encoder_registry.remove_encoder("vision")
        model.encoder_registry.add_encoder("vision", _frozen(unused, half_precision, device))

    # ---- Frozen OCR encoder (enc_pre.py's ocr_train stage), phases with OCR rows or OCR replay ---- #
    if "ocr" in mods:
        from models.Encoders.OCREncoder import createOCREncoder
        raw_ocr = createOCREncoder(dim=d_model).to(device)
        best_ocr = find_weights(OCR_ENCODER_COMPONENT, "best") or find_weights(OCR_ENCODER_COMPONENT, "latest")
        if best_ocr:
            stage_gates.require("ocr_encoder", [best_ocr], how_to_run="sbatch ocr_read_pretrain.sh (its last step is the gate)")
            raw_ocr.load_weights(best_ocr, map_location=device)
            print(f"[reasoning] frozen OCR encoder loaded from {os.path.basename(best_ocr)}")
        elif allow_random:
            print("[reasoning] WARNING: no trained OCR encoder; R2T_ALLOW_RANDOM_ENCODER=1, using an untrained one")
        else:
            raise RuntimeError(f"phase {phase} needs the frozen OCR encoder ({OCR_ENCODER_COMPONENT}_(best|latest)_epoch_*.pt from ocr_read_pretrain.py) in {WEIGHTS_DIR}; none found "
                               f"(R2T_ALLOW_RANDOM_ENCODER=1 overrides, smoke tests only).")
        model.encoder_registry.add_encoder("ocr", _frozen(raw_ocr, half_precision, device))

    warm_start_model(model, device, phase, d_model)

    model.expert_registry.set_pipeline(text_encoder=frozen_text, combiner=model.combine, router=model.router)
    model = model.to(device)
    readout = bool(PHASES[phase].get("readout"))
    apply_recursion(model.expert_registry.get_expert("reasoning"), PHASES[phase].get("recursion") == "v2", PHASES[phase].get("context") == "tokens",
                    "cot" if readout else PHASES[phase].get("depth"), guide=readout)
    # only the depth-trained phases (trm2_text, trm3_text, trm3p_text); every other phase keeps the ACT loop
    model = model.to(device)          # again: whatever the settings above added (the context path) must be where the rest of the model is
    return model


# --------------------------------------------------------------------------- #
# Core forward helpers
# --------------------------------------------------------------------------- #
# T2T_DECODER_TOKEN_MEMORY=1 (read by the decoder factory as well): the state carries the encoder's token-level output as
# `state.token_memory`, as in text_to_text.encode_to_state. Off by default.
TOKEN_MEMORY = os.environ.get("T2T_DECODER_TOKEN_MEMORY", "0") == "1"


def encode_to_state(model, question, image_tensor=None):
    """Unlike the other *_to_text.py scripts' encode_to_state, this one also returns route_vec (needed for the selection loss) and
    supports an optional image. The image tensor carries `.modality` ("ocr" for document pages, "vision" otherwise, see
    _row_image_tensor) and goes through that encoder."""
    modality = getattr(image_tensor, "modality", "vision")
    encodings = model.encode(image_tensor, modality) if image_tensor is not None else []
    encodings = model.encode(question, "text", encodings)
    experts = getattr(getattr(model, "expert_registry", None), "experts", None)      # an nn.ModuleDict: `in` and indexing, no .get; a model without a registry (a stub) has no block to feed
    reasoning = experts["reasoning"] if experts is not None and "reasoning" in experts else None
    want_context = bool(reasoning is not None and getattr(reasoning, "context_enabled", False))
    if TOKEN_MEMORY or want_context:
        combined, _, _, memory = model.combine(encodings, return_memory=True)
    else:
        combined, _, _ = model.combine(encodings)
    route_vec, routed_state = model.router(combined)
    if TOKEN_MEMORY:
        routed_state.token_memory = memory
    if want_context:
        routed_state.context_tokens = memory          # for the reasoning block only: _apply_reasoning does not hand it on, so the decoder never sees it
    return route_vec, routed_state


def _apply_reasoning(reasoning_expert, state):
    """Run the reasoning expert on `state` and keep the token memory (if any) on the refined state."""
    memory = getattr(state, "token_memory", None)
    _, new_state = reasoning_expert(state)
    if memory is not None:
        new_state.token_memory = memory
    return new_state


def koleo_loss(embeddings, chunk_size=16, eps=1e-8):
    """Sablayrolles et al. 2018: encourages embeddings within a (small) batch to
    spread out uniformly via -log(distance to nearest neighbour). Computed in
    chunks of ``chunk_size`` (DINOv3's "small batches of 16"). Identical to
    enc_pre.py's koleo_loss (already validated there for the vision SSL
    pretraining pipeline) and text_to_text.py's (validated there against the
    real "always True" collapse -- see HYPERPARAMS["reward"]["koleo_coef"]'s
    comment) -- duplicated here rather than imported, matching this codebase's
    convention of each *_to_text.py script staying self-contained and
    independently launchable.

    Applied to combine/router's raw pooled output specifically (encode_to_state's
    own return value, before any reasoning-expert transformation) -- the exact
    component proven in text_to_text.py to collapse toward a near-identical
    direction across every input during real training, regardless of any
    decoder-side mechanism, unless directly regularized at the source."""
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


def teacher_forced_forward(expert, state, tgt_in):
    device = tgt_in.device
    T = tgt_in.size(1)
    emb = expert.token_embedding(tgt_in) * math.sqrt(expert.d_model)
    emb = emb + expert._sincos_pos_embed(T, device)
    tgt_mask = expert._causal_mask(T, device)
    weighted_h, ponder_cost = expert._recursive_decode(emb, state, None, tgt_mask)
    logits = expert.output_proj(weighted_h)
    return logits, ponder_cost


def deep_supervision_loss(text_expert, step_states, final_state, target_text, codec, device, label_smoothing=0.0):
    """Deep supervision of the recursion (Round 12; TRM's own training does the same): the decoder's answer cross-entropy when it reads the state after step k, for every step
    before the last (the last is supervised by the task loss itself), weighted by k so that later steps count more. It makes every recursive step produce a state the decoder can
    read, which is what lets the depth at inference differ from the depth in training. `step_states` is the list the module keeps when `keep_step_states` is set; None when there
    are fewer than two steps or nothing was kept."""
    if not step_states or len(step_states) < 2:
        return None
    tgt = codec.encode_target(target_text, device)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    memory = getattr(final_state, "token_memory", None)
    total, norm = 0.0, 0.0
    for k, h in enumerate(step_states[:-1], 1):
        if memory is not None:
            h.token_memory = memory
        logits, _ = teacher_forced_forward(text_expert, h, tgt_in)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=PAD_ID, label_smoothing=label_smoothing)
        total = total + k * ce
        norm += k
    return total / norm


def headline(chunk, max_tokens, sp):
    """(token ids, complete) of a chunk's headline: its first sentence, cut at a clause or a word boundary to at most max_tokens - 2 ids. complete=False when it was cut: such a target
    has no end-of-sentence token, so the decoder is never taught to stop in the middle of a thought."""
    limit = max(1, max_tokens - 2)
    first = re.split(r"(?<=[.!?])\s+|\n+", (chunk or "").strip(), maxsplit=1)[0].strip()
    ids = sp.encode_as_ids(first) if first else []
    if len(ids) <= limit:
        return ids, True
    clause = re.split(r"(?<=[,;:])\s+", first, maxsplit=1)[0]
    clause_ids = sp.encode_as_ids(clause)
    if clause_ids and len(clause_ids) <= limit:
        return clause_ids, False
    words = first.split()
    while len(words) > 1 and len(sp.encode_as_ids(" ".join(words))) > limit:
        words = words[:max(1, min(len(words) - 1, int(len(words) * 0.85)))]
    return sp.encode_as_ids(" ".join(words))[:limit], False


def thought_chunks(text, k):
    """The worked solution cut at sentence or line ends into exactly k contiguous chunks of about equal length (fewer only when there are fewer than k sentences). Unlike split_segments,
    which can return fewer chunks than asked even with enough sentences, so that a thought would silently repeat."""
    parts = [x.strip() for x in re.split(r"(?<=[.!?:;])\s+|\n+", text or "") if x and x.strip()]
    if len(parts) <= k:
        return parts
    out, i, left_len = [], 0, sum(len(x) for x in parts)
    for left in range(k, 1, -1):
        target, got, j = left_len / left, 0, i
        while j < len(parts) - (left - 1):                      # take at least one sentence and leave at least one for every later chunk
            got += len(parts[j])
            j += 1
            if got >= target:
                break
        out.append(" ".join(parts[i:j]))
        i, left_len = j, left_len - got
    out.append(" ".join(parts[i:]))
    return out


def thought_targets(row, n, sp, max_tokens=None):
    """The targets of the n thought steps of a row, [(ids, complete, text)], or [] when the row has no worked solution. Fewer chunks than steps: the last headline repeats."""
    if n < 1 or not row.get("trajectory"):
        return []
    out = []
    for chunk in thought_chunks(row_trajectory(row)[0], n):
        ids, complete = headline(chunk, max_tokens or COT_THOUGHT_TOKENS, sp)
        if ids:
            out.append((ids, complete, sp.decode_ids(ids)))
    if not out:
        return []
    return (out + [out[-1]] * n)[:n]


def thought_loss(text_expert, step_states, thoughts, final_state, device, label_smoothing=0.0):
    """Mean over the thought steps of the decoder's cross-entropy writing headline k from the state after step k (steps 1..K-1; step K is the answer, supervised by the task loss)."""
    if step_states is None or len(step_states) != len(thoughts) + 1:
        raise RuntimeError(f"the readout needs the state of each of the {len(thoughts) + 1} steps; got {None if step_states is None else len(step_states)} (keep_step_states and the fixed depth R2T_COT_STEPS)")
    memory = getattr(final_state, "token_memory", None)
    total = 0.0
    for target, h in zip(thoughts, step_states[:-1]):
        total = total + headline_loss(text_expert, h, target, memory, device, label_smoothing)
    return total / len(thoughts)


def headline_loss(text_expert, h, target, memory, device, label_smoothing=0.0):
    """The decoder's cross-entropy writing one headline `target` = (ids, complete, text) from the state `h`."""
    ids, complete, _ = target
    if memory is not None:
        h.token_memory = memory
    tgt = torch.tensor([[BOS_ID] + list(ids) + ([EOS_ID] if complete else [])], dtype=torch.long, device=device)
    logits, _ = teacher_forced_forward(text_expert, h, tgt[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=PAD_ID, label_smoothing=label_smoothing)


@torch.no_grad()
def guide_features(model, text):
    """[1, T, D]: the frozen text encoder's token features of a guide text; the reasoning block projects them itself."""
    return model.encoder_registry.get_encoder("text")(text).float()


def training_guides(model, thoughts, rng):
    """The guides of one training row: with probability R2T_COT_GUIDE_PROB the row is guided, each thought step then by its own headline with probability 0.5; None = no guide. The answer
    step is never guided."""
    if not thoughts or rng.random() >= COT_GUIDE_PROB:
        return None
    return [guide_features(model, t[2]) if rng.random() < 0.5 else None for t in thoughts] + [None]


class StepGuard:
    """The chain-of-thought run's protection against a non-finite update: one optimizer step on a nan gradient poisons every weight it touches (a local fit run lost its weights this way).
    ok() says whether to take the step; after `limit` refusals in a row the run stops."""
    def __init__(self, limit=20):
        self.limit, self.in_a_row, self.skipped = limit, 0, 0

    def ok(self, params, where, report=True):
        largest = [p.grad.detach().abs().max() for p in params if p.grad is not None]
        if not largest or bool(torch.isfinite(torch.stack(largest)).all()):
            self.in_a_row = 0
            return True
        self.in_a_row += 1
        self.skipped += 1
        if report:
            print(f"[reasoning] SKIPPED the optimizer step at {where}: a gradient is not finite ({self.skipped} skipped in this run)", flush=True)
        if self.in_a_row >= self.limit:
            raise RuntimeError(f"{self.limit} optimizer steps in a row had non-finite gradients; stopping (the checkpoints on disk are from before)")
        return False


def counter_guide(rows, rng, avoid, sp):
    """A headline of another row, (ids, complete, text), whose text is not `avoid`; None when a few draws find none."""
    for _ in range(8):
        other = rows[rng.randrange(len(rows))]
        if other.get("image") is not None:
            continue
        targets = thought_targets(other, COT_STEPS - 1, sp)
        if targets:
            drawn = targets[rng.randrange(len(targets))]
            if drawn[2] != avoid:
                return drawn
    return None


def counter_guide_loss(model, text_expert, routed, thoughts, rows, rng, sp, device, label_smoothing=0.0):
    """What makes the trace steerable: one thought step is guided by a headline that is NOT this row's and has to write that headline. `routed` is the state BEFORE the reasoning block.
    This is a second pass of the block and overwrites its step states: call it after the row's own readout has been scored. None when no other headline was found."""
    step = rng.randrange(len(thoughts))
    drawn = counter_guide(rows, rng, thoughts[step][2], sp)
    if drawn is None:
        return None
    block = model.expert_registry.get_expert("reasoning")
    block.set_step_guides([None] * step + [guide_features(model, drawn[2])])
    block.keep_step_states = True
    refined = _apply_reasoning(block, routed)
    return headline_loss(text_expert, block.last_step_states[step], drawn, getattr(refined, "token_memory", None), device, label_smoothing)


@torch.no_grad()
def decode_state(text_expert, state, max_len):
    gen, _ = text_expert.forward(state, max_length=max_len, top_k=1)
    return gen[0] if gen else ""


def cot_readout_rows():
    """The supervised rows with which RL keeps the readout alive: the text training rows that have a worked solution."""
    return [r for r in load_rows("v2:cot_text:train") if r.get("trajectory") and r.get("image") is None]


def cot_readout_backward(model, codec, device, rows, rng, batch, weight):
    """Answer + thought loss on `batch` of those rows, backpropagated ROW BY ROW (one row's graph at a time on the GPU), each scaled by weight / batch. For the RL stage, whose reward sees
    the answer only: without these the thoughts would drift into text that means nothing. Returns the mean unscaled loss, or None when no row had a headline."""
    block = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")
    losses = []
    for _ in range(batch):
        row = rows[rng.randrange(len(rows))]
        thoughts = thought_targets(row, COT_STEPS - 1, codec.sp)
        if not thoughts:
            continue
        route_vec, routed = encode_to_state(model, row["input"], None)
        guides = training_guides(model, thoughts, rng)
        if guides:
            block.set_step_guides(guides)
        block.keep_step_states = True
        state = _apply_reasoning(block, routed)
        answer_loss, _ = compute_task_loss(model, model.expert_registry, state, route_vec, row["target"], codec, device, HYPERPARAMS["reward"], 0.0, True)
        term = answer_loss + COT_THOUGHT_COEF * thought_loss(expert, block.last_step_states, thoughts, state, device)
        if rng.random() < COT_COUNTER_PROB:
            counter = counter_guide_loss(model, expert, routed, thoughts, rows, rng, codec.sp, device)
            if counter is not None:
                term = term + COT_THOUGHT_COEF * counter
        (term * (weight / batch)).backward()
        losses.append(float(term.detach()))
    return sum(losses) / len(losses) if losses else None


@torch.no_grad()
def validate_readout(model, codec, device, val_rows, sample_size=64):
    """How readable the thoughts are, on validation rows with a worked solution, unguided: the teacher-forced thought cross-entropy; the ROUGE-L of each decoded thought with its own
    headline and with another row's headline of the same step; and, over consecutive steps whose targets differ, the share whose decodes differ. Returns None without such rows."""
    block = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")
    pool = [r for r in val_rows if r.get("trajectory") and not r.get("text_replay") and r.get("image") is None]
    rows = sample_rows(pool, min(sample_size, len(pool)), seed=0) if pool else []
    keep, block.keep_step_states = block.keep_step_states, True
    was_training = model.training
    model.eval()
    ce, done = [], []
    sp = codec.sp
    for r in rows:
        thoughts = thought_targets(r, COT_STEPS - 1, sp)
        if not thoughts:
            continue
        _, state = _reasoned_state(model, r["input"], None, True)
        states = list(block.last_step_states)
        ce.append(float(thought_loss(expert, states, thoughts, state, device)))
        texts = [decode_state(expert, h, COT_THOUGHT_TOKENS) for h in states[:-1]]
        done.append((r, thoughts, texts, decode_state(expert, state, HYPERPARAMS["global"]["max_target_len"])))
    followed = []                                   # step 1 told another row's headline: does it read closer to that than to its own?
    for i, (r, thoughts, _, _) in enumerate(done):
        injected = done[(i + 1) % len(done)][1][0][2]
        if injected == thoughts[0][2]:
            continue
        block.set_step_guides([guide_features(model, injected)])
        _reasoned_state(model, r["input"], None, True)
        said = decode_state(expert, block.last_step_states[0], COT_THOUGHT_TOKENS)
        followed.append(rouge_l_f1(said, injected) > rouge_l_f1(said, thoughts[0][2]))
    block.keep_step_states = keep
    model.train(was_training)
    if not done:
        return None
    own, other, differ, pairs = [], [], 0, 0
    for i, (_, thoughts, texts, _) in enumerate(done):
        another = done[(i + 1) % len(done)][1]
        for k, text in enumerate(texts):
            own.append(rouge_l_f1(text, thoughts[k][2]))
            other.append(rouge_l_f1(text, another[k][2]))
        for k in range(len(texts) - 1):
            if thoughts[k][2] != thoughts[k + 1][2]:
                pairs += 1
                differ += texts[k] != texts[k + 1]
    r, _, texts, answer = done[0]
    sample = " | ".join(f"step {k + 1}: {display_text(t)[:90]!r}" for k, t in enumerate(texts))
    mean = lambda v: sum(v) / len(v)
    return {"thought_ce": mean(ce), "rouge_own": mean(own), "rouge_other": mean(other), "margin": mean(own) - mean(other), "distinct": (differ / pairs) if pairs else None, "rows": len(done),
            "followed": mean(followed) if followed else None,
            "sample": f"{display_text(r['input'])[:110]!r} -> {sample} | answer: {display_text(answer)[:60]!r}"}


def readout_line(info):
    if info is None:
        return " readout: no validation row has a worked solution"
    distinct = "n/a" if info["distinct"] is None else f"{info['distinct']:.2f}"
    followed = "n/a" if info.get("followed") is None else f"{info['followed']:.2f}"
    return (f" thought_ce={info['thought_ce']:.4f} readout rouge own={info['rouge_own']:.3f} other={info['rouge_other']:.3f} margin={info['margin']:+.3f} distinct_steps={distinct} "
            f"guide_followed={followed} (n={info['rows']})"
            + f"\n    [trace] {info['sample']}")


def selection_loss(model, route_vec, needs_reasoning):
    """Pulls route_vec closer to the correct expert's embedding, and (via
    the softmax's normalisation over every OTHER expert) further from every
    incorrect one -- exactly "closer if correct, further if incorrect" from
    the task spec, implemented as a standard cross-entropy over
    expert_registry.score(route_vec) (the similarity mechanism that already
    existed, see module docstring) against the row's known-correct expert
    index. Bypasses the non-differentiable hard-argmax select()/fuse_route()
    path entirely -- score() alone is what needs to be differentiable here."""
    registry = model.expert_registry
    scores = registry.score(route_vec)                      # [B, N]
    target_name = "reasoning" if needs_reasoning else "text_output"
    target_idx = registry.expert_names.index(target_name)
    target = torch.full((route_vec.size(0),), target_idx, dtype=torch.long, device=route_vec.device)
    return F.cross_entropy(scores, target)


def trajectory_imitation_loss(model, reasoning_state, trajectory_text, traj_answer,
                              gold_target, coefs, max_trajectory_len):
    """SRL supervised term. "Error checking for plain text is a
    straightforward comparison with ROUGE-L": traj_answer (Qwen's extracted
    final answer) vs. the gold target gates whether this trajectory is
    trusted at all -- a trajectory whose own final answer is wrong isn't
    something the model should imitate. "The given reasoning chain is
    processed through model's text encoder and compared with cosine
    similarity to internal hidden state": the chain text goes through the
    same frozen text encoder used everywhere else in this pipeline (not the
    full encode-and-route path -- just the raw encoder, to avoid mixing in
    the learned "text" modality embedding, which isn't part of what's being
    compared here), mean-pooled, and cosine-compared against the
    reasoning expert's own output state (also mean-pooled). Returns None
    when there's no trajectory to imitate, or it fails the quality gate --
    callers should skip this term entirely in that case, not treat None as
    zero (a genuinely absent term, not a zero-loss one)."""
    if not trajectory_text:
        return None
    quality = rouge_l_f1(traj_answer or "", gold_target)
    if quality < coefs["trajectory_quality_threshold"]:
        return None
    text_encoder = model.encoder_registry.get_encoder("text")
    chain_input = trajectory_text
    # Word-level truncation only (cheap, no tokenizer round-trip needed just
    # to bound the frozen encoder's input length) -- the encoder itself
    # handles arbitrary token counts, this just keeps the imitation pass
    # cheap on very long Qwen chains.
    chain_input = " ".join(chain_input.split()[:max_trajectory_len])
    chain_tokens = text_encoder(chain_input)         # [1, T, D]
    chain_repr = chain_tokens.mean(dim=1)             # [1, D]
    state_repr = reasoning_state.mean(dim=1)          # [1, D]
    sim = F.cosine_similarity(chain_repr, state_repr, dim=-1)
    return (1.0 - sim).mean()


def trajectory_decoder_loss(expert, state, trajectory_text, traj_answer, gold_target, codec, device, coefs, max_target_len):
    """Teacher-forced cross-entropy of the text decoder writing the worked solution from the reasoning-refined state (Round 5,
    reward.trajectory_decoder_coef). The same ROUGE gate as the imitation term decides whether the trajectory is trusted (a Qwen chain whose own
    answer is wrong is not taught). A trajectory that does not fit in `max_target_len` tokens (BOS and EOS included) is skipped, never cut: a cut
    target would teach the decoder to stop mid-solution. Returns None when the term does not apply to this row."""
    if not trajectory_text:
        return None
    if rouge_l_f1(traj_answer or "", gold_target) < coefs["trajectory_quality_threshold"]:
        return None
    ids = codec.sp.encode_as_ids(trajectory_text)
    if not ids or len(ids) + 2 > max_target_len:
        return None
    tgt = torch.tensor([[BOS_ID] + ids + [EOS_ID]], dtype=torch.long, device=device)
    logits, _ = teacher_forced_forward(expert, state, tgt[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=PAD_ID)


def compute_task_loss(model, expert_registry, state, route_vec, target_text, codec, device,
                      coefs, label_smoothing, needs_reasoning, trajectory_text=None,
                      traj_answer=None, max_trajectory_len=256):
    """Composite training objective. Unlike the other three *_to_text.py
    scripts' compute_task_loss, this one also folds in: the expert-selection
    loss (always), and -- only when the reasoning expert was actually used
    -- its ACT ponder cost ("number of iterations"), a flat "expert called"
    cost ("requiring experts called"), its VAE KL term (harmlessly 0 when no
    VAE is attached), and the SRL trajectory-imitation term (when a
    trajectory is available and passes its quality gate)."""
    expert = expert_registry.get_expert("text_output")
    tgt = codec.encode_target(target_text, device)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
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

    # Blank-answer / repetition penalties -- see text_to_text.py's
    # compute_task_loss for the full rationale (identical logic): both
    # computed from the same teacher-forced logits, no extra forward pass.
    eos_prob_at_start = probs[:, 0, EOS_ID]
    gold_not_empty = (tgt_out[:, 0] != EOS_ID).float()
    blank_penalty = (eos_prob_at_start * gold_not_empty).mean()

    repeat_prob = probs.gather(-1, tgt_in.unsqueeze(-1)).squeeze(-1)
    gold_is_repeat = (tgt_out == tgt_in).float()
    repetition_penalty = ((repeat_prob * (1 - gold_is_repeat)) * valid).sum() / valid.sum().clamp(min=1)

    loss = (
        coefs["task_loss_coef"] * ce
        + coefs["length_penalty_coef"] * length_term
        + coefs["ponder_cost_coef"] * ponder_term
        + coefs["brier_coef"] * brier
        + coefs["blank_answer_penalty_coef"] * blank_penalty
        + coefs["repetition_penalty_coef"] * repetition_penalty
        + (0.0 if SELECTOR == "fixed" else coefs["selection_coef"] * selection_loss(model, route_vec, needs_reasoning))
    )

    if needs_reasoning:
        reasoning_expert = expert_registry.get_expert("reasoning")
        reasoning_ponder = reasoning_expert.last_ponder_cost_raw.mean() / reasoning_expert.max_steps
        loss = loss + coefs["reasoning_ponder_coef"] * reasoning_ponder
        loss = loss + coefs["expert_call_coef"]
        if reasoning_expert.last_kl_loss_raw is not None:
            loss = loss + coefs["kl_coef"] * reasoning_expert.last_kl_loss_raw

    return loss, ce.detach().item()


# --------------------------------------------------------------------------- #
# Supervised/RL loss schedule (TRM + VAE stages only -- see
# HYPERPARAMS["reward"]'s "Supervised/RL loss schedule" comment for the full
# rationale). reasoning_rl_term reuses reasoning_rl's exact single-sample
# REINFORCE mechanism (sampled generation + compute_reward_metric + a
# moving-average baseline), just computed inline per training row instead of
# in its own separate stage.
# --------------------------------------------------------------------------- #
def _schedule_weights(global_step, total_steps, coefs):
    """Linearly interpolate (supervised_weight, rl_weight) by training
    progress -- p=0 at the very first step, p=1 once global_step reaches
    total_steps (and clamped there for any step beyond, in case of
    off-by-one rounding in total_steps' own estimate)."""
    p = min(1.0, global_step / max(1, total_steps))
    sup_w = coefs["supervised_coef_start"] + p * (coefs["supervised_coef_end"] - coefs["supervised_coef_start"])
    rl_w = coefs["rl_coef_start"] + p * (coefs["rl_coef_end"] - coefs["rl_coef_start"])
    return sup_w, rl_w


def reasoning_rl_term(expert, state, row):
    """Single-sample REINFORCE term for one training row: sample a
    generation from the current policy (gradients flow through its
    log-probability, not through the discrete sampling choice itself --
    the standard score-function estimator, identical to reasoning_rl's own
    usage), score it with the same task reward metric used everywhere else
    in this file, and return (reward, logprob) for the caller to combine
    with a baseline. Reward is a plain float (no grad needed on it) --
    only logprob needs to stay a tensor."""
    gen, _, logprob = expert.forward(
        state, max_length=HYPERPARAMS["global"]["max_target_len"], return_logprob=True,
    )
    pred = gen[0] if gen else ""
    reward = compute_reward_metric(row["source"], pred, row["target"], row.get("aux", ""))
    return reward, logprob.mean()


# --------------------------------------------------------------------------- #
# Self-correction: generate, intentionally corrupt, then train the model to
# catch its own mistake (see text_to_text.py's module docstring). Routes
# through the reasoning expert first when the row needs it, matching real
# inference behaviour.
# --------------------------------------------------------------------------- #
_DECOY_WORDS = ["wrong", "different", "unrelated", "incorrect", "mismatched"]


def corrupt_answer(text, rng):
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


def _reasoned_state(model, question, image_tensor, needs_reasoning):
    route_vec, state = encode_to_state(model, question, image_tensor)
    if needs_reasoning:
        state = _apply_reasoning(model.expert_registry.get_expert("reasoning"), state)
    return route_vec, state


def self_correct_step(model, codec, device, question, image_tensor, gold_answer,
                      needs_reasoning, coefs, rng):
    expert = model.expert_registry.get_expert("text_output")
    with torch.no_grad():
        _, state = _reasoned_state(model, question, image_tensor, needs_reasoning)
        gen_text, _ = expert.forward(state, max_length=HYPERPARAMS["global"]["max_target_len"])
        candidate = (gen_text[0] if gen_text else "").strip() or gold_answer

    corrupted = rng.random() < 0.5
    shown = corrupt_answer(candidate, rng) if corrupted else candidate
    verify_input = (
        f"Question: {question}\nProposed answer: {shown}\n"
        f"Is the proposed answer correct? Reply with exactly 'yes' or 'no'."
    )
    verify_target = "no" if corrupted else "yes"

    _, v_state = _reasoned_state(model, verify_input, image_tensor, needs_reasoning)
    route_vec, _ = encode_to_state(model, verify_input, image_tensor)
    loss, _ = compute_task_loss(
        model, model.expert_registry, v_state, route_vec, verify_target, codec, device,
        coefs, label_smoothing=0.0, needs_reasoning=needs_reasoning,
    )
    return loss


# --------------------------------------------------------------------------- #
# Validation (teacher-forced CE, drives checkpoint/valloss) + reward metrics
# (free-run generation, logging only)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def validate(model, codec, device, val_rows, coefs, sample_size, image_size):
    model.eval()
    rows = sample_rows(val_rows, min(sample_size, len(val_rows)), seed=0)
    total_ce, n = 0.0, 0
    for r in rows:
        needs_reasoning = row_needs_reasoning(r)
        image_tensor = _row_image_tensor(r, image_size, device)
        route_vec, state = _reasoned_state(model, r["input"], image_tensor, needs_reasoning)
        _, ce = compute_task_loss(model, model.expert_registry, state, route_vec, r["target"],
                                  codec.for_row(r) if hasattr(codec, "for_row") else codec, device, coefs,
                                  label_smoothing=0.0, needs_reasoning=needs_reasoning)
        total_ce += ce
        n += 1
    model.train()
    return total_ce / max(1, n)


@torch.no_grad()
def validate_trajectories(model, codec, device, val_rows, coefs, sample_size, image_size):
    """(mean teacher-forced cross-entropy of the decoder writing the worked solutions of up to `sample_size` validation rows, rows measured), or
    (None, 0) when no validation row has a usable trajectory. Reported only when reward.trajectory_decoder_coef > 0; it does not drive the
    checkpoint choice (val_loss still means the answer cross-entropy it always meant)."""
    model.eval()
    expert = model.expert_registry.get_expert("text_output")
    cap = HYPERPARAMS["global"]["max_trajectory_target_len"]
    total, n = 0.0, 0
    for r in val_rows:
        if n >= sample_size:
            break
        if not (row_needs_reasoning(r) or is_control()) or not r.get("trajectory"):
            continue
        text, answer = row_trajectory(r)
        image_tensor = _row_image_tensor(r, image_size, device)
        _, state = _reasoned_state(model, r["input"], image_tensor, row_needs_reasoning(r))
        ce = trajectory_decoder_loss(expert, state, text, answer, r["target"], codec, device, coefs, cap)
        if ce is not None:
            total += ce.item()
            n += 1
    model.train()
    return (total / n if n else None), n


@torch.no_grad()
def evaluate_rewards(model, val_rows, sample_size, seed, image_size, device):
    model.eval()
    expert = model.expert_registry.get_expert("text_output")
    rows = sample_rows(val_rows, min(sample_size, len(val_rows)), seed=seed)
    by_source = {}
    # Print one real (prediction, target) pair per source the first time
    # that source comes up this call -- see text_to_text.py's identical
    # addition for why: an aggregate reward stuck near 0 is ambiguous
    # (genuinely-hard task vs. degenerate generation) without actually
    # looking at what's being generated.
    logged_sources = set()
    for r in rows:
        needs_reasoning = row_needs_reasoning(r)
        image_tensor = _row_image_tensor(r, image_size, device)
        _, state = _reasoned_state(model, r["input"], image_tensor, needs_reasoning)
        # Greedy (top_k=1), not the default sampling used for training-time
        # exploration -- see text_to_text.py's evaluate_rewards for the full
        # rationale.
        gen, _ = expert.forward(state, max_length=HYPERPARAMS["global"]["max_target_len"],
                                top_k=1)
        pred = gen[0] if gen else ""
        reward = compute_reward_metric(r["source"], pred, r["target"], r.get("aux", ""))
        by_source.setdefault(r["source"], []).append(reward)
        if r["source"] not in logged_sources:
            logged_sources.add(r["source"])
            print(f"  [reward-sample] {r['source']}: pred={display_text(pred)!r} target={display_text(r['target'])!r} reward={reward:.3f}")
    model.train()
    return {s: sum(v) / len(v) for s, v in by_source.items()}


# --------------------------------------------------------------------------- #
# Optuna hyperparameter tuning -- ONE study, reused for both the TRM and VAE
# training stages (see module docstring).
# --------------------------------------------------------------------------- #
def _is_oom_error(e):
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(e, oom_cls):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def tune(device):
    import optuna

    print("\n===== TUNING: reasoning_to_text =====")
    ensure_dataset_ready()
    train_rows = load_rows(TRAIN_DIR)
    val_rows = load_rows(VAL_DIR)
    gcfg = HYPERPARAMS["global"]
    tune_train = sample_rows(train_rows, gcfg["tune_train_subset"], seed=1)
    tune_val = sample_rows(val_rows, gcfg["tune_val_subset"], seed=2)
    print(f"[data] tuning on {len(tune_train)} train / {len(tune_val)} val rows")

    codec = SpmCodec(max_len=gcfg["max_target_len"])
    space = HYPERPARAMS["search_space"]
    budget = HYPERPARAMS["tune_budget_batches"]
    d_model = gcfg["d_model"]
    image_size = gcfg["image_size"]
    coefs = HYPERPARAMS["reward"]

    os.makedirs(STUDY_DIR, exist_ok=True)
    study = optuna.create_study(
        study_name="reasoning_to_text",
        storage=f"sqlite:///{os.path.join(STUDY_DIR, 'reasoning_to_text.db')}",
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=0),
        load_if_exists=True,
    )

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
                needs_reasoning = row_needs_reasoning(row)
                image_tensor = _row_image_tensor(row, image_size, device)
                route_vec, state = _reasoned_state(model, row["input"], image_tensor, needs_reasoning)
                loss, _ = compute_task_loss(model, model.expert_registry, state, route_vec,
                                            row["target"], codec, device, coefs,
                                            hp["label_smoothing"], needs_reasoning)
                (loss / hp["batch_size"]).backward()
                accum += 1
                if accum == hp["batch_size"]:
                    optimizer.step()
                    optimizer.zero_grad()
                    accum = 0

            val_loss = validate(model, codec, device, tune_val, coefs,
                                sample_size=len(tune_val), image_size=image_size)
        except Exception as e:
            if not _is_oom_error(e):
                raise
            known_oom_batch_size = min(known_oom_batch_size or hp["batch_size"], hp["batch_size"])
            print(f"  trial {trial.number}: OOM at batch_size={hp['batch_size']} "
                  f"({e}); pruning this trial and continuing with the next one.")
            raise optuna.TrialPruned()
        finally:
            del model, optimizer
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"  trial {trial.number}: val_loss={val_loss:.4f}  hp={hp}")
        wandb_log({"tune/val_loss": val_loss, **{f"tune/{k}": v for k, v in hp.items()}})
        return val_loss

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
    out = os.path.join(STUDY_DIR, "reasoning_to_text_best_hparams.json")
    with open(out, "w") as f:
        json.dump(best_hp, f, indent=2)
    print(f"\nBest reasoning_to_text hyperparameters: {best_hp}")
    print(f"Saved to {out}")
    return best_hp


def load_best_hparams():
    path = os.path.join(STUDY_DIR, "reasoning_to_text_best_hparams.json")
    if os.path.isfile(path):
        with open(path) as f:
            hp = json.load(f)
        hp.setdefault("lr_min_scale", HYPERPARAMS["defaults"]["lr_min_scale"])
    else:
        if MIX == r2t_data.MIX_V3 and os.environ.get("R2T_ALLOW_DEFAULT_HP") != "1":
            raise RuntimeError(f"no tuned hyperparameters at {path}: the text arms and the control must train with the same ones, so run the tune stage of trm_text first "
                               f"(R2T_PHASE=trm_text, stage 'tune'). R2T_ALLOW_DEFAULT_HP=1 uses the defaults for every arm (tests only).")
        print("[train] no tuned hyperparameters found; using defaults")
        hp = dict(HYPERPARAMS["defaults"])
    hp.update(_HP_OVERRIDES)          # R2T_OVERRIDES 'hp.*' keys win over the tuned file and the defaults
    return hp


# --------------------------------------------------------------------------- #
# Full (resumable) training over the entire compiled dataset -- shared
# between the TRM stage (vae_enabled=False) and the VAE stage
# (vae_enabled=True); see module docstring for how the VAE stage warm-starts
# from the TRM stage's full checkpoint rather than just the reasoning
# expert's standalone weights.
# --------------------------------------------------------------------------- #
def train(device, vae_enabled, rank=0, world_size=1):
    from dist_utils import barrier, broadcast_parameters, is_main_process, rank0_first, sync_gradients

    is_distributed = world_size > 1
    main = is_main_process(rank)
    prefix = STAGE_PREFIX
    if main:
        print(f"\n===== TRAINING: reasoning_to_text (phase {PHASE}, {prefix}, vae={vae_enabled}, selector={SELECTOR}"
              + (", REASONING OFF: the decoder-only control" if is_control() else "")
              + (f", RECURSION v2: a fixed depth drawn from {(PHASE_CFG.get('depth') or (TRM_DEPTH, TRM_EVAL_DEPTH))[0][0]}-{(PHASE_CFG.get('depth') or (TRM_DEPTH, TRM_EVAL_DEPTH))[0][1]} per row in training, "
                 f"evaluation depth {(PHASE_CFG.get('depth') or (TRM_DEPTH, TRM_EVAL_DEPTH))[1]}, deep supervision weight {DEEP_SUP_COEF}" if PHASE_CFG.get("recursion") == "v2" else "")
              + (", CONTEXT TOKENS: the block also reads the question's token-level features" if PHASE_CFG.get("context") == "tokens" else "") + ") =====")
        checkpoint_space_preflight(WEIGHTS_DIR, CKPT_PREFLIGHT_GB)
    rank0_first(rank, world_size, ensure_dataset_ready)
    train_rows, n_own, n_replay = phase_train_rows()
    val_rows = load_rows(VAL_DIR)
    if main:
        print(f"[data] train rows: {n_own} own + {n_replay} replay | val rows: {len(val_rows)}")

    hp = load_best_hparams()
    if main:
        import hashlib
        _fp = hashlib.md5(json.dumps(hp, sort_keys=True, default=float).encode()).hexdigest()[:12]
        _rows_fp = hashlib.md5("\n".join(str(r.get("input", "")) for r in train_rows[:2000]).encode("utf-8", "replace")).hexdigest()[:12]
        print(f"[train] FINGERPRINT phase {PHASE} | hyperparameters {_fp} {json.dumps(hp, sort_keys=True, default=float)} | epochs {HYPERPARAMS['epochs']} | train rows {len(train_rows)} "
              f"(first 2000 inputs {_rows_fp}) | val rows {len(val_rows)}", flush=True)
    gcfg = HYPERPARAMS["global"]
    coefs = HYPERPARAMS["reward"]
    d_model = gcfg["d_model"]
    image_size = gcfg["image_size"]

    # The phase's character space, and a marker beside its weights so the next phase follows it (text_escape.py; Round 5).
    layer = text_layer()
    if main:
        marker = text_escape.write_marker(WEIGHTS_DIR, prefix, layer)
        print(f"[reasoning] text layer: {layer or 'off'}" + (f" (marker {os.path.basename(marker)} written beside the weights)" if marker else ""))

    # R2T_TEXT_REPLAY: long-form text rows of a text_to_text dataset, a new window of them every epoch, and clean validation rows of the same kind.
    base_train_rows, text_pools, text_total, text_caps = train_rows, None, 0, {}
    if TEXT_REPLAY:
        srcs = TEXT_REPLAY["sources"]
        raw_train = t2t_replay.read_rows(T2T_DATA_DIR, TEXT_REPLAY_TAG, "train", srcs, layer, meta=TEXT_REPLAY_META, per_source_cap=TEXT_REPLAY_POOL,
                                         seed=gcfg["seed"] + 4, prefix=TEXT_REPLAY_PREFIX)
        raw_val = t2t_replay.read_rows(T2T_DATA_DIR, TEXT_REPLAY_TAG, "val", srcs, layer, meta=TEXT_REPLAY_META, per_source_cap=None,
                                       seed=gcfg["seed"] + 5, prefix=TEXT_REPLAY_PREFIX)
        raw_train, raw_val = [text_replay_row(r) for r in raw_train], [text_replay_row(r) for r in raw_val]
        text_pools = t2t_replay.pools_for(raw_train, srcs, gcfg["seed"] + 2, prefix=TEXT_REPLAY_PREFIX)
        text_total = max(1, round(TEXT_REPLAY["fraction"] * n_own))
        extra_val, avail = t2t_replay.clean_val_rows(raw_train, raw_val, srcs, max(1, round(TEXT_REPLAY["fraction"] * len(val_rows))),
                                                     gcfg["seed"] + 3, prefix=TEXT_REPLAY_PREFIX)
        if not extra_val:
            raise RuntimeError("R2T_TEXT_REPLAY left no validation rows of the replay sources (every question also occurs in training)")
        val_rows = val_rows + extra_val
        text_caps = {TEXT_REPLAY_PREFIX + k: v for k, v in t2t_replay.target_caps(TEXT_REPLAY_META, srcs).items()}
        train_rows = base_train_rows + t2t_replay.rows_for_epoch(text_pools, text_total, 0)
        if main:
            shares = dict(zip(srcs, t2t_replay.split_evenly(text_total, len(srcs))))
            print(f"[data] R2T_TEXT_REPLAY={TEXT_REPLAY['fraction']} (tag {TEXT_REPLAY_TAG}): +{text_total} text_to_text rows per epoch {shares} "
                  f"(a new window of pools of {({k: len(v) for k, v in text_pools.items()})} each epoch), +{len(extra_val)} clean validation rows "
                  f"(available after the filter {avail}); target caps {text_caps}; train rows per epoch {len(train_rows)} | val rows {len(val_rows)}")

    model = build_model(device, d_model, gcfg["half_precision_encoder"])
    reasoning_expert = model.expert_registry.get_expert("reasoning")
    text_output = model.expert_registry.get_expert("text_output")
    codec = RowCodec(gcfg["max_target_len"], caps=text_caps)

    start_epoch, start_row, global_step = 0, 0, 0
    best_val = float("inf")
    # Moving-average baseline for the RL term's variance reduction (see
    # reasoning_rl_term) -- deliberately per-rank-local, never synced across
    # ranks, matching reasoning_rl's own stage-5 baseline (a small,
    # noise-reduction heuristic, not something requiring exact
    # cross-rank consistency).
    rl_baseline = 0.0
    # Read-only peek (see _peek_extra) -- just enough to decide whether this
    # stage already has progress to resume, *before* touching the model, so
    # the VAE-attach-before-load ordering constraint below can be honored.
    # build_model() already warm-started everything from the predecessor phase (and attached the VAE if that phase had one). A VAE
    # phase entered from a TRM-only phase gets its fresh VAE here; a resume of this very phase then loads its own checkpoint,
    # which includes the VAE parameters, over it.
    if vae_enabled and reasoning_expert.vae is None:
        reasoning_expert.set_vae(ReasoningVAEForStage(d_model, guided=(PHASE_CFG["vae"] == "guided")).to(device))

    optimizer = _build_optimizer(model, reasoning_expert, hp, vae_enabled)
    recursion_v2 = PHASE_CFG.get("recursion") == "v2"
    readout = bool(PHASE_CFG.get("readout"))                               # the readable chain of thought: per-step thought targets instead of deep supervision on the answer
    deep_sup = bool(recursion_v2 and DEEP_SUP_COEF > 0 and not readout)
    reasoning_expert.keep_step_states = deep_sup or readout               # the module keeps the state after every step only when the loop will supervise them
    n_evals = 0
    if main and readout:
        print(f"[reasoning] CHAIN OF THOUGHT (Logs/REASONING_COT_DESIGN.md): {COT_STEPS} steps per row; the decoder reads steps 1-{COT_STEPS - 1} as thoughts (the headline of each chunk of "
              f"the worked solution, at most {COT_THOUGHT_TOKENS} tokens, weight {COT_THOUGHT_COEF}) and step {COT_STEPS} as the answer; {COT_GUIDE_PROB:.0%} of rows get guides on some thought "
              f"steps, and on {COT_COUNTER_PROB:.0%} of rows a second pass tells one step another row's headline and trains it to say it; the block reads the question's tokens as context. Deep supervision on the answer and the whole-solution terms are off. Checkpoints are chosen on "
              f"answer CE + {COT_THOUGHT_COEF} x thought CE.", flush=True)
    if main and recursion_v2 and not readout:
        ds_note = (f"weight {DEEP_SUP_COEF} on the answer cross-entropy after every step before the last (not on replay rows)" if deep_sup else "off")
        (lo_, hi_), ev_ = PHASE_CFG.get("depth") or (TRM_DEPTH, TRM_EVAL_DEPTH)
        ctx_note = ("; the block ALSO reads the question's token-level features (the combine encoder's pre-pooling output) as context at every step, the decoder never does"
                    if PHASE_CFG.get("context") == "tokens" else "")
        print(f"[reasoning] recursion v2 (CHANGELOG_reasoning_to_text.md Rounds 12 and 15): the TRM block runs a fixed number of steps, drawn uniformly from {lo_}..{hi_} for every "
              f"training row, {ev_} in validation; no halting (the ACT head is not in the path); deep supervision {ds_note}{ctx_note}. Rows, start weights, hyper-parameters and the "
              f"other loss terms are arm A's.", flush=True)
    guided_vae = bool(vae_enabled and getattr(reasoning_expert.vae, "guided", False))
    if main and guided_vae:
        print(f"[reasoning] guided VAE (ReGuLaR-style, CHANGELOG_reasoning_to_text.md Round 10): the prior of step k is N(g(f_k), I), f_k = frozen text-encoder feature of the k-th segment of the "
              f"worked solution; the KL weight is reward.kl_coef = {HYPERPARAMS['reward']['kl_coef']}; rows without a worked solution and validation use no guide", flush=True)

    epochs = HYPERPARAMS["epochs"]
    batch_size = hp["batch_size"]
    usable_rows = len(train_rows) - (len(train_rows) % (batch_size * world_size))
    rows_per_rank = usable_rows // world_size
    n_opt_steps_per_epoch = max(1, rows_per_rank // batch_size)
    total_steps = n_opt_steps_per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(hp["warmup_steps"], total_steps, hp["lr_min_scale"]),
    )

    # ---- Resume from the latest checkpoint if present ---------------------- #
    # build_model() already warm-started combine/router/expert_registry from
    # whatever's on disk (preferring 'best'); the VAE-cold-start branch above
    # may have additionally warm-started them from the TRM stage. If this
    # stage's own expert_registry 'latest' tag carries an embedded
    # training-state payload, that means *this exact stage* has prior
    # progress to resume -- re-load combine/router/expert_registry from
    # their own 'latest' tag specifically (not whatever was picked above),
    # then restore the optimizer/RNG/counters.
    er_path, training_state = _load_weights_with_fallback(
        model.expert_registry, f"{prefix}_expert_registry", device)
    if training_state:
        for module, name in ((model.combine, f"{prefix}_combine"), (model.router, f"{prefix}_router")):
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
        # before this field existed.
        rl_baseline = training_state.get("rl_baseline", 0.0)
        for _ in range(global_step):
            scheduler.step()
        if _is_epoch_complete(er_path):
            start_epoch, start_row = training_state["epoch"] + 1, 0
        else:
            start_epoch, start_row = training_state["epoch"], training_state["batch"]
        if main:
            print(f"[resume] {os.path.basename(er_path)} -> epoch {start_epoch}, "
                  f"row {start_row}, step {global_step}")
    if is_distributed:
        broadcast_parameters(model.parameters(), src=0)
    barrier(is_distributed)

    # R2T_CKPT_EVERY / R2T_EVAL_EVERY (optimizer steps; unset = the values in HYPERPARAMS, a checkpoint every step and an evaluation every 300): a checkpoint is more
    # than a gigabyte written by rank 0 while the other ranks wait, and an evaluation is hundreds of rows on rank 0 alone, so at the size of the v2 mixes a longer
    # interval is the first knob for speed (a resume loses at most one interval).
    ckpt_every = _parse_nonneg_number("R2T_CKPT_EVERY", os.environ.get("R2T_CKPT_EVERY"), integer=True) or gcfg["checkpoint_every_batches"]
    eval_every = _parse_nonneg_number("R2T_EVAL_EVERY", os.environ.get("R2T_EVAL_EVERY"), integer=True) or gcfg["eval_every_batches"]
    if main:
        print(f"[reasoning] mix {MIX or 'v1 (the original mixes)'} | image input: " + (f"full size (longest side at most {FULL_RES_MAX_SIDE} px)" if FULL_RES
                                                                                     else f"{image_size} x {image_size} squash")
              + f" | checkpoint every {ckpt_every} step(s), evaluation every {eval_every} step(s)")
    self_correct_p = coefs["self_correct_prob"]
    val_sample = min(len(val_rows), 500)
    max_traj_len = gcfg["max_trajectory_len"]

    traj_dec_coef, traj_dec_prob = coefs["trajectory_decoder_coef"], coefs["trajectory_decoder_prob"]
    if readout:
        traj_dec_coef = 0.0          # the chain of thought supervises each step instead of one whole-solution write from the last state (also not computed for the validation report)
    traj_dec_cap = gcfg["max_trajectory_target_len"]
    if main and traj_dec_coef > 0:
        print(f"[reasoning] the decoder also writes the worked solutions: coefficient {traj_dec_coef}, on {traj_dec_prob:.0%} of the eligible rows, "
              f"trajectories of up to {traj_dec_cap} tokens (longer ones are skipped, never cut)")
    if main and HYPERPARAMS["decoder_lr_scale"] != 1.0:
        print(f"[reasoning] decoder learning rate x{HYPERPARAMS['decoder_lr_scale']}: {hp['learning_rate'] * HYPERPARAMS['decoder_lr_scale']:.3g} "
              f"(rest {hp['learning_rate']:.3g}; the reasoning core of a VAE phase keeps its own x{HYPERPARAMS['vae_lr_scale']})")

    def trajectory_val_note():
        """' traj_ce=3.41 (n=96)' when the decoder is trained to write worked solutions (else ''): the cross-entropy of that writing on validation rows."""
        if traj_dec_coef <= 0:
            return ""
        ce_traj, n_traj = validate_trajectories(model, codec, device, val_rows, coefs, 100, image_size)
        return f" traj_ce={ce_traj:.4f} (n={n_traj})" if ce_traj is not None else " traj_ce=n/a (no validation row has a usable trajectory)"

    model.train()
    step_guard = StepGuard() if readout else None
    for epoch in range(start_epoch, epochs):
        if text_pools:
            train_rows = base_train_rows + t2t_replay.rows_for_epoch(text_pools, text_total, epoch)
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
        epoch_started = time.time()

        for i in range(skip_to, len(order)):
            row = train_rows[order[i]]
            is_text_replay = bool(row.get("text_replay"))
            needs_reasoning = row_needs_reasoning(row)
            image_tensor = _row_image_tensor(row, image_size, device)

            route_vec, state = encode_to_state(model, row["input"], image_tensor)
            routed = state                          # before the reasoning block: the counter-guided pass of the chain of thought starts here
            thoughts = thought_targets(row, COT_STEPS - 1, codec.sp) if (readout and needs_reasoning and not is_text_replay) else []
            if needs_reasoning:
                if thoughts:
                    guides = training_guides(model, thoughts, rng)
                    if guides:
                        reasoning_expert.set_step_guides(guides)
                if guided_vae and not is_text_replay and row.get("trajectory"):
                    reasoning_expert.set_guide(segment_features(model, row_trajectory(row)[0], reasoning_expert.max_steps))
                state = _apply_reasoning(reasoning_expert, state)
                reasoning_expert.set_guide(None)

            supervised_loss, ce = compute_task_loss(model, model.expert_registry, state, route_vec,
                                                    row["target"], codec.for_row(row), device, coefs,
                                                    hp["label_smoothing"], needs_reasoning)

            # chain of thought: the state after step k must let the decoder write thought k (the states are read here, before any later call of the block overwrites them)
            thought_ce = None
            if thoughts:
                t_loss = thought_loss(text_output, reasoning_expert.last_step_states, thoughts, state, device, hp["label_smoothing"])
                supervised_loss = supervised_loss + COT_THOUGHT_COEF * t_loss
                thought_ce = float(t_loss)
                if rng.random() < COT_COUNTER_PROB:
                    counter = counter_guide_loss(model, text_output, routed, thoughts, train_rows, rng, codec.sp, device, hp["label_smoothing"])
                    if counter is not None:
                        supervised_loss = supervised_loss + COT_THOUGHT_COEF * counter

            # recursion v2: the decoder must also read the state after every step before the last (the last one is what compute_task_loss just supervised)
            if deep_sup and needs_reasoning and not is_text_replay:
                ds_loss = deep_supervision_loss(text_output, reasoning_expert.last_step_states, state, row["target"], codec.for_row(row), device, hp["label_smoothing"])
                if ds_loss is not None:
                    supervised_loss = supervised_loss + DEEP_SUP_COEF * ds_loss

            # the control (dec_text) keeps the decoder's worked-solution term, which teaches the DECODER, and drops the imitation of the trajectory, which is the reasoning module's own loss
            traj_text, traj_answer = row_trajectory(row) if ((needs_reasoning or is_control()) and row.get("trajectory") and not readout) else ("", "")
            if traj_text and needs_reasoning:
                traj_loss = trajectory_imitation_loss(
                    model, state, traj_text, traj_answer,
                    row["target"], coefs, max_traj_len,
                )
                if traj_loss is not None:
                    supervised_loss = supervised_loss + coefs["trajectory_coef"] * traj_loss

            # Round 5: the decoder writes the worked solution from the refined state. Outside the supervised/RL schedule (added to the loss below),
            # so that the long-form writing does not fade as the schedule moves from supervised to RL.
            traj_dec_loss = None
            if traj_dec_coef > 0 and traj_text and rng.random() < traj_dec_prob:
                traj_dec_loss = trajectory_decoder_loss(text_output, state, traj_text, traj_answer, row["target"], codec, device, coefs, traj_dec_cap)

            # A replayed text row is there to keep the decoder's long-form writing: it skips the self-correction step and the sampled-generation (RL)
            # term, whose 32-token generations and exact-match rewards are meaningless against a long target, and is not faded by the schedule.
            if not is_text_replay and rng.random() < self_correct_p:
                supervised_loss = supervised_loss + coefs["self_correct_coef"] * self_correct_step(
                    model, codec, device, row["input"], image_tensor,
                    row["target"], needs_reasoning, coefs, rng,
                )

            # Scheduled supervised/RL blend (see HYPERPARAMS["reward"]'s
            # schedule comment). advantage uses the baseline *before* this
            # row's update (matching reasoning_rl's own ordering) -- reward
            # and rl_baseline are plain floats, so none of this touches the
            # autograd graph; only logprob does.
            sup_w, rl_w = _schedule_weights(global_step, total_steps, coefs)
            if is_text_replay:
                loss = supervised_loss
            else:
                reward, logprob = reasoning_rl_term(text_output, state, row)
                pg_loss = -(reward - rl_baseline) * logprob
                momentum = coefs["rl_baseline_momentum"]
                rl_baseline = momentum * rl_baseline + (1 - momentum) * reward

                loss = sup_w * supervised_loss + rl_w * pg_loss
            if traj_dec_loss is not None:
                loss = loss + traj_dec_coef * traj_dec_loss

            (loss / batch_size).backward()
            accum += 1

            if accum == batch_size:
                # Anti-collapse regularizer (see koleo_loss/HYPERPARAMS["reward"]
                # ["koleo_coef"] and text_to_text.py's identical mechanism) --
                # pushes this batch's raw combine/router pooled output apart.
                # Each row's own state graph was already freed by its own
                # backward() call above (this loop does true per-row backward
                # accumulation, not a single batched forward/backward), so this
                # re-encodes the same batch_size rows just processed a second
                # time -- a cheap encode_to_state-only pass, not the full
                # reasoning-expert/decoder pipeline -- purely to get a live
                # graph for this term's gradient, which joins the same
                # optimizer step as everything already accumulated above.
                # Deliberately uses encode_to_state's raw output, not the
                # post-reasoning-expert state used above -- this targets
                # combine/router specifically, the exact component proven in
                # text_to_text.py to need it.
                koleo_rows = [train_rows[order[j]] for j in range(i - batch_size + 1, i + 1)]
                koleo_states = []
                for r in koleo_rows:
                    r_image = _row_image_tensor(r, image_size, device)
                    _, r_state = encode_to_state(model, r["input"], r_image)
                    koleo_states.append(r_state.mean(dim=1).squeeze(0))
                koleo_states = torch.stack(koleo_states, dim=0)
                koleo_val = koleo_loss(koleo_states)
                (coefs["koleo_coef"] * koleo_val).backward()

                sync_gradients(model.parameters(), world_size)                  # after this every rank holds the same gradients, so all decide alike
                if step_guard is None or step_guard.ok(model.parameters(), f"epoch {epoch} row {i}", main):
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum = 0
                batch_idx += 1
                global_step += 1

                if main and global_step % 50 == 0:
                    print(f"  e{epoch} row{i} step{global_step} "
                          f"source={row['source']} ce={ce:.4f} koleo={koleo_val.item():.4f} "
                          + (f"thought_ce={thought_ce:.4f} " if thought_ce is not None else "")
                          + f"lr={scheduler.get_last_lr()[0]:.2e}")
                    wandb_log({"train/ce_loss": ce, "train/lr": scheduler.get_last_lr()[0],
                              "epoch": epoch, "row": i})

                if main and global_step % eval_every == 0:
                    val = validate(model, codec, device, val_rows, coefs, val_sample, image_size)
                    info = validate_readout(model, codec, device, val_rows) if readout else None
                    select = val + (COT_THOUGHT_COEF * info["thought_ce"] if info else 0.0)
                    best_val = min(best_val, select)
                    rewards = evaluate_rewards(model, val_rows, sample_size=200,
                                               seed=global_step, image_size=image_size,
                                               device=device)
                    print(f"  [val] step {global_step}: val_loss={val:.4f} "
                          f"(best={best_val:.4f}) rewards="
                          f"{ {k: round(v, 3) for k, v in rewards.items()} }" + trajectory_val_note() + (readout_line(info) if readout else ""))
                    n_evals += 1
                    if readout and info and n_evals >= 3 and info["margin"] < 0.01:
                        print(f"  [warn] evaluation {n_evals}: the decoded thoughts are no closer to their own headline than to another row's (margin {info['margin']:+.3f}); "
                              f"if this holds, the readout is not being learned (Logs/REASONING_COT_DESIGN.md, reading C1)", flush=True)
                    wandb_log({"val/loss": val,
                              **({"val/thought_ce": info["thought_ce"], "val/readout_margin": info["margin"]} if info else {}),
                              **{f"val/reward_{k}": v for k, v in rewards.items()}})
                    save_checkpoint(prefix, model, optimizer, epoch, i + 1, global_step,
                                    best_val, val_loss=select, rl_baseline=rl_baseline)
                elif main and global_step % ckpt_every == 0:
                    save_checkpoint(prefix, model, optimizer, epoch, i + 1, global_step, best_val,
                                    rl_baseline=rl_baseline)

        barrier(is_distributed)
        start_row = 0
        if not main:
            continue
        spent, done_rows = max(1e-9, time.time() - epoch_started), len(order) - skip_to
        print(f"[epoch {epoch}] trained {done_rows} rows per rank in {spent / 60:.1f} min ({done_rows / spent:.1f} rows/s per rank, {world_size * done_rows / spent:.1f} rows/s overall; "
              f"includes the evaluations and checkpoints inside the epoch)")
        val = validate(model, codec, device, val_rows, coefs, val_sample, image_size)
        info = validate_readout(model, codec, device, val_rows) if readout else None
        select = val + (COT_THOUGHT_COEF * info["thought_ce"] if info else 0.0)
        best_val = min(best_val, select)
        rewards = evaluate_rewards(model, val_rows, sample_size=300, seed=epoch,
                                   image_size=image_size, device=device)
        print(f"[epoch {epoch}] val_loss={val:.4f} (best={best_val:.4f}) rewards={rewards}" + trajectory_val_note() + (readout_line(info) if readout else ""))
        wandb_log({"val/epoch_loss": val, "epoch": epoch})
        save_checkpoint(prefix, model, optimizer, epoch, len(order), global_step, best_val,
                        val_loss=select, epoch_complete=True, rl_baseline=rl_baseline)

    barrier(is_distributed)
    if not main:
        return
    # The embedded training-state payload is no longer needed now that this
    # stage has genuinely finished, so it's stripped from this stage's own
    # expert_registry tagged files (keeping the weights themselves). Unlike
    # the old wrapper scheme, the TRM stage's files never need to be kept
    # alive for the VAE stage's sake -- VAE cold-start reads TRM's plain
    # per-component files directly (see above), which persist regardless of
    # this stripping, so this can run immediately after either stage
    # finishes rather than being deferred until the VAE stage completes too.
    _require_last_checkpoint_saved()
    _strip_training_state(f"{prefix}_expert_registry")
    best_reasoning = find_weights(f"{prefix}_expert", "best")
    latest_reasoning = find_weights(f"{prefix}_expert", "latest")
    print(f"\n[done] reasoning_to_text ({prefix}) training complete.")
    print(f"[optimal weights] reasoning_expert -> {best_reasoning or latest_reasoning}")
    print(f"[latest weights] reasoning_expert -> {latest_reasoning}")


class ReasoningVAEForStage(nn.Module):
    """Thin re-export so train() doesn't need to reach into
    models.Experts.Reasoning's private-ish internals more than once --
    just constructs the real ReasoningVAE (guided=True: the ReGuLaR-style prior from the worked solution, Round 10)."""
    def __new__(cls, d_model, guided=False):
        from models.Experts.Reasoning import ReasoningVAE
        return ReasoningVAE(d_model, guided=guided)


def split_segments(text, k):
    """The worked solution cut into at most k contiguous segments of about equal length at sentence or line ends (ReGuLaR splits the chain into K segments; here K is the number of
    reasoning steps of the TRM). Fewer sentences than k give fewer segments; no text gives none."""
    parts = [x.strip() for x in re.split(r"(?<=[.!?:;])\s+|\n+", text or "") if x and x.strip()]
    if len(parts) <= k:
        return parts
    target, segs, cur, acc = sum(len(x) for x in parts) / k, [], [], 0.0
    for x in parts:
        cur.append(x)
        acc += len(x)
        if acc >= target and len(segs) < k - 1:
            segs.append(" ".join(cur))
            cur, acc = [], 0.0
    if cur:
        segs.append(" ".join(cur))
    return segs


@torch.no_grad()
def segment_features(model, text, k):
    """[1, n_segments, D]: the mean-pooled output of the FROZEN text encoder for each segment of the solution (the prior's input), or None when there is no text. The same encoder that
    reads the question; no gradient reaches it."""
    segs = split_segments(text, k)
    if not segs:
        return None
    encoder = model.encoder_registry.get_encoder("text")
    return torch.stack([encoder(seg).float().mean(dim=1).squeeze(0) for seg in segs]).unsqueeze(0)


def _build_optimizer(model, reasoning_expert, hp, vae_enabled):
    # decoder_lr_scale (Round 5, default 1.0 = the parameter groups below exactly as before): the text_output decoder alone trains at a fraction of the
    # learning rate, in a group of its own (appended last, so a run's groups are the same whenever it is resumed with the same setting).
    scale = HYPERPARAMS["decoder_lr_scale"]
    decoder_ids = {id(p) for p in model.expert_registry.get_expert("text_output").parameters()} if scale != 1.0 else set()
    if not vae_enabled or reasoning_expert.vae is None:
        if scale != 1.0:
            rest = [p for p in model.parameters() if p.requires_grad and id(p) not in decoder_ids]
            decoder = [p for p in model.parameters() if p.requires_grad and id(p) in decoder_ids]
            return torch.optim.AdamW([{"params": rest, "lr": hp["learning_rate"]}, {"params": decoder, "lr": hp["learning_rate"] * scale}],
                                     weight_decay=hp["weight_decay"])
        return torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=hp["learning_rate"], weight_decay=hp["weight_decay"],
        )
    # VAE stage: the reasoning core (trm/act/bar/memory_lookback) trains at
    # a "near frozen" fraction of the tuned LR -- the VAE bolts on and
    # learns at the full rate. See HYPERPARAMS["vae_lr_scale"].
    core_scale = 1.0 if MIX == r2t_data.MIX_V3 else HYPERPARAMS["vae_lr_scale"]       # v3: the core and the VAE are trained together from the start (no near-frozen core)
    vae_param_ids = {id(p) for p in reasoning_expert.vae.parameters()}
    reasoning_core_params = [
        p for p in reasoning_expert.parameters()
        if p.requires_grad and id(p) not in vae_param_ids
    ]
    vae_params = [p for p in reasoning_expert.vae.parameters() if p.requires_grad]
    # model.parameters() (unlike a manual per-child sum via named_children())
    # deduplicates shared parameters via its own internal memo set -- needed
    # here because model.memory and model.encoder_registry.encoders["memory"]
    # are literally the same object (see OverallModel.__init__), so a naive
    # per-child walk would double-count that submodule's params and the
    # optimizer would reject the resulting param groups as overlapping.
    reasoning_ids = {id(p) for p in reasoning_expert.parameters()}
    other_params = [p for p in model.parameters()
                    if p.requires_grad and id(p) not in reasoning_ids]

    if scale != 1.0:
        decoder_params = [p for p in other_params if id(p) in decoder_ids]
        other_params = [p for p in other_params if id(p) not in decoder_ids]
        return torch.optim.AdamW([
            {"params": other_params, "lr": hp["learning_rate"]},
            {"params": reasoning_core_params, "lr": hp["learning_rate"] * core_scale},
            {"params": vae_params, "lr": hp["learning_rate"]},
            {"params": decoder_params, "lr": hp["learning_rate"] * scale},
        ], weight_decay=hp["weight_decay"])
    return torch.optim.AdamW([
        {"params": other_params, "lr": hp["learning_rate"]},
        {"params": reasoning_core_params, "lr": hp["learning_rate"] * core_scale},
        {"params": vae_params, "lr": hp["learning_rate"]},
    ], weight_decay=hp["weight_decay"])


# --------------------------------------------------------------------------- #
# Stage 5: small RL fine-tune, no expert trajectories. Single-sample
# REINFORCE with a moving-average baseline -- "a small stage of RL", not a
# full PPO/GAE build-out. No Qwen dependency at all.
# --------------------------------------------------------------------------- #
def reasoning_rl(device, rank=0, world_size=1):
    from dist_utils import barrier, broadcast_parameters, is_main_process, rank0_first, sync_gradients
    rl_prefix = phase_prefix(PHASE)          # at call time: reasoning_rl (v1/v2), reasoning_rl_text or reasoning_rl_image (v3)

    is_distributed = world_size > 1
    main = is_main_process(rank)
    if main:
        print("\n===== TRAINING: reasoning_to_text (rl) =====")
        checkpoint_space_preflight(WEIGHTS_DIR, CKPT_PREFLIGHT_GB)

    if MIX:      # the v2 RL pool has its own text sets (r2t_data rl_text): build them if the launcher's --prepare_data_only step did not (the original path reuses vae_image's data)
        rank0_first(rank, world_size, ensure_dataset_ready)
    train_rows, _, _ = phase_train_rows()
    gcfg = HYPERPARAMS["global"]
    rl_cfg = HYPERPARAMS["rl"]
    if main:
        print(f"[reasoning] mix {MIX or 'v1 (the original mixes)'} | image input: " + (f"full size (longest side at most {FULL_RES_MAX_SIDE} px)" if FULL_RES
                                                                                     else f"{gcfg['image_size']} x {gcfg['image_size']} squash") + f" | {len(train_rows)} rows in the pool")
    image_size = gcfg["image_size"]
    if main:       # the character space of the weights this stage writes (text_escape.py, Round 5); no text replay in this stage (see the docstring)
        text_escape.write_marker(WEIGHTS_DIR, rl_prefix, text_layer())

    model = build_model(device, gcfg["d_model"], gcfg["half_precision_encoder"])
    reasoning_expert = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")

    # build_model() warm-started everything from the vae_image phase (reasoning expert, VAE, text_output, combine, router).
    # a VAE only where the phase has one: the original `rl` phase (v1/v2) always did and still does; v3 rl_text has the chosen architecture's, which build_model has already loaded with the
    # weights. The TRM arm has none, and a randomly initialised one attached here would have perturbed the pretrained block before RL began (found 2026-11-30 reading this path for the first run).
    if PHASE_CFG.get("vae") and reasoning_expert.vae is None:
        reasoning_expert.set_vae(ReasoningVAEForStage(gcfg["d_model"], guided=(PHASE_CFG["vae"] == "guided")).to(device))

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=rl_cfg["learning_rate"],
    )

    # one file name for the RL stage of either kind of block, and loading tolerates missing or extra weights: never continue one kind from the other's files
    own = find_weights(f"{rl_prefix}_expert_registry", "latest")
    own_kind = _checkpoint_has_guidance(own) if own else None
    if own_kind is not None and own_kind != bool(PHASE_CFG.get("readout")):
        raise RuntimeError(f"{os.path.basename(own)} in {WEIGHTS_DIR} comes from an RL run of the other kind of block ({'with' if own_kind else 'without'} the chain of thought). "
                           f"Move the {rl_prefix}_* files aside first.")
    er_path, training_state = _load_weights_with_fallback(
        model.expert_registry, f"{rl_prefix}_expert_registry", device)
    start_iter, baseline = 0, 0.0
    if training_state:
        for module, name in ((model.combine, f"{rl_prefix}_combine"), (model.router, f"{rl_prefix}_router")):
            _load_weights_with_fallback(module, name, device)
        optimizer.load_state_dict(training_state["optimizer_state"])
        torch.set_rng_state(training_state["rng"].cpu())
        start_iter = training_state["epoch"]     # reuses the "epoch" field as the RL iteration counter
        baseline = training_state.get("best_val_loss", 0.0)
        if main:
            print(f"[resume] {os.path.basename(er_path)} -> RL iter {start_iter}, "
                  f"baseline={baseline:.3f}")
    if is_distributed:
        broadcast_parameters(model.parameters(), src=0)
    from dist_utils import barrier as _barrier
    _barrier(is_distributed)

    codec = SpmCodec(max_len=gcfg["max_target_len"])
    rng = random.Random(gcfg["seed"] + rank)
    momentum = rl_cfg["baseline_momentum"]

    readout_rows = []
    if PHASE_CFG.get("readout") and COT_RL_COEF > 0:
        readout_rows = cot_readout_rows()
        if not readout_rows:
            raise RuntimeError("RL on the chain of thought keeps the readout alive with rows that have worked solutions and found none in the text data: build it "
                               "(R2T_MIX=v3 R2T_PHASE=cot_text sbatch reasoning_prepare_data.sh)")
        if main:
            print(f"[reasoning] RL with the chain of thought: every iteration also trains answer + thoughts on {rl_cfg['batch_size']} rows with worked solutions ({len(readout_rows)} available), "
                  f"weight {COT_RL_COEF} (R2T_COT_RL_COEF)", flush=True)

    model.train()
    step_guard = StepGuard() if readout_rows else None
    for it in range(start_iter, rl_cfg["iters"]):
        optimizer.zero_grad()
        batch_reward, batch_logprob, batch_pooled_state = [], [], []
        for _ in range(rl_cfg["batch_size"]):
            row = train_rows[rng.randrange(len(train_rows))]
            needs_reasoning = row_needs_reasoning(row)
            image_tensor = _row_image_tensor(row, image_size, device)
            # Inlines _reasoned_state's logic (rather than calling it directly)
            # to keep a handle on encode_to_state's raw output specifically --
            # see koleo_loss's docstring for why this targets combine/router's
            # output rather than the post-reasoning-expert state used below.
            # No extra forward pass: this loop's own graphs stay live until the
            # single pg_loss.backward() call below (unlike train()'s per-row
            # immediate-backward loop, which needs a separate re-encode for
            # the same regularizer).
            _, raw_state = encode_to_state(model, row["input"], image_tensor)
            batch_pooled_state.append(raw_state.mean(dim=1).squeeze(0))
            state = raw_state
            if needs_reasoning:
                state = _apply_reasoning(reasoning_expert, state)
            gen, _, logprob = expert.forward(
                state, max_length=gcfg["max_target_len"], return_logprob=True,
            )
            pred = gen[0] if gen else ""
            reward = compute_reward_metric(row["source"], pred, row["target"], row.get("aux", ""))
            batch_reward.append(reward)
            batch_logprob.append(logprob)

        rewards_t = torch.tensor(batch_reward, device=device, dtype=torch.float32)
        logprob_t = torch.cat(batch_logprob)
        advantage = rewards_t - baseline
        # REINFORCE: maximise E[advantage * logprob] == minimise -E[...]
        pg_loss = -(advantage.detach() * logprob_t).mean()
        # Anti-collapse regularizer (see koleo_loss/HYPERPARAMS["rl"]["koleo_coef"]).
        koleo = koleo_loss(torch.stack(batch_pooled_state, dim=0))
        total_loss = pg_loss + rl_cfg["koleo_coef"] * koleo
        total_loss.backward()
        # after the policy rows' graphs are freed: the supervised rows add their gradients one at a time
        readout_ce = cot_readout_backward(model, codec, device, readout_rows, rng, rl_cfg["batch_size"], COT_RL_COEF) if readout_rows else None
        sync_gradients(model.parameters(), world_size)
        if step_guard is None or step_guard.ok(model.parameters(), f"rl iteration {it + 1}", main):
            optimizer.step()

        baseline = momentum * baseline + (1 - momentum) * rewards_t.mean().item()

        if main and (it + 1) % 50 == 0:
            print(f"  [rl] iter {it + 1}/{rl_cfg['iters']} "
                  f"mean_reward={rewards_t.mean().item():.3f} baseline={baseline:.3f} "
                  f"pg_loss={pg_loss.item():.4f} koleo={koleo.item():.4f}" + (f" readout_loss={readout_ce:.4f}" if readout_ce is not None else ""))
            # Same visibility as evaluate_rewards' sample logging -- `row`/
            # `pred` here are just whatever the inner loop last processed
            # this iter, cheap to reuse rather than a dedicated extra pass.
            print(f"  [reward-sample] {row['source']}: pred={pred!r} target={row['target']!r} "
                 f"reward={reward:.3f}")
            wandb_log({"rl/mean_reward": rewards_t.mean().item(), "rl/baseline": baseline,
                      "rl/pg_loss": pg_loss.item(), "rl/iter": it})

        if main and ((it + 1) % 50 == 0 or it + 1 == rl_cfg["iters"]):
            # (the last iteration is saved too, so a run whose length is not a multiple of 50 still leaves final weights)
            # No val_loss metric exists for the RL stage, so only ever a
            # "latest" tag gets written -- see save_checkpoint's docstring
            # for why the training-state payload only ever belongs on
            # 'latest' anyway (there's no meaningful "best optimizer
            # state"). combine/router now get their own standalone files
            # here too (previously missing -- build_model()'s _warm_start
            # already looked for reasoning_rl_combine/reasoning_rl_router
            # first and was silently falling through to the VAE stage's
            # files every time).
            training_state = {
                "optimizer_state": optimizer.state_dict(),
                "epoch": it + 1, "batch": 0, "global_step": it + 1,
                "best_val_loss": baseline, "rng": torch.get_rng_state(),
            }
            os.makedirs(WEIGHTS_DIR, exist_ok=True)
            try:
                rp = weight_path(f"{rl_prefix}_expert", "latest", it + 1, 0, epoch_complete=False)
                tp = weight_path(f"{rl_prefix}_text_output", "latest", it + 1, 0, epoch_complete=False)
                cp = weight_path(f"{rl_prefix}_combine", "latest", it + 1, 0, epoch_complete=False)
                rtp = weight_path(f"{rl_prefix}_router", "latest", it + 1, 0, epoch_complete=False)
                erp = weight_path(f"{rl_prefix}_expert_registry", "latest", it + 1, 0, epoch_complete=False)

                reasoning_expert.store_weights(WEIGHTS_DIR, os.path.basename(rp))
                expert.store_weights(WEIGHTS_DIR, os.path.basename(tp))
                model.combine.store_weights(WEIGHTS_DIR, os.path.basename(cp))
                model.router.store_weights(WEIGHTS_DIR, os.path.basename(rtp))
                model.expert_registry.store_weights(
                    WEIGHTS_DIR, os.path.basename(erp), extra=training_state,
                )

                _prune_other_tagged_files(f"{rl_prefix}_expert", "latest", rp)
                _prune_other_tagged_files(f"{rl_prefix}_text_output", "latest", tp)
                _prune_other_tagged_files(f"{rl_prefix}_combine", "latest", cp)
                _prune_other_tagged_files(f"{rl_prefix}_router", "latest", rtp)
                _prune_other_tagged_files(f"{rl_prefix}_expert_registry", "latest", erp)
            except (RuntimeError, OSError) as e:
                suffix = _checkpoint_failed(e, f"RL iteration {it + 1}")
                print(f"[checkpoint] RL checkpoint save failed at iter {it + 1} even "
                      f"after retries ({e}); skipping this checkpoint and continuing "
                      f"training -- will try again at the next interval." + suffix)
            else:
                _checkpoint_ok()

    _barrier(is_distributed)
    if not main:
        return
    _require_last_checkpoint_saved()
    _strip_training_state(f"{rl_prefix}_expert_registry")
    print("\n[done] reasoning_to_text (rl) training complete.")
    latest_reasoning = find_weights(f"{rl_prefix}_expert", "latest")
    print(f"[final weights] reasoning_expert -> {latest_reasoning}")


# --------------------------------------------------------------------------- #
# Stage driver
# --------------------------------------------------------------------------- #
def run_stages(args, device, rank=0, world_size=1):
    """Runs the next unfinished stage of the selected phase (R2T_PHASE), then stops for review; resubmit to continue. A phase whose
    predecessor has not finished its training stage is refused."""
    from dist_utils import barrier, is_main_process

    is_distributed = world_size > 1
    main = is_main_process(rank)
    progress = load_progress()
    if main:
        print(f"\n[phase] {PHASE}: stages {list(PHASE_CFG['stages'])}, done {progress['completed']}, "
              f"predecessor {PHASE_CFG['predecessor']}, selector {SELECTOR}")

    if PHASE_CFG.get("ready") is False:
        raise RuntimeError(f"phase {PHASE} is defined but not wired yet: its warm start combines the image stage's combine/router/decoder with the reasoning expert of rl_text "
                           f"(CHANGELOG_reasoning_to_text.md Round 10, 'not built'); it is built when the image stage has run.")
    if PHASE_CFG.get("vae") == "guided" and not GUIDED_VAE_IMPLEMENTED:
        raise RuntimeError(f"phase {PHASE} trains the ReGuLaR-style guided VAE, which is not implemented in this version of the script yet (CHANGELOG_reasoning_to_text.md Round 10).")
    if PHASE_CFG.get("needs_arch") and ARCH is None:
        raise RuntimeError(f"phase {PHASE} continues from the architecture you pick after comparing the two text arms: set R2T_ARCH=trm or R2T_ARCH=trmvae "
                           f"(the same value in every later phase).")
    if PHASE_CFG.get("needs_aligned") and not ALIGNED_PREFIX:
        raise RuntimeError(f"phase {PHASE} continues from the OCR stage that was run from the chosen architecture's weights: set R2T_ALIGNED_PREFIX to that run's prefix "
                           f"(OCR2T_STAGE_PREFIX, for example ocr3t); the OCR stage must have passed its gate 'ocr_stage' (sbatch eval_ocr_docvqa.sh --stage-prefix ...).")
    if not COLD_START and not predecessor_complete(PHASE):
        raise RuntimeError(f"phase {PHASE} continues from phase {PHASE_CFG['predecessor']}, whose training stage has not finished "
                           f"({phase_progress_path(PHASE_CFG['predecessor'])}). Run R2T_PHASE={PHASE_CFG['predecessor']} first "
                           f"(R2T_COLD_START=1 overrides).")

    for stage in PHASE_CFG["stages"]:
        if stage in progress["completed"]:
            continue
        if stage == "traj_gen":
            if main:
                generate_trajectories(device)
                mark_stage_done("traj_gen")
            barrier(is_distributed)
            if main:
                print("\n*** Stage 'traj_gen' complete. Stopping for review. Re-submit the job to continue. ***")
            return
        if stage == "tune":
            if main:
                init_wandb(args.wandb_key, f"{PHASE}_tune")
                tune(device)
                mark_stage_done("tune")
                finish_wandb()
                print("\n*** Stage 'tune' complete. Stopping for review. Re-submit the job to continue with training. ***")
            barrier(is_distributed)
            return
        if stage == "train":
            if main:
                init_wandb(args.wandb_key, f"{PHASE}_train")
            if PHASE in RL_PHASES:
                reasoning_rl(device, rank=rank, world_size=world_size)
            else:
                train(device, vae_enabled=PHASE_CFG["vae"], rank=rank, world_size=world_size)
            if main:
                mark_stage_done("train")
                finish_wandb()
            barrier(is_distributed)
            return

    if main:
        print(f"\nAll stages of phase {PHASE} complete.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Reasoning-expert fine-tuning.")
    p.add_argument("--token", default="_", help="Hugging Face token.")
    p.add_argument("--wandb_key", default="_", help="Weights & Biases API key.")
    p.add_argument("--prepare_data_only", action="store_true",
                   help="Compile + split the dataset, then exit.")
    p.add_argument("--reset_progress", action="store_true",
                   help="Clear stage progress (does not delete weights/data).")
    return p.parse_args()


def main():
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
