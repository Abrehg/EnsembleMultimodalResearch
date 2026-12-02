"""
OCR-to-text fine-tuning for the ensemble multimodal research model.

Overview
--------
This script pairs two encoders pretrained *in isolation* by enc_pre.py --
the frozen OCR encoder (``ocr_train`` stage) and the frozen text encoder
(``text_train`` stage) -- into a document-QA fine-tuning task: "ocr" modality
(a rendered document page) plus "text" modality (a question about it) are
encoded, combined, routed, and decoded through the project's ``TextOutput``
expert, mirroring text_to_text.py's reward/loss machinery exactly, just with
a second frozen encoder feeding the combine stage. This is deliberately a
*separate* script from both enc_pre.py (which never pairs the OCR encoder
into anything -- see its module docstring) and text_to_text.py -- run this
one after text_to_text.py, once both frozen encoders it depends on exist.

Pipeline (staged; stops for review after the tuning stage, like text_to_text.py):

    1. tune  -> Optuna search for training hyperparameters (on a small
                subset of the compiled data), then exit(0) for review.
    2. train -> full resumable training run over the entire compiled
                dataset, with checkpoints after every optimizer step and
                after every completed epoch.

Data pipeline (arrow dataset on scratch, not CSV)
---------------------------------------------------
Unlike text_to_text.py's rows (pure text -> a CSV is the natural format),
every row here also carries a document *image*, so the compiled dataset is
a HuggingFace ``datasets.Dataset`` (arrow format, handles embedded images
natively) saved via ``save_to_disk``/loaded via ``load_from_disk`` instead
of a CSV -- same "compile once, shuffle, then split into train/val" shape
as text_to_text.py, just the right storage format for this data type. Each
row is ``{input, target, source, aux, image}``: ``input`` is the question,
``target`` the primary answer, ``aux`` the pipe-joined alternate answers
(DocVQA questions commonly have several valid phrasings -- see
``compute_reward_metric``), ``image`` the document page.

Source: DocVQA (``DOCVQA_HF``) -- real document images with question/answer
pairs (see OCR_Encoding_Expert_Methodology.md's Dataset Composition section,
which references the same corpus). Loaded defensively: if it cannot be
fetched, compilation fails loudly rather than silently training on nothing,
since (unlike text_to_text.py's six independent sources) there is only one
source here.

Reward/loss machinery, checkpoint naming and finalize-best-and-latest
cleanup, resumability, and the incremental warmup-then-cosine LR schedule
are all identical in spirit to text_to_text.py (see that file's module
docstring for the full reasoning) -- duplicated here rather than imported,
matching this project's established "self-contained scripts" convention
(enc_pre.py and text_to_text.py already duplicate this same machinery
between themselves rather than sharing a common module).

At the end of training the script prints the located best ``ocr2t_text_output``
file explicitly.

Position in the pipeline (CHANGELOG_ocr_to_text.md, Round 1)
------------------------------------------------------------
text_to_text (stage 1, stage 2)  ->  ocr_to_text  ->  reasoning_to_text (trm_text, trm_ocr, vae_text, vae_image, rl).
The model learns to use a document page together with a question to write the answer BEFORE the reasoning expert is trained, so the
reasoning phases start from a model that already reads OCR input. Run as part of that chain, the script starts from the finished
text_to_text weights instead of from scratch and mixes text_to_text rows back in so the text answers are not forgotten. All of it is
opt-in; with none of these set the script behaves as before:

    OCR2T_INIT_PREFIX=t2t_stage2_long_p1   start combine, router and the expert registry (the text_output decoder) from this text_to_text
                                           run; applies the stage-0 winner's decoder configuration first so the weights load strictly.
                                           Used only while no ocr2t_* weights exist (a resume continues from its own); a missing file stops
                                           the run.
    OCR2T_REPLAY=0.5                       every epoch also trains on 0.5 x (the DocVQA training rows) text rows from the text_to_text
                                           dataset (a new window of them each epoch, split evenly between OCR2T_REPLAY_SOURCES, default all
                                           six sources), and validation gets the same share of text rows whose question is not in the
                                           text_to_text training rows. OCR2T_T2T_DATA_DIR / OCR2T_REPLAY_TAG (default "long") say where.
    OCR2T_OVERRIDES='{"epochs": 3, "hp.learning_rate": 1e-4, "global.eval_every_batches": 100}'
    OCR2T_SCRATCH_DIR / OCR2T_STATE_DIR / OCR2T_WEIGHTS_DIR   move the dataset, the progress and study files, and the weights (mock runs).
The next stage starts from this one's output:  R2T_INIT_PREFIX=ocr2t R2T_PHASE=trm_text sbatch reasoning_to_text.sh

Round 4 additions (CHANGELOG_ocr_to_text.md; all opt-in, none changes a command that worked before):

    The text layer (text_escape.py). Weights that text_to_text.py trained under T2T_TEXT_ESCAPE=1 (the wide-full decoder cf) write the characters the
    tokenizer lacks as `@` + a letter, and a marker file `<prefix>_text_escape.json` beside them. Unset, this stage reads the marker of the weights it
    starts from (its own ocr2t_* when it has some, else OCR2T_INIT_PREFIX's) and puts its questions, answers and aliases in the same character space; it writes
    its own marker `ocr2t_text_escape.json` so the reasoning stage adopts it in turn. OCR2T_TEXT_ESCAPE=0 or 1 (and OCR2T_TEXT_ESCAPE_DIGITS=1) state it
    explicitly; a value that contradicts the starting weights stops the run. Starting from weights without a marker (p1) nothing changes.
    Text replay of the wide dataset.  OCR2T_REPLAY_TAG=wide-full OCR2T_REPLAY_SOURCES=old,wide  mixes the long-form text rows of that dataset in (worked
    solutions, explanations, summaries; `old` = the six base sources, `wide` = the wide sources whose card license the build accepted without a
    switch; a source that needed a switch is replayed only when named). Their targets keep their own token caps (up to 512), not the 32 of a page answer.
    OCR2T_REPLAY_POOL=20000 bounds the rows kept per source in memory. Replayed rows are converted to this stage's character space.
    OCR2T_OVERRIDES='{"reward.koleo_coef": 1.0}'  adds the state-diversity (KoLeo) term of text_to_text.py and reasoning_to_text.py to this stage, on the
    pooled states of each batch (default 0 = off). It costs one more encoding of the batch's rows per optimizer step.

Round 6 additions (CHANGELOG_ocr_to_text.md; all opt-in and off by default: with none of them set the stage reads the DocVQA validation split exactly as before)
-----------------------------------------------------------------------------------------------------------------------------------------------------------

    OCR2T_DOCVQA_TRAIN=1   adds the 39,463 DocVQA training questions (the `train-*.parquet` shards of lmms-lab/DocVQA, which the repository's card does not
                           declare, so load_dataset cannot see them). The official validation split (5,349 questions) becomes the validation set; training
                           pages that also occur in it are dropped. Without it, the validation split is divided by document into training and validation
                           rows as before (only with another option below).
    OCR2T_CORD=1           adds receipts (naver-clova-ix/cord-v2, CC BY 4.0): up to 5 generated questions per receipt (the total, subtotal, tax, cash,
                           change, the first item, the price of an item whose name is unique on the receipt) answered with the printed strings. The
                           dataset's train receipts train and its validation receipts validate. Each receipt photo (about 2.4 MB) is re-encoded once as
                           a JPEG with its longer side at most 1024 px, because it is stored once per question and the stage resizes pages to 896 anyway.
    OCR2T_RENDERED=2000    adds that many rendered passages per source: a text_to_text row "<question> Context: <passage>" with a short answer, with the
                           passage printed onto a page and the question kept as text (validation: a tenth as many, from the text dataset's own validation
                           rows). OCR2T_RENDERED_SOURCES (default squad_v2,hotpot_qa,ruletaker; also from that list only) and OCR2T_REPLAY_TAG /
                           OCR2T_T2T_DATA_DIR say which sources and which text dataset.
    OCR2T_FONT=<file.ttf>  the font of the rendered pages (OCR2T_RENDERED). Default: Pillow's own sized default font (Pillow 10.1 and later), else a
                           DejaVuSans.ttf found in the environment (the cluster's Pillow is 9.4, whose default is an 8 px Latin-1 bitmap font); no font stops the build
                           at once with a message.
    OCR2T_DATA_MAX_SHARDS=1   a debugging aid for the data build: only the first N shards of each split, in a folder of its own.

    With any of these on, the data is built by --prepare_data_only (or by the first stage) in a folder of its own under ocr_to_text_data/ext_<options>/ by
    streaming the parquet shards into arrow, so the pages never sit in memory as decoded images, and a rows list holds each page as compressed bytes that are decoded
    one at a time. A progress file records the options: a stage that was tuned on one mix refuses to continue on another (--reset_progress starts over).
"""

import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import pickle
import random
import re
import shutil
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

# Bulk, regenerable data (compiled dataset, HF cache) lives on scratch;
# small but load-bearing state -- tuned hyperparameters, the Optuna study
# DB, stage progress, trained weights -- lives under the project directory
# on barn instead, since scratch filesystems are periodically purged and
# losing any of these would silently reset an in-progress pipeline.
SCRATCH_DIR = os.environ.get("OCR2T_SCRATCH_DIR") or os.path.join(os.environ.get("CLUSTER_SCRATCH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "scratch"), "")
STATE_DIR = os.environ.get("OCR2T_STATE_DIR", PROJECT_DIR)          # progress file and study (mock runs move it)
DATA_DIR = os.path.join(SCRATCH_DIR, "ocr_to_text_data")
# OCR2T_STAGE_PREFIX (CHANGELOG_ocr_to_text.md Round 11): the prefix of this stage's own weights, progress file and study. Default `ocr2t`, unchanged. The first OCR run (trained on the
# constant encoder) owns `ocr2t_*` and `ocr_to_text_progress.json`; the new run uses another prefix (for example `ocr3t`) so that it can neither resume from nor be mistaken for it.
STAGE_PREFIX = os.environ.get("OCR2T_STAGE_PREFIX") or "ocr2t"
if not STAGE_PREFIX.replace("_", "").isalnum():
    raise ValueError(f"OCR2T_STAGE_PREFIX={STAGE_PREFIX!r}: letters, digits and underscores only")
_SUFFIX = "" if STAGE_PREFIX == "ocr2t" else "_" + STAGE_PREFIX
STUDY_DIR = os.path.join(STATE_DIR, "studies", "ocr_to_text" + _SUFFIX)
# All weight files -- including the resumable "_wrapper" checkpoints --
# live here on barn, never on scratch. scratch is reserved strictly for
# datasets/HF cache. Shared with enc_pre.py / text_to_text.py.
WEIGHTS_DIR = os.environ.get("OCR2T_WEIGHTS_DIR", os.path.join(PROJECT_DIR, "weights"))
HF_CACHE = os.path.join(DATA_DIR, "hf_cache")
PROGRESS_PATH = os.path.join(STATE_DIR, f"ocr_to_text_progress{_SUFFIX}.json")

COMPILED_DIR = os.path.join(DATA_DIR, "compiled")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

TOKENIZER_PATH = os.path.join(MODELS_DIR, "Encoders", "multimodal_bpe.model")
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# Round 11 (CHANGELOG_ocr_to_text.md): the frozen OCR encoder is the repaired one, trained to READ (ocr_read_pretrain.py), and only with a passed gate. The first encoder
# (`ocr_encoder`, enc_pre.py) returned the same tokens for every page; naming it here (OCR2T_ENCODER_COMPONENT=ocr_encoder) needs STAGE_GATES=off or warn.
OCR_ENCODER_COMPONENT = os.environ.get("OCR2T_ENCODER_COMPONENT") or "ocr_read_encoder"
# The page-use tripwire: at each validation the stage measures the cross-entropy of the answers with the real page and with a white page; after GAP_CHECK_AFTER evaluations a gap
# below MIN_PAGE_GAP nats stops the run (the first run trained five hours with a gap of 0.00004). OCR2T_MIN_PAGE_GAP=0 switches it off.
MIN_PAGE_GAP = float(os.environ.get("OCR2T_MIN_PAGE_GAP") or 0.05)
GAP_CHECK_AFTER = int(os.environ.get("OCR2T_GAP_CHECK_AFTER") or 3)

DOCVQA_HF = "lmms-lab/DocVQA"
DOCVQA_CONFIG = "DocVQA"


# =========================================================================== #
# Hyperparameters
# =========================================================================== #
HYPERPARAMS = {
    "global": {
        "d_model": 1024,
        "seed": 42,
        "max_input_len": 96,             # word cap applied when compiling rows
        "max_target_len": 32,            # token cap for teacher-forced targets
        # Document page render resolution fed to the frozen OCR encoder --
        # must roughly match what enc_pre.py's ocr_train stage pretrained it
        # on (see enc_pre.py HYPERPARAMS["ocr"]["image_size"]); the encoder
        # itself tolerates other resolutions (it pads internally) but
        # performs best close to its training distribution.
        "image_size": 896,
        "val_fraction": 0.05,
        "tune_train_subset": 2000,
        "tune_val_subset": 400,
        "checkpoint_every_batches": 1,
        "eval_every_batches": 300,
        "half_precision_encoder": True,  # fp16-autocast both frozen encoders on CUDA
        # Only a running 'latest' and 'best' checkpoint are ever kept per
        # component (see save_checkpoint), bounding disk usage by a small
        # constant regardless of run length.
    },

    "reward": {
        "task_loss_coef": 1.0,
        "length_penalty_coef": 0.01,
        "ponder_cost_coef": 0.01,
        "brier_coef": 0.05,
        "self_correct_coef": 0.2,
        "self_correct_prob": 0.15,
        # ---- Degenerate-output penalties (see compute_task_loss) --------- #
        # See text_to_text.py's identical addition: discovered via
        # evaluate_rewards' sample logging that free-run greedy generation
        # can collapse to either an empty answer (immediate EOS) or a
        # single token repeated until the length cap, both scoring 0
        # reward regardless of how good val_loss looks. Both terms are
        # computed from the same teacher-forced logits already available.
        "blank_answer_penalty_coef": 0.3,
        "repetition_penalty_coef": 0.3,
        # State-diversity (KoLeo) term on the pooled combine/router states of each optimizer batch, as in text_to_text.py and reasoning_to_text.py
        # (Round 4; 0 = off, the old behaviour). The text stage's states collapsed to one direction without it and the OCR stage's mock did the same
        # (pooled-state cosine 0.995), so it is available here as OCR2T_OVERRIDES '{"reward.koleo_coef": 1.0}'.
        "koleo_coef": 0.0,
    },

    "epochs": 3,
    "tune_trials": 12,
    "tune_budget_batches": 250,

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
        "docvqa_cap": None,   # None = use the entire available split
    },
}

STAGES = ["tune", "train"]
WARM_START_LR_RANGE = (2e-5, 3e-4)        # the tuning range of the learning rate when OCR2T_INIT_PREFIX is set


# =========================================================================== #
# Starting point, text replay and overrides (opt-in; CHANGELOG_ocr_to_text.md, Round 1)
# =========================================================================== #
INIT_PREFIX = os.environ.get("OCR2T_INIT_PREFIX") or None
T2T_DATA_DIR = os.environ.get("OCR2T_T2T_DATA_DIR", os.path.join(SCRATCH_DIR, "text_to_text_data"))
REPLAY_TAG = os.environ.get("OCR2T_REPLAY_TAG", "long")
T2T_SOURCES = ["logi_glue", "trivia_qa", "nq_open", "asqa", "deepmind_math", "minerva_math"]


def parse_ocr_replay(raw_fraction, raw_sources, meta=None):
    """None when off, else {"fraction": f, "sources": [names]}. A bad value raises: a typo must not silently turn the mix off. With `meta` (the
    replay dataset's compiled_<tag>.meta.json as a dict, see t2t_replay.meta_for) the source list may also use `old` (the six base sources) and
    `wide` (the dataset's license-clean wide sources) and name the wide sources; without it only the six base sources are known, as before."""
    if raw_fraction is None or not str(raw_fraction).strip():
        return None
    try:
        fraction = float(raw_fraction)
    except ValueError:
        raise ValueError(f"OCR2T_REPLAY must be a number such as 0.5, got {raw_fraction!r}") from None
    if fraction == 0:
        return None
    if not 0 < fraction <= 2:
        raise ValueError(f"OCR2T_REPLAY must be between 0 and 2 (text rows per DocVQA row), got {raw_fraction!r}")
    if meta is not None:
        return {"fraction": fraction, "sources": t2t_replay.parse_sources("OCR2T_REPLAY_SOURCES", raw_sources, meta, default="old")}
    names = [n.strip() for n in (raw_sources or ",".join(T2T_SOURCES)).split(",") if n.strip()]
    bad = [n for n in names if n not in T2T_SOURCES]
    if not names or bad or len(set(names)) != len(names):
        raise ValueError(f"OCR2T_REPLAY_SOURCES must be distinct text_to_text sources {T2T_SOURCES}, got {raw_sources!r}")
    return {"fraction": fraction, "sources": names}


REPLAY_META = t2t_replay.meta_for(T2T_DATA_DIR, REPLAY_TAG)     # {} for the 'long' dataset (it records none)
OCR_REPLAY = parse_ocr_replay(os.environ.get("OCR2T_REPLAY"), os.environ.get("OCR2T_REPLAY_SOURCES"), meta=REPLAY_META)
# OCR2T_REPLAY_POOL: rows kept per replay source in memory (a seeded reservoir sample). Unset = every row, as before; the wide-full dataset has 200,000 rows
# of some sources, and 20000 is enough for the few thousand a stage replays.
REPLAY_POOL = int(os.environ["OCR2T_REPLAY_POOL"]) if os.environ.get("OCR2T_REPLAY_POOL", "").strip() else None


# =========================================================================== #
# Extended data options (opt-in; CHANGELOG_ocr_to_text.md, Round 6). Off by default.
# =========================================================================== #
CORD_HF = "naver-clova-ix/cord-v2"
RENDER_SOURCES_OK = ("squad_v2", "hotpot_qa", "ruletaker")     # text_to_text sources whose input is "<question> Context: <passage>" and whose answer is short
RENDER_DEFAULT_SOURCES = "squad_v2,hotpot_qa,ruletaker"
CORD_MAX_QUESTIONS = 5          # generated questions kept per receipt (a seeded pick): a receipt's image is stored once per question
EXT_VAL_FRACTION = 0.05         # without the train split: the share of DocVQA documents (by a hash of the document id) that become validation rows
EXT_SEED = 4242


def parse_flag(name, raw):
    """False when unset or 0, True for 1; anything else raises: a typo must not silently leave a data source out."""
    text = "" if raw is None else str(raw).strip()
    if text in ("", "0"):
        return False
    if text == "1":
        return True
    raise ValueError(f"{name} must be 0 or 1, got {raw!r}")


def parse_rendered(raw_rows, raw_sources, meta, tag):
    """None when off, else {"rows": n, "sources": [names]}: n rendered passages per source. The sources must be distinct, in RENDER_SOURCES_OK and sources
    of the text dataset `tag` (its meta). A bad value raises."""
    text_rows = "" if raw_rows is None else str(raw_rows).strip()
    if text_rows in ("", "0"):
        return None
    try:
        rows = int(text_rows)
    except ValueError:
        raise ValueError(f"OCR2T_RENDERED must be a whole number of rows per source such as 2000, got {raw_rows!r}") from None
    if rows < 1:
        raise ValueError(f"OCR2T_RENDERED must be at least 1, got {raw_rows!r}")
    text = (raw_sources or "").strip() or RENDER_DEFAULT_SOURCES
    names = [n.strip() for n in text.split(",") if n.strip()]
    known = t2t_replay.known_sources(meta)
    bad = [n for n in names if n not in RENDER_SOURCES_OK or n not in known]
    if not names or bad or len(set(names)) != len(names):
        raise ValueError(f"OCR2T_RENDERED_SOURCES must be distinct sources of the text dataset {tag!r} from {list(RENDER_SOURCES_OK)}, got {text!r} "
                         f"(not allowed or not in that dataset: {bad})")
    return {"rows": rows, "sources": names}


def parse_max_shards(raw, extended):
    text = "" if raw is None else str(raw).strip()
    if not text:
        return None
    try:
        n = int(text)
    except ValueError:
        raise ValueError(f"OCR2T_DATA_MAX_SHARDS must be a whole number, got {raw!r}") from None
    if n < 1:
        raise ValueError(f"OCR2T_DATA_MAX_SHARDS must be at least 1, got {raw!r}")
    if not extended:
        raise ValueError("OCR2T_DATA_MAX_SHARDS only applies together with OCR2T_DOCVQA_TRAIN, OCR2T_CORD or OCR2T_RENDERED")
    return n


def data_mode_record(docvqa_train, cord, rendered, tag, max_shards):
    """The options as a plain dict: the name of the data folder, and what the progress file records."""
    return {"docvqa": "train+validation" if docvqa_train else "validation", "cord": bool(cord),
            "rendered": None if not rendered else {"rows_per_source": rendered["rows"], "sources": list(rendered["sources"]), "text_tag": tag or ""},
            "max_shards": max_shards}


def data_slug(mode):
    parts = ["dvqa-train" if mode["docvqa"] == "train+validation" else "dvqa-val"]
    if mode["cord"]:
        parts.append("cord")
    if mode["rendered"]:
        r = mode["rendered"]
        parts.append("render-%d-%s-%s" % (r["rows_per_source"], "+".join(r["sources"]), re.sub(r"[^A-Za-z0-9._-]", "", r["text_tag"]) or "untagged"))
    if mode["max_shards"]:
        parts.append("shards%d" % mode["max_shards"])
    return "_".join(parts)


DOCVQA_TRAIN = parse_flag("OCR2T_DOCVQA_TRAIN", os.environ.get("OCR2T_DOCVQA_TRAIN"))
CORD_ON = parse_flag("OCR2T_CORD", os.environ.get("OCR2T_CORD"))
RENDERED = parse_rendered(os.environ.get("OCR2T_RENDERED"), os.environ.get("OCR2T_RENDERED_SOURCES"), REPLAY_META, REPLAY_TAG)
EXT_MODE = bool(DOCVQA_TRAIN or CORD_ON or RENDERED)
MAX_SHARDS = parse_max_shards(os.environ.get("OCR2T_DATA_MAX_SHARDS"), EXT_MODE)
DATA_MODE = data_mode_record(DOCVQA_TRAIN, CORD_ON, RENDERED, REPLAY_TAG, MAX_SHARDS) if EXT_MODE else None
if EXT_MODE:
    # a folder of its own per combination of options, so a dataset built for one mix is never read as another (the default folders stay as they were)
    EXT_DIR = os.path.join(DATA_DIR, "ext_" + data_slug(DATA_MODE))
    TRAIN_DIR = os.path.join(EXT_DIR, "train")
    VAL_DIR = os.path.join(EXT_DIR, "val")

_HP_OVERRIDES = {}


def apply_ocr_overrides(raw, hyperparams=None):
    """OCR2T_OVERRIDES: a JSON object with the keys  epochs, tune_trials, tune_budget_batches,  global.<key>,  reward.<key>  and  hp.<key>.  Values keep the
    type of the setting they replace; an unknown key raises. hp.* values replace the tuned or default hyperparameters (load_best_hparams)."""
    hyperparams = HYPERPARAMS if hyperparams is None else hyperparams
    if not raw or not str(raw).strip():
        return {}
    spec = json.loads(raw)
    if not isinstance(spec, dict):
        raise ValueError(f"OCR2T_OVERRIDES must be a JSON object, got {raw!r}")
    hp = {}
    for key, value in spec.items():
        if key in ("epochs", "tune_trials", "tune_budget_batches"):
            hyperparams[key] = type(hyperparams[key])(value)
        elif key.startswith("global.") and key[7:] in hyperparams["global"]:
            hyperparams["global"][key[7:]] = type(hyperparams["global"][key[7:]])(value)
        elif key.startswith("reward.") and key[7:] in hyperparams["reward"]:
            hyperparams["reward"][key[7:]] = type(hyperparams["reward"][key[7:]])(value)
        elif key.startswith("hp."):
            hp[key[3:]] = value
        else:
            raise KeyError(f"OCR2T_OVERRIDES: unknown key {key!r}")
    return hp


def split_evenly(total, parts):
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def replay_row_count(fraction, n_rows):
    return max(1, round(fraction * n_rows))


def normalize_question(text):
    return " ".join(str(text).lower().split())


def read_t2t_csv(path, sources):
    """The rows of a text_to_text train/val CSV whose source is in `sources`, as {input, target, source, aux, image: None}."""
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as f:
        return [{"input": r["input"], "target": r["target"], "source": r["source"], "aux": r.get("aux", ""), "image": None}
                for r in csv.DictReader(f) if r["source"] in sources]


def build_replay_pools(train_rows, sources, seed):
    """{source: its text_to_text training rows, shuffled once}. A source without rows raises (the mix would silently shrink)."""
    pools = {}
    for src in sources:
        rows = [r for r in train_rows if r["source"] == src]
        if not rows:
            raise RuntimeError(f"OCR2T_REPLAY: no text_to_text training rows of source {src!r}")
        random.Random(seed).shuffle(rows)
        pools[src] = rows
    return pools


def replay_rows_for_epoch(pools, total, epoch):
    """Exactly `total` rows: each source gives its share from a window that moves on by that share every epoch (wrapping), so epochs see
    different rows and a resumed run rebuilds the same ones from the epoch number alone."""
    out = []
    for (src, rows), n in zip(pools.items(), split_evenly(total, len(pools))):
        start = (epoch * n) % len(rows)
        out.extend(rows[(start + j) % len(rows)] for j in range(n))
    return out


def replay_val_rows(train_rows, val_rows, sources, total, seed):
    """Up to `total` validation rows of `sources`, split evenly, whose normalized question is not among that source's training questions."""
    seen = {}
    for r in train_rows:
        if r["source"] in sources:
            seen.setdefault(r["source"], set()).add(normalize_question(r["input"]))
    picked, available = [], {}
    for src, n in zip(sources, split_evenly(total, len(sources))):
        rows = [r for r in val_rows if r["source"] == src and normalize_question(r["input"]) not in seen.get(src, ())]
        available[src] = len(rows)
        random.Random(seed).shuffle(rows)
        picked.extend(rows[:n])
    return picked, available


def apply_stage0_winner_env(path=None, env=None):
    """Set the environment of stage 0's winning decoder configuration (screen_stage0.py writes stage0_winner.json) before the model is built,
    so the decoder has the same parameters as the text_to_text weights this script starts from (FFN gate, scaled embedding init, logit cap,
    ...). Only the environment half of text_to_text.apply_stage0_winner. OCR2T_IGNORE_STAGE0_CONFIG=1 skips it."""
    env = os.environ if env is None else env
    path = path or os.path.join(PROJECT_DIR, "stage0_winner.json")
    if env.get("OCR2T_IGNORE_STAGE0_CONFIG", "0") == "1" or not os.path.isfile(path):
        return None
    with open(path) as f:
        winner = json.load(f)
    for k, v in winner.get("config_env", {}).items():
        if v is not None:
            env[k] = str(v)
    return winner


if INIT_PREFIX:
    apply_stage0_winner_env()          # before any model is built
_HP_OVERRIDES = apply_ocr_overrides(os.environ.get("OCR2T_OVERRIDES"))


# =========================================================================== #
# The text layer (text_escape.py; CHANGELOG_ocr_to_text.md, Round 4)
# =========================================================================== #
OWN_PREFIX = STAGE_PREFIX      # this stage's weights are <prefix>_* (ocr2t unless OCR2T_STAGE_PREFIX); its marker is <prefix>_text_escape.json
_LAYER = {}


def own_weights_exist():
    return bool(find_weights(f"{OWN_PREFIX}_expert_registry", "best") or find_weights(f"{OWN_PREFIX}_expert_registry", "latest"))


def text_layer():
    """None (the layer is off) or {'version': 'v1', 'digits': bool}: the character space this stage trains in. OCR2T_TEXT_ESCAPE unset follows the
    weights the stage starts from: its own ocr2t_* when it has some (a resume), else OCR2T_INIT_PREFIX's marker (written by text_to_text.py beside
    weights it trained under T2T_TEXT_ESCAPE=1), else off. An explicit value that contradicts those weights raises (text_escape.resolve_layer)."""
    if "layer" not in _LAYER:
        if own_weights_exist():
            start_prefix, label = OWN_PREFIX, f"this stage's own {OWN_PREFIX}_* weights"
        else:
            start_prefix, label = INIT_PREFIX, (f"{INIT_PREFIX}_* (OCR2T_INIT_PREFIX)" if INIT_PREFIX else "a fresh start")
        _LAYER["layer"] = text_escape.resolve_layer("OCR2T_TEXT_ESCAPE", os.environ.get("OCR2T_TEXT_ESCAPE"), os.environ.get("OCR2T_TEXT_ESCAPE_DIGITS"),
                                                    text_escape.read_marker(WEIGHTS_DIR, start_prefix), label)
    return _LAYER["layer"]


def reset_text_layer():
    _LAYER.clear()


def display_text(text):
    """Text as a person should read it (the layer undone when it is on); only for logs."""
    return text_escape.unescape(text) if (text and text_layer()) else text


def rows_to_layer(rows):
    """DocVQA rows are stored as the dataset was compiled, in plain text (the compiled arrow dataset on scratch is expensive and is kept as it is);
    with the layer on their questions, answers and aliases are written in the layer's character space here, when they are loaded. Shallow copies:
    the page images are shared, not copied. Off: the rows are returned unchanged."""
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
            project="ocr_to_text", name=stage, reinit=True, config=HYPERPARAMS,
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
# Greppable weight naming + lookup (shared weights/ directory with
# enc_pre.py / text_to_text.py -- identical scheme, see either file's
# module docstring for the full rationale).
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
    """A state-dict that does not match the current architecture (missing or unexpected keys): normal and recoverable, never damage."""
    msg = str(e)
    return ("Missing key(s) in state_dict" in msg or "Unexpected key(s) in state_dict" in msg
            or "Expert name/order mismatch" in msg)


def _looks_corrupt(e):
    """True only for a file that is really unreadable (a truncated or damaged write). Anything else is raised and the file kept: this script
    used to delete a weight file on ANY load error, which would destroy a text_to_text checkpoint over a schema mismatch."""
    msg = str(e)
    if "Weights only load failed" in msg or "Unsupported global" in msg:
        return False
    if isinstance(e, (EOFError, IndexError, pickle.UnpicklingError, zipfile.BadZipFile)):
        return True
    return any(m in msg for m in ("PytorchStreamReader", "not a zip archive", "unexpected EOF", "Unexpected end of",
                                  "invalid load key", "failed finding central directory"))


def _load_tolerant(module, path, device):
    """module.load_weights(path); on a pure schema mismatch a retry with strict=False (matching keys load, new parameters keep their fresh
    initialisation). Returns whatever load_weights returns."""
    try:
        return module.load_weights(path, map_location=device)
    except Exception as e:
        if not _is_schema_mismatch(e):
            raise
        print(f"[ocr2t] {os.path.basename(path)}'s schema does not match the current architecture ({str(e)[:160]}); "
              f"retrying with strict=False instead of treating this as corruption")
        return module.load_weights(path, map_location=device, strict=False)


def _find_best_or_latest(component):
    return find_weights(component, "best") or find_weights(component, "latest")


def _load_weights_with_fallback(module, component, device):
    """Try 'latest' then 'best' for this component, loading into ``module`` via its own ``load_weights`` (a schema mismatch loads with
    strict=False, see _load_tolerant). Only a file that is really corrupt (_looks_corrupt) is deleted and the next tag tried; any other
    error is raised with the file kept. Returns (path, load_weights' return value), or (None, None) if neither tag exists -- for
    ExpertRegistry that return value is the embedded ``extra`` training-state payload (see ExpertRegistry.store_weights)."""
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


def warm_start_component(module, own_component, init_component, label, device):
    """Starting weights of one component: this script's own progress first ('best', then 'latest'), else the OCR2T_INIT_PREFIX run's
    `<prefix>_<init_component>` (a missing file stops the run), else fresh. Returns where it came from: "own", "init" or "fresh"."""
    for tag in ("best", "latest"):
        path = find_weights(own_component, tag)
        if not path:
            continue
        try:
            _load_tolerant(module, path, device)
            print(f"[ocr2t] warm-started {label} from {os.path.basename(path)}")
            return "own"
        except Exception as e:
            if not _looks_corrupt(e):
                raise
            print(f"[ocr2t] {os.path.basename(path)} is unreadable ({e}); deleting it and trying an older checkpoint")
            try:
                os.remove(path)
            except OSError:
                pass
    if INIT_PREFIX and init_component:
        path = _find_best_or_latest(f"{INIT_PREFIX}_{init_component}")
        if path is None:
            raise RuntimeError(f"OCR2T_INIT_PREFIX={INIT_PREFIX!r}: no {INIT_PREFIX}_{init_component}_(best|latest)_epoch_*.pt in {WEIGHTS_DIR}")
        _load_tolerant(module, path, device)
        print(f"[ocr2t] {label} initialised from {os.path.basename(path)} (OCR2T_INIT_PREFIX={INIT_PREFIX})")
        return "init"
    print(f"[ocr2t] no {label} checkpoint found; using a fresh (randomly initialised) one")
    return "fresh"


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
    component with its embedded training-state payload removed -- called
    once training has genuinely finished, since the optimizer/RNG/counters
    are meaningless past that point but the weights themselves are the
    permanent, reusable artifact and must stay (unlike the old wrapper
    file, which was simply deleted outright)."""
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
    """See text_to_text.py / enc_pre.py for the traceback that motivated
    this (a torch.save write failure on a flaky network filesystem left a
    job hung for its entire wall-clock allocation instead of crashing
    cleanly). Write to a temp file and rename into place, retrying on
    transient failure."""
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


# OCR2T_CKPT_MAX_FAILS=n (default 0 = off, as before) and OCR2T_CKPT_PREFLIGHT_GB=g (default 0 = off): the checkpoint guards of text_to_text.py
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


CKPT_MAX_FAILS = _parse_nonneg_number("OCR2T_CKPT_MAX_FAILS", os.environ.get("OCR2T_CKPT_MAX_FAILS"), integer=True)
CKPT_PREFLIGHT_GB = _parse_nonneg_number("OCR2T_CKPT_PREFLIGHT_GB", os.environ.get("OCR2T_CKPT_PREFLIGHT_GB"))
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
    """Count one failed save; raises when the run of failures has reached OCR2T_CKPT_MAX_FAILS; otherwise returns the suffix of the log line."""
    CKPT_STATE["consecutive"] += 1
    CKPT_STATE["total"] += 1
    if CKPT_MAX_FAILS and CKPT_STATE["consecutive"] >= CKPT_MAX_FAILS:
        raise RuntimeError(f"[checkpoint] {CKPT_STATE['consecutive']} consecutive checkpoint saves failed (OCR2T_CKPT_MAX_FAILS={CKPT_MAX_FAILS}); the last "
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


def save_checkpoint(model, optimizer, epoch, batch, global_step, best_val_loss,
                    val_loss=None, epoch_complete=False):
    """Persist ``combine``/``router``/``expert_registry``/``text_output`` as
    four standalone, directly-loadable files (each via that module's own
    store_weights -- the same pattern text_encoder/ocr_encoder already use)
    under the 'latest' tag, always, and also under 'best' when val_loss
    improves on best_val_loss. There is no separate resumable-wrapper file:
    the optimizer state and epoch/batch/step counters are stored as an
    ``extra`` payload embedded in ``ocr2t_expert_registry``'s *'latest' tag
    only* (see ExpertRegistry.store_weights) -- 'best' always stays a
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
    recoverable by just trying again at the next checkpoint interval."""
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    training_state = {
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "batch": batch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "rng": torch.get_rng_state(),
    }
    text_output = model.expert_registry.get_expert("text_output")

    tags = ["latest"]
    if val_loss is not None and val_loss <= best_val_loss:
        tags.append("best")

    try:
        for tag in tags:
            cp = weight_path(f"{STAGE_PREFIX}_combine", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            rp = weight_path(f"{STAGE_PREFIX}_router", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            ep = weight_path(f"{STAGE_PREFIX}_expert_registry", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)
            tp = weight_path(f"{STAGE_PREFIX}_text_output", tag, epoch, batch, val_loss, epoch_complete=epoch_complete)

            model.combine.store_weights(WEIGHTS_DIR, os.path.basename(cp))
            model.router.store_weights(WEIGHTS_DIR, os.path.basename(rp))
            model.expert_registry.store_weights(
                WEIGHTS_DIR, os.path.basename(ep),
                extra=training_state if tag == "latest" else None,
            )
            text_output.store_weights(WEIGHTS_DIR, os.path.basename(tp))

            _prune_other_tagged_files(f"{STAGE_PREFIX}_combine", tag, cp)
            _prune_other_tagged_files(f"{STAGE_PREFIX}_router", tag, rp)
            _prune_other_tagged_files(f"{STAGE_PREFIX}_expert_registry", tag, ep)
            _prune_other_tagged_files(f"{STAGE_PREFIX}_text_output", tag, tp)
    except (RuntimeError, OSError) as e:
        suffix = _checkpoint_failed(e, f"epoch {epoch} batch {batch} step {global_step}")
        print(f"[checkpoint] save_checkpoint failed at epoch {epoch} batch {batch} "
              f"step {global_step} even after retries ({e}); skipping this "
              f"checkpoint and continuing training -- will try again at the "
              f"next interval." + suffix)
    else:
        _checkpoint_ok()


# --------------------------------------------------------------------------- #
# Incremental LR decay (shared design with enc_pre.py / text_to_text.py)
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
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction, gold_answers):
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(g) for g in gold_answers)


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


def compute_reward_metric(pred_text, target_text, aux):
    """Non-differentiable reward/metric used only for logging/validation,
    never for the training gradient (see module docstring). DocVQA
    questions commonly have several valid phrasings (aux = pipe-joined
    alternates, see load_docvqa) -- exact_match checks the prediction
    against every one of them."""
    if text_layer():          # judged on the plain text, as text_to_text.py does (the layer only changes how characters are written)
        pred_text, target_text = text_escape.unescape(pred_text), text_escape.unescape(target_text)
        aux = text_escape.unescape_aliases(aux or "")
    aliases = [a for a in (aux or "").split("|") if a]
    gold = aliases if aliases else [target_text]
    return 1.0 if exact_match(pred_text, gold) else 0.0


# --------------------------------------------------------------------------- #
# Target tokenisation (reuse the project's shared SentencePiece model)
# --------------------------------------------------------------------------- #
TARGET_CAPS = {"asqa": 256}        # tokens; the long-answer source of the replayed text_to_text rows (stage 2 trains it up to 256)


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
    """The target codec of the training and validation loops. DocVQA answers are short, so targets are cut at max_len tokens; a replayed asqa
    row has a long answer, and cutting it at 32 tokens would train the decoder to end every long answer after 30 tokens (an EOS in mid-
    sentence), undoing stage 2. for_row(row) gives such a row its own longer cap (TARGET_CAPS); encode_target (used for the yes/no
    verification targets) is the short one."""

    def __init__(self, max_len, caps=None):
        self.short = SpmCodec(max_len=max_len)
        self.max_len = max_len
        self.longs = {src: SpmCodec(max_len=cap) for src, cap in (TARGET_CAPS if caps is None else caps).items()}

    def encode_target(self, text, device):
        return self.short.encode_target(text, device)

    def for_row(self, row):
        return self.longs.get(row.get("source"), self.short)


# --------------------------------------------------------------------------- #
# Row helpers + document-image loading
# --------------------------------------------------------------------------- #
def _truncate_words(text, max_words):
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def _mkrow(question, answers, source, image, doc=None):
    question = _truncate_words(str(question).strip(), HYPERPARAMS["global"]["max_input_len"])
    answers = [str(a).strip() for a in answers if str(a).strip()]
    if not question or not answers or image is None:
        return None
    return {"input": question, "target": answers[0], "source": source,
           "aux": "|".join(dict.fromkeys(answers)), "image": image, "doc": "" if doc is None else str(doc)}


def _load_doc_image_tensor(img, size):
    """PIL image (any mode, any aspect ratio) -> float tensor [1, 3, size,
    size] in [0, 1] -- batch-of-one, ready for model.encode(..., "ocr").
    Resized to fit within size x size preserving aspect ratio and padded
    with white, matching enc_pre.py's _load_ocr_image_tensor exactly (the
    frozen OCR encoder was pretrained on images built that same way)."""
    from PIL import Image
    import numpy as np

    if isinstance(img, dict):            # a page as compressed bytes (the extended data options, Round 6): decoded here, one page at a time
        img = Image.open(io.BytesIO(img["bytes"]))
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((new_w, new_h))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, (0, 0))
    arr = torch.from_numpy(np.asarray(canvas, dtype="float32") / 255.0)
    return arr.permute(2, 0, 1).unsqueeze(0)


def _row_image_tensor(row, size, device):
    """The page tensor of a DocVQA row, or None for a text-only (replayed) row."""
    img = row.get("image")
    return None if img is None else _load_doc_image_tensor(img, size).to(device)


def sample_rows(rows, n, seed):
    rng = random.Random(seed)
    if n >= len(rows):
        return list(rows)
    return rng.sample(rows, n)


# --------------------------------------------------------------------------- #
# DocVQA loader. Raises on failure; the caller in compile_dataset() lets it
# propagate (unlike text_to_text.py's six independent sources, there is only
# one source here, so there is nothing left to fall back to).
# --------------------------------------------------------------------------- #
def load_docvqa(cap):
    from datasets import load_dataset

    rows = []
    for split in ("validation", "train"):
        try:
            ds = load_dataset(DOCVQA_HF, DOCVQA_CONFIG, split=split,
                              streaming=True, cache_dir=HF_CACHE)
        except Exception as e:
            print(f"[data] SKIP docvqa split '{split}' ({e})")
            continue
        n = 0
        for r in ds:
            img = r.get("image")
            question = r.get("question")
            answers = r.get("answers") or ([r["answer"]] if r.get("answer") else [])
            if img is None or not question or not answers:
                continue
            row = _mkrow(question, answers, "docvqa", img, doc=r.get("docId"))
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


# --------------------------------------------------------------------------- #
# Compile (download + normalise + shuffle) and split (train/val)
# --------------------------------------------------------------------------- #
def compile_dataset():
    if os.path.isdir(COMPILED_DIR) and os.listdir(COMPILED_DIR):
        print(f"[data] compiled dataset already present at {COMPILED_DIR}")
        return
    os.makedirs(DATA_DIR, exist_ok=True)

    rows = load_docvqa(HYPERPARAMS["data"]["docvqa_cap"])
    print(f"[data] docvqa: {len(rows)} rows")

    # Inbuilt shuffling of the entire compiled dataset.
    random.Random(HYPERPARAMS["global"]["seed"]).shuffle(rows)

    from datasets import Dataset
    Dataset.from_list(rows).save_to_disk(COMPILED_DIR)
    print(f"[data] wrote {len(rows)} compiled rows -> {COMPILED_DIR}")


def split_rows_by_document(rows, val_fraction, seed):
    """(train_rows, val_rows) with whole documents on one side. The questions of one DocVQA page share the page: a row-level split puts the
    same page in training and validation, so the validation loss, and the checkpoint chosen by it, would reward remembering pages. Rows without
    a document id fall back to a row-level split. Deterministic in `seed`; about `val_fraction` of the rows end up in validation."""
    rng = random.Random(seed)
    docs = {}
    for r in rows:
        docs.setdefault(r.get("doc") or None, []).append(r)
    if None in docs and len(docs) == 1:                    # no document ids at all
        shuffled = list(rows)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_fraction))
        return shuffled[n_val:], shuffled[:n_val]
    keys = sorted(docs, key=lambda k: "" if k is None else k)
    rng.shuffle(keys)
    target = max(1, int(len(rows) * val_fraction))
    val_rows, train_rows = [], []
    for k in keys:
        (val_rows if len(val_rows) < target else train_rows).extend(docs[k])
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def split_dataset():
    if os.path.isdir(TRAIN_DIR) and os.path.isdir(VAL_DIR):
        print("[data] train/val split already present")
        return

    from datasets import Dataset, load_from_disk

    rows = list(load_from_disk(COMPILED_DIR))
    train_rows, val_rows = split_rows_by_document(rows, HYPERPARAMS["global"]["val_fraction"], HYPERPARAMS["global"]["seed"] + 1)
    shared = {r["doc"] for r in train_rows if r.get("doc")} & {r["doc"] for r in val_rows if r.get("doc")}
    print(f"[data] docvqa: {len(train_rows)} train / {len(val_rows)} val "
          f"({len(rows)} total), split by document (pages in both: {len(shared)})")

    Dataset.from_list(train_rows).save_to_disk(TRAIN_DIR)
    Dataset.from_list(val_rows).save_to_disk(VAL_DIR)


# --------------------------------------------------------------------------- #
# Extended data build (Round 6): parquet shards are streamed into arrow, so the pages never sit in memory as decoded images
# --------------------------------------------------------------------------- #
def _retry(fn, what, tries=3, wait=15.0):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == tries:
                raise
            print(f"[data] {what} failed ({type(e).__name__}: {str(e)[:120]}); retrying ({attempt}/{tries - 1})")
            time.sleep(wait * attempt)


def list_repo_shards(repo, folder, split):
    """The `<split>-*.parquet` files of a dataset repository under `folder`, sorted."""
    from huggingface_hub import HfApi
    names = _retry(lambda: HfApi().list_repo_files(repo, repo_type="dataset"), f"listing {repo}")
    shards = sorted(n for n in names if n.startswith(folder) and os.path.basename(n).startswith(split + "-") and n.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"{repo}: no '{split}-*.parquet' files under '{folder}'")
    return shards


def use_plain_http_downloads(min_timeout=60):
    """Forces huggingface_hub's ordinary HTTP download for the build's shards. The cluster's huggingface_hub (0.34.4) sends large files through hf_xet when it is
    installed (it is), and that path stalled behind the cluster's proxy: the first full build hung for more than six minutes with the last 1 GB shard written to
    its last byte and no error, so nothing was retried. The plain path resumes, goes through the proxy and honours HF_HUB_DOWNLOAD_TIMEOUT (raised to `min_timeout`
    seconds here; the variable the launchers set, HF_HUB_HTTP_TIMEOUT, does not exist in that version). HF_HUB_DISABLE_XET is read when huggingface_hub is
    imported, so the constants are set as well. An explicit HF_HUB_DISABLE_XET=0 in the environment is respected."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import constants
        if os.environ["HF_HUB_DISABLE_XET"].strip().lower() in ("1", "true", "yes", "on"):
            constants.HF_HUB_DISABLE_XET = True
        constants.HF_HUB_DOWNLOAD_TIMEOUT = max(int(getattr(constants, "HF_HUB_DOWNLOAD_TIMEOUT", 10) or 10), min_timeout)
    except Exception as e:                       # a huggingface_hub without these constants needs no change
        print(f"[data] plain HTTP downloads not forced ({type(e).__name__}: {str(e)[:80]})")


def fetch_shard(repo, filename):
    from huggingface_hub import hf_hub_download
    use_plain_http_downloads()
    return _retry(lambda: hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", cache_dir=HF_CACHE), f"downloading {repo}/{filename}")


def iter_parquet_rows(path, columns, batch_size=16):
    """The rows of a parquet file as dicts, a small batch at a time (an image column is {"bytes": ..., "path": ...})."""
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        for r in batch.to_pylist():
            yield r


def _has_page(img):
    return isinstance(img, dict) and bool(img.get("bytes"))


def doc_side(doc, fraction):
    """'val' for about `fraction` of the documents, by a hash of the document id: stable, and it needs no list of all documents."""
    return "val" if int(hashlib.md5(str(doc).encode("utf-8")).hexdigest(), 16) % 1000 < int(round(fraction * 1000)) else "train"


def docvqa_rows(path):
    """(row, page key) for each question of one DocVQA shard. The page key is (ucsf document id, page number)."""
    for r in iter_parquet_rows(path, ["question", "answers", "image", "docId", "ucsf_document_id", "ucsf_document_page_no"]):
        if not _has_page(r.get("image")) or not r.get("question"):
            continue
        row = _mkrow(r.get("question"), list(r.get("answers") or []), "docvqa", r["image"], doc=r.get("docId"))
        if row:
            yield row, (str(r.get("ucsf_document_id")), str(r.get("ucsf_document_page_no")))


CORD_FIELDS = (("What is the total price?", "total", "total_price"), ("How much cash was paid?", "total", "cashprice"),
               ("How much change was given?", "total", "changeprice"), ("What is the subtotal?", "sub_total", "subtotal_price"),
               ("How much is the tax?", "sub_total", "tax_price"), ("How much is the service charge?", "sub_total", "service_price"))


def _text_value(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d.strip() if isinstance(d, str) and d.strip() and len(d.strip()) <= 40 else None


def cord_questions(ground_truth, seed=0, max_questions=CORD_MAX_QUESTIONS):
    """[(question, answer)] for one receipt, from its ground-truth JSON: the total, cash, change, subtotal, tax and service charge when printed, the first
    item, and the price of every item whose name is unique on the receipt. The answers are the printed strings. At most `max_questions`, a seeded pick."""
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except ValueError:
        return []
    parse = gt.get("gt_parse") if isinstance(gt, dict) else None
    if not isinstance(parse, dict):
        return []
    out = []
    for question, group, key in CORD_FIELDS:
        value = _text_value(parse, group, key)
        if value:
            out.append((question, value))
    menu = parse.get("menu")
    items = [i for i in (menu if isinstance(menu, list) else [menu]) if isinstance(i, dict)]
    names = [i["nm"].strip() for i in items if isinstance(i.get("nm"), str) and i["nm"].strip()]
    if names and len(names[0]) <= 40:
        out.append(("What is the first item on the receipt?", names[0]))
    for item in items:
        name = item.get("nm").strip() if isinstance(item.get("nm"), str) else ""
        price = _text_value(item, "price")
        if name and price and len(name) <= 40 and names.count(name) == 1:
            out.append((f"What is the price of {name}?", price))
    if len(out) > max_questions:
        keep = sorted(random.Random(seed).sample(range(len(out)), max_questions))
        out = [out[i] for i in keep]
    return out


CORD_MAX_SIDE = 1024            # px: a CORD receipt photo is about 2.4 MB and is stored once per question; the stage resizes every page to 896 anyway


def shrink_page(img, max_side=CORD_MAX_SIDE, quality=92):
    """A page {"bytes": ...} re-encoded as a JPEG whose longer side is at most `max_side` (the aspect ratio is kept; a smaller page is only re-encoded).
    The rows of one receipt share the one smaller image."""
    from PIL import Image
    im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return {"bytes": buf.getvalue(), "path": None}


def cord_rows(path, split, first_index=0):
    """The generated question rows of one CORD shard; a receipt's image (shrunk once, see shrink_page) is shared by its questions' rows."""
    index = first_index
    for r in iter_parquet_rows(path, ["image", "ground_truth"], batch_size=8):
        index += 1
        if not _has_page(r.get("image")):
            continue
        questions = cord_questions(r.get("ground_truth"), seed=index)
        if not questions:
            continue
        page = shrink_page(r["image"])
        for question, answer in questions:
            row = _mkrow(question, [answer], "cord", page, doc=f"cord-{split}-{index}")
            if row:
                yield row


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


FONT_ENV = "OCR2T_FONT"
_FONT_CACHE = {}


def font_candidates():
    """TrueType files to try when Pillow has no sized default font (before 10.1, as on the cluster: Pillow 9.4's default is an 8 px Latin-1 bitmap font that
    fails on a character like an en dash). The environment's own `fonts/` folder (conda ships DejaVuSans.ttf there) and matplotlib's copy come first."""
    prefix = sys.prefix
    found = [os.path.join(prefix, "fonts", "DejaVuSans.ttf")]
    found += sorted(glob.glob(os.path.join(prefix, "lib", "python*", "site-packages", "matplotlib", "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")))
    found += ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
              "/Library/Fonts/Arial Unicode.ttf"]
    return found


def page_font(font_px):
    """(font, description) for the rendered pages: the file named by OCR2T_FONT, else Pillow's own sized default (Pillow 10.1 and later), else the first
    TrueType file of font_candidates(). It raises when there is none: pages in an 8 px bitmap font would be unreadable to the OCR encoder, and a missing
    glyph must not stop a build hours in."""
    if font_px in _FONT_CACHE:
        return _FONT_CACHE[font_px]
    from PIL import ImageFont
    explicit = os.environ.get(FONT_ENV, "").strip()
    found = None
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"{FONT_ENV}={explicit!r} is not a file")
        found = (ImageFont.truetype(explicit, font_px), explicit)
    else:
        try:
            found = (ImageFont.load_default(size=font_px), f"Pillow default font, size {font_px}")
        except TypeError:                                   # Pillow before 10.1: no sized default font
            for path in font_candidates():
                if os.path.isfile(path):
                    try:
                        found = (ImageFont.truetype(path, font_px), path)
                        break
                    except OSError:
                        continue
    if found is None:
        raise RuntimeError(f"no TrueType font for the rendered pages: Pillow {getattr(__import__('PIL'), '__version__', '?')} has no sized default font and none of "
                           f"{font_candidates()} exists. Set {FONT_ENV}=<path of a .ttf file that covers the text, for example DejaVuSans.ttf>.")
    _FONT_CACHE[font_px] = found
    return found


def render_page(text, size=896, font_px=22, margin=40):
    """`text` as black text on a white page: {"bytes": PNG, "path": None}, or None when it does not fit on one page (a cut-off page would make the row
    unanswerable). The same layout as reasoning_to_text.py's (duplicated, as the scripts are self-contained), with the font of page_font()."""
    from PIL import Image, ImageDraw

    font, _ = page_font(font_px)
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


def split_context(text):
    """'<question> Context: <passage>' -> (question, passage), or None."""
    marker = " Context: "
    if marker not in text:
        return None
    question, passage = text.split(marker, 1)
    question, passage = question.strip(), passage.strip()
    return (question, passage) if question and passage else None


def rendered_rows(data_dir, tag, meta, split, spec):
    """Rendered passages from the rows of a text_to_text dataset (split 'train' or 'val'): up to spec['rows'] per source (a tenth as many for 'val'), the
    passage on a page and the question as text. Rows whose answer is long (a page answer is short) or whose passage does not fit a page are skipped."""
    n = spec["rows"] if split == "train" else max(1, spec["rows"] // 10)
    pool = t2t_replay.read_rows(data_dir, tag, split, spec["sources"], None, meta=meta, per_source_cap=n * 4,
                                seed=EXT_SEED + (0 if split == "train" else 1))
    kept = {s: 0 for s in spec["sources"]}
    for i, r in enumerate(pool):
        src = r["source"]
        if kept[src] >= n:
            continue
        parts = split_context(r["input"])
        target = r["target"].strip()
        if parts is None or not target or len(target.split()) > 24 or len(target) > 160:
            continue
        page = render_page(parts[1])
        if page is None:
            continue
        answers = [target] + [a for a in (r.get("aux") or "").split("|") if a.strip()]
        row = _mkrow(parts[0], answers, "rendered_" + src, page, doc=f"rendered-{src}-{i}")
        if row:
            kept[src] += 1
            yield row


def _ext_done(ext_dir, mode, train_dir, val_dir):
    marker = os.path.join(ext_dir, "DONE.json")
    if not (os.path.isfile(marker) and os.path.isdir(train_dir) and os.path.isdir(val_dir)):
        return False
    try:
        with open(marker) as f:
            return json.load(f).get("mode") == mode
    except ValueError:
        return False


def build_extended_dataset(mode, train_dir, val_dir, t2t_dir=None, tag=None, meta=None, list_shards=list_repo_shards, fetch=fetch_shard):
    """Builds the train and validation arrow datasets of the extended data options `mode` (data_mode_record) into train_dir and val_dir, shard by shard.
    The pages stay compressed bytes; nothing but one small batch of rows is in memory. Skipped when a finished build of the same mode is there. Returns
    the row counts per split and source. `list_shards` and `fetch` stand in for the Hub in tests."""
    import collections
    from datasets import Dataset, Features, Image, Value

    if mode["rendered"]:
        _, font_used = page_font(22)                  # fail now, not after the shards are downloaded
        print(f"[data] rendered pages use the font: {font_used}", flush=True)
    else:
        font_used = None
    ext_dir = os.path.dirname(train_dir)
    if _ext_done(ext_dir, mode, train_dir, val_dir):
        print(f"[data] extended dataset already built at {ext_dir}")
        with open(os.path.join(ext_dir, "DONE.json")) as f:
            return json.load(f).get("counts", {})
    os.makedirs(ext_dir, exist_ok=True)
    full = mode["docvqa"] == "train+validation"
    limit = mode.get("max_shards")
    counts = {"train": collections.Counter(), "val": collections.Counter()}
    val_pages = set()

    def shards(repo, folder, split):
        names = list_shards(repo, folder, split)
        return names[:limit] if limit else names

    def docvqa_iter(split):
        for name in shards(DOCVQA_HF, DOCVQA_CONFIG + "/", split):
            print(f"[data] {DOCVQA_HF}: {name}", flush=True)
            yield from docvqa_rows(fetch(DOCVQA_HF, name))

    def cord_iter(split):
        index = 0
        for name in shards(CORD_HF, "data/", split):
            print(f"[data] {CORD_HF}: {name}", flush=True)
            for row in cord_rows(fetch(CORD_HF, name), split, first_index=index):
                yield row
            index += 100000

    def val_gen():
        for row, page in docvqa_iter("validation"):
            if full or doc_side(row["doc"], EXT_VAL_FRACTION) == "val":
                if full:
                    val_pages.add(page)
                counts["val"][row["source"]] += 1
                yield row
        if mode["cord"]:
            for row in cord_iter("validation"):
                counts["val"][row["source"]] += 1
                yield row
        if mode["rendered"]:
            for row in rendered_rows(t2t_dir, tag, meta, "val", {"rows": mode["rendered"]["rows_per_source"], "sources": mode["rendered"]["sources"]}):
                counts["val"][row["source"]] += 1
                yield row

    def train_gen():
        if full:
            for row, page in docvqa_iter("train"):
                if page in val_pages:
                    counts["train"]["_docvqa_skipped_page_in_validation"] += 1
                    continue
                counts["train"][row["source"]] += 1
                yield row
        else:
            for row, page in docvqa_iter("validation"):
                if doc_side(row["doc"], EXT_VAL_FRACTION) == "train":
                    counts["train"][row["source"]] += 1
                    yield row
        if mode["cord"]:
            for row in cord_iter("train"):
                counts["train"][row["source"]] += 1
                yield row
        if mode["rendered"]:
            for row in rendered_rows(t2t_dir, tag, meta, "train", {"rows": mode["rendered"]["rows_per_source"], "sources": mode["rendered"]["sources"]}):
                counts["train"][row["source"]] += 1
                yield row

    feats = Features({"input": Value("string"), "target": Value("string"), "source": Value("string"), "aux": Value("string"),
                      "image": Image(), "doc": Value("string")})
    marker = os.path.join(ext_dir, "DONE.json")
    if os.path.isfile(marker):
        os.remove(marker)
    for name, gen, final in (("val", val_gen, val_dir), ("train", train_gen, train_dir)):     # validation first: its pages are known before training's are written
        started = time.time()
        work = os.path.join(ext_dir, "_work_" + name)
        shutil.rmtree(work, ignore_errors=True)
        ds = Dataset.from_generator(gen, features=feats, cache_dir=work)
        partial = final + ".partial"
        shutil.rmtree(partial, ignore_errors=True)
        ds.save_to_disk(partial)
        del ds
        shutil.rmtree(final, ignore_errors=True)
        os.replace(partial, final)
        shutil.rmtree(work, ignore_errors=True)
        print(f"[data] {name}: {sum(counts[name].values())} rows in {(time.time() - started) / 60:.1f} min  {dict(counts[name])}", flush=True)
    done = {"mode": mode, "counts": {k: dict(v) for k, v in counts.items()}, "font": font_used, "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(marker, "w") as f:
        json.dump(done, f, indent=2)
    return done["counts"]


def load_rows(path):
    from datasets import load_from_disk
    ds = load_from_disk(path)
    if EXT_MODE:
        from datasets import Image
        ds = ds.cast_column("image", Image(decode=False))        # pages stay compressed bytes (see _load_doc_image_tensor): ~40,000 decoded pages do not fit in memory
        rows, pages = [], {}
        for r in ds:                                              # the questions of one page (or receipt) share ONE image object: the arrow file holds a copy per question
            img = r.get("image")                                  # (about 4 per DocVQA page), and a row at a time keeps the peak at the distinct pages
            if img is not None and r.get("doc"):
                shared = pages.setdefault((r["source"], r["doc"]), img)
                r["image"] = shared
            rows.append(r)
        if os.environ.get("RANK", "0") == "0":
            held = sum(len(i["bytes"]) for i in pages.values()) / 1e6
            print(f"[data] {os.path.basename(path)}: {len(rows)} rows, {len(pages)} distinct pages, {held:.0f} MB of compressed page bytes per process")
        return rows_to_layer(rows)
    return rows_to_layer(list(ds))


def ensure_dataset_ready():
    if EXT_MODE:
        build_extended_dataset(DATA_MODE, TRAIN_DIR, VAL_DIR, t2t_dir=T2T_DATA_DIR, tag=REPLAY_TAG, meta=REPLAY_META)
        return
    compile_dataset()
    split_dataset()


def check_data_mode(write=True):
    """The progress file records the extended data options a run was tuned or trained with (only when one is set). A different mix, or a mix against
    a run that already finished stages on the plain validation split, stops the run: tuning and a half-trained model belong to one dataset."""
    progress = load_progress()
    recorded = progress.get("data_mode")
    if DATA_MODE is None:
        if recorded is not None:
            raise RuntimeError(f"{PROGRESS_PATH} records stages run with the extended data options {recorded}, but none is set now. Set the same options "
                               f"again, or run with --reset_progress to start over.")
        return
    if recorded is None:
        if progress.get("completed"):
            raise RuntimeError(f"{PROGRESS_PATH} has stages {progress['completed']} finished on the plain DocVQA validation split, but the extended data options "
                               f"{DATA_MODE} are set. Unset them, or run with --reset_progress to start over.")
        if write:
            progress["data_mode"] = DATA_MODE
            save_progress(progress)
    elif recorded != DATA_MODE:
        raise RuntimeError(f"{PROGRESS_PATH} records the extended data options {recorded}, but {DATA_MODE} are set now. Set the recorded options, "
                           f"or run with --reset_progress to start over.")


# --------------------------------------------------------------------------- #
# Frozen encoders (loaded from enc_pre.py's best checkpoints)
# --------------------------------------------------------------------------- #
class FrozenEncoderWrapper(nn.Module):
    """Wraps a frozen encoder. Runs its forward pass under fp16 autocast on
    CUDA (instead of a literal .half() conversion) when half precision is
    enabled, and always stays in eval mode regardless of the outer model's
    train()/eval() state (mirrors text_to_text.py's FrozenTextEncoderWrapper,
    generalised since this script freezes two different encoder kinds)."""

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
        self.encoder.eval()          # frozen encoder never leaves eval mode
        return self


class FrozenTextEncoderWrapper(FrozenEncoderWrapper):
    def forward_tokens(self, *args, **kwargs):
        return self.encoder.forward_tokens(*args, **kwargs)


def build_model(device, d_model, half_precision):
    from models.OverallModel import MultimodalModel
    from models.Encoders.TextEncoder import createTextEnc
    from models.Encoders.OCREncoder import createOCREncoder

    model = MultimodalModel(dim=d_model, text_only=True).to(device)

    # ---- Frozen text encoder (enc_pre.py's text_train stage) --------------- #
    raw_text = createTextEnc(dim=d_model).to(device)
    best_text = find_weights("text_encoder", "best") or find_weights("text_encoder", "latest")
    if best_text:
        raw_text.load_weights(best_text, map_location=device)
        print(f"[ocr2t] frozen text encoder loaded from {os.path.basename(best_text)}")
    else:
        print("[ocr2t] WARNING: no trained text encoder found via optimal grep in "
              f"{WEIGHTS_DIR}; using a randomly initialised (untrained) text encoder")
    raw_text.eval()
    for p in raw_text.parameters():
        p.requires_grad_(False)
    frozen_text = FrozenTextEncoderWrapper(raw_text, half_precision).to(device)
    model.encoder_registry.remove_encoder("text")
    model.encoder_registry.add_encoder("text", frozen_text)

    # ---- Frozen OCR encoder (enc_pre.py's ocr_train stage) ------------------ #
    # createOCREncoder's architecture defaults (local/global/refiner layer
    # counts, window_size, patch_size, num_output_tokens) must match what
    # enc_pre.py used when it trained this checkpoint -- both files rely on
    # the same factory defaults (see models/Encoders/OCREncoder.py) and
    # neither overrides them, so this stays in sync automatically.
    raw_ocr = createOCREncoder(dim=d_model).to(device)
    best_ocr = find_weights(OCR_ENCODER_COMPONENT, "best") or find_weights(OCR_ENCODER_COMPONENT, "latest")
    if best_ocr:
        stage_gates.require("ocr_encoder", [best_ocr], how_to_run="sbatch ocr_read_pretrain.sh (its last step is the gate); to re-run only the gate: python ocr_read_pretrain.py --gate-only")
        raw_ocr.load_weights(best_ocr, map_location=device)
        print(f"[ocr2t] frozen OCR encoder loaded from {os.path.basename(best_ocr)}")
    elif stage_gates.mode() == "":
        raise RuntimeError(f"no OCR encoder weights {OCR_ENCODER_COMPONENT}_best|latest_epoch_*.pt in {WEIGHTS_DIR}: run ocr_read_pretrain.sh first (the first encoder, ocr_encoder, returned "
                           f"the same output for every page and is not used; STAGE_GATES=off|warn is for tests and mocks only)")
    else:
        print("[ocr2t] WARNING: no trained OCR encoder found via optimal grep in "
              f"{WEIGHTS_DIR}; using a randomly initialised (untrained) OCR encoder")
    raw_ocr.eval()
    for p in raw_ocr.parameters():
        p.requires_grad_(False)
    frozen_ocr = FrozenEncoderWrapper(raw_ocr, half_precision).to(device)
    model.encoder_registry.add_encoder("ocr", frozen_ocr)

    model.expert_registry.set_pipeline(
        text_encoder=frozen_text, combiner=model.combine, router=model.router,
    )

    # ---- Warm-start combine/router/expert_registry from this script's own -- #
    # ---- prior progress, if any (fresh stage start otherwise) -------------- #
    # "best" first, "latest" as a fallback (e.g. early in a run before any
    # val_loss improvement has landed yet, only "latest" exists) -- this is
    # the generic "give me the best available starting point" lookup used
    # everywhere else in this project (frozen encoders, text_output). A run
    # resuming its own exact mid-epoch progress needs "latest" specifically
    # and overrides this in train() (see train()'s resume logic) --
    # build_model() itself doesn't need to know or care whether it's being
    # called for a fresh stage, a resume, or another script reusing these
    # weights entirely.
    # Own progress first ('best', then 'latest'); with OCR2T_INIT_PREFIX set, the text_to_text run's combine, router and expert registry
    # (which holds the text_output decoder) when this script has no weights of its own yet. Never deletes a file over a schema mismatch.
    warm_start_component(model.combine, f"{STAGE_PREFIX}_combine", "combine", "combine", device)
    warm_start_component(model.router, f"{STAGE_PREFIX}_router", "router", "router", device)
    warm_start_component(model.expert_registry, f"{STAGE_PREFIX}_expert_registry", "expert_registry", "expert_registry", device)

    # Belt-and-suspenders: add_encoder() now matches the registered module's
    # own device (see EncRegistry.py), but re-syncing the whole model here
    # too costs nothing and catches this whole bug class regardless of how
    # a future encoder swap is implemented.
    model = model.to(device)
    return model


# --------------------------------------------------------------------------- #
# Core forward helpers (mirrors text_to_text.py's encode_to_state / teacher
# forcing, extended to also encode the document image)
# --------------------------------------------------------------------------- #
def encode_to_state(model, image_tensor, question):
    """image_tensor None = a text-only row (the replayed text_to_text rows): only the text encoder runs."""
    encodings = model.encode(image_tensor, "ocr") if image_tensor is not None else []
    encodings = model.encode(question, "text", encodings)
    combined, _, _ = model.combine(encodings)
    _, state = model.router(combined)
    return state


def teacher_forced_forward(expert, state, tgt_in):
    device = tgt_in.device
    T = tgt_in.size(1)
    emb = expert.token_embedding(tgt_in) * math.sqrt(expert.d_model)
    emb = emb + expert._sincos_pos_embed(T, device)
    tgt_mask = expert._causal_mask(T, device)
    weighted_h, ponder_cost = expert._recursive_decode(emb, state, None, tgt_mask)
    logits = expert.output_proj(weighted_h)
    return logits, ponder_cost


def koleo_loss(embeddings, chunk_size=16, eps=1e-8):
    """Sablayrolles et al. 2018: spreads the embeddings of a (small) batch out uniformly with -log(distance to the nearest neighbour), in chunks of
    `chunk_size`. The same function as in text_to_text.py and reasoning_to_text.py (duplicated, as the scripts are self-contained). Used here, when
    reward.koleo_coef > 0, on the pooled combine/router state of each optimizer batch so that the states of different questions and pages cannot all
    point the same way (the OCR fit mock reached a mean pairwise cosine of 0.995 without it)."""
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


def compute_task_loss(expert, state, target_text, codec, device, coefs, label_smoothing):
    """Composite training objective: teacher-forced CE (the differentiable
    proxy for the exact-match / ROUGE-L reward) plus small length, ponder-cost
    and Brier-calibration terms -- identical to text_to_text.py's version."""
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
    )
    return loss, ce.detach().item()


# --------------------------------------------------------------------------- #
# Self-correction: generate, intentionally corrupt, then train the model to
# catch its own mistake (see text_to_text.py's module docstring).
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


def self_correct_step(model, expert, codec, device, image_tensor, question, gold_answer, coefs, rng):
    with torch.no_grad():
        state = encode_to_state(model, image_tensor, question)
        gen_text, _ = expert.forward(state, max_length=HYPERPARAMS["global"]["max_target_len"])
        candidate = (gen_text[0] if gen_text else "").strip() or gold_answer

    corrupted = rng.random() < 0.5
    shown = corrupt_answer(candidate, rng) if corrupted else candidate
    verify_input = (
        f"Question: {question}\nProposed answer: {shown}\n"
        f"Is the proposed answer correct? Reply with exactly 'yes' or 'no'."
    )
    verify_target = "no" if corrupted else "yes"

    v_state = encode_to_state(model, image_tensor, verify_input)
    loss, _ = compute_task_loss(
        expert, v_state, verify_target, codec, device, coefs, label_smoothing=0.0,
    )
    return loss


# --------------------------------------------------------------------------- #
# Validation (teacher-forced CE, drives checkpoint/valloss) + reward metrics
# (free-run generation, logging only)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def validate(model, expert, codec, device, val_rows, coefs, sample_size, image_size):
    model.eval()
    rows = sample_rows(val_rows, min(sample_size, len(val_rows)), seed=0)
    total_ce, n = 0.0, 0
    for r in rows:
        image_tensor = _row_image_tensor(r, image_size, device)
        state = encode_to_state(model, image_tensor, r["input"])
        _, ce = compute_task_loss(expert, state, r["target"], codec.for_row(r) if hasattr(codec, "for_row") else codec, device, coefs,
                                  label_smoothing=0.0)
        total_ce += ce
        n += 1
    model.train()
    return total_ce / max(1, n)


@torch.no_grad()
def page_gap(model, expert, codec, device, val_rows, coefs, image_size, n=48):
    """The page-use control: the cross-entropy of the gold answer with the row's own page and with a white page, over n validation rows that have a page. A model that reads the page
    pays more without it; one that ignores it pays the same (the first stage's gap was 0.00004 nats). Returns {'real', 'blank', 'gap', 'n'} (None when no row has a page)."""
    model.eval()
    rows = [r for r in val_rows if r.get("image") is not None]
    rows = sample_rows(rows, min(n, len(rows)), seed=0)
    if not rows:
        model.train()
        return None
    blank = torch.ones(1, 3, image_size, image_size, device=device)
    real_ce = blank_ce = 0.0
    for r in rows:
        c = codec.for_row(r) if hasattr(codec, "for_row") else codec
        _, ce_r = compute_task_loss(expert, encode_to_state(model, _row_image_tensor(r, image_size, device), r["input"]), r["target"], c, device, coefs, label_smoothing=0.0)
        _, ce_b = compute_task_loss(expert, encode_to_state(model, blank, r["input"]), r["target"], c, device, coefs, label_smoothing=0.0)
        real_ce, blank_ce = real_ce + ce_r, blank_ce + ce_b
    model.train()
    return {"real": real_ce / len(rows), "blank": blank_ce / len(rows), "gap": (blank_ce - real_ce) / len(rows), "n": len(rows)}


class PageTripwire:
    """Logs the page gap at every evaluation and stops the run (exit code 4: torchrun then ends the other ranks) when it is still below MIN_PAGE_GAP at the GAP_CHECK_AFTER-th one."""

    def __init__(self, min_gap=None, after=None):
        self.min_gap = MIN_PAGE_GAP if min_gap is None else min_gap
        self.after = GAP_CHECK_AFTER if after is None else after
        self.evals = 0

    def check(self, step, gap):
        if gap is None:
            return
        print(f"  [page-gap] step {step}: answer cross-entropy with the page {gap['real']:.4f} | with a white page {gap['blank']:.4f} | gap {gap['gap']:.4f} nats (n={gap['n']})", flush=True)
        self.evals += 1
        if self.min_gap > 0 and self.evals >= self.after and gap["gap"] < self.min_gap:
            print(f"\n[TRIPWIRE] after {self.evals} evaluations (step {step}) the answers cost {gap['gap']:.4f} nats less with the page than with a white one (threshold {self.min_gap}): the model "
                  f"does not use the page. Stopping instead of training on. This is the failure of the first OCR run; the encoder gate and the notes are in Logs/STAGE_GATES.md and "
                  f"Logs/CHANGELOG_ocr_to_text.md Round 11. OCR2T_MIN_PAGE_GAP=0 switches the tripwire off.", flush=True)
            sys.exit(4)


@torch.no_grad()
def evaluate_rewards(model, expert, val_rows, sample_size, seed, image_size, device):
    model.eval()
    rows = sample_rows(val_rows, min(sample_size, len(val_rows)), seed=seed)
    rewards = []
    # Print a couple of real (prediction, target) pairs every call -- see
    # text_to_text.py's identical addition for why: an aggregate reward
    # stuck near 0 is ambiguous (genuinely-hard task vs. degenerate
    # generation) without actually looking at what's being generated.
    for i, r in enumerate(rows):
        image_tensor = _row_image_tensor(r, image_size, device)
        state = encode_to_state(model, image_tensor, r["input"])
        # Greedy, not the default temperature=1.0/top_k=50 sampling used for
        # training-time exploration (see self_correct_step) -- see
        # text_to_text.py's evaluate_rewards for the full rationale.
        gen, _ = expert.forward(state, max_length=HYPERPARAMS["global"]["max_target_len"],
                                top_k=1)
        pred = gen[0] if gen else ""
        reward = compute_reward_metric(pred, r["target"], r.get("aux", ""))
        rewards.append(reward)
        if i < 2:
            print(f"  [reward-sample] {r.get('source', 'docvqa')}: pred={display_text(pred)!r} target={display_text(r['target'])!r} reward={reward:.3f}")
    model.train()
    return sum(rewards) / max(1, len(rewards))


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

    print("\n===== TUNING: ocr_to_text =====")
    ensure_dataset_ready()
    train_rows = load_rows(TRAIN_DIR)
    val_rows = load_rows(VAL_DIR)
    gcfg = HYPERPARAMS["global"]
    tune_train = sample_rows(train_rows, gcfg["tune_train_subset"], seed=1)
    tune_val = sample_rows(val_rows, gcfg["tune_val_subset"], seed=2)
    print(f"[data] tuning on {len(tune_train)} train / {len(tune_val)} val rows")

    codec = SpmCodec(max_len=gcfg["max_target_len"])
    space = dict(HYPERPARAMS["search_space"])
    if INIT_PREFIX:
        # Starting from trained text_to_text weights, the default range (up to 1e-3) is made for a fresh start: the trial objective only
        # sees DocVQA validation rows, so a very high rate that learns pages fastest would be chosen while wrecking the text answers.
        space["learning_rate"] = WARM_START_LR_RANGE
        print(f"[tune] OCR2T_INIT_PREFIX is set: learning rate searched in {WARM_START_LR_RANGE} instead of {HYPERPARAMS['search_space']['learning_rate']}")
    budget = HYPERPARAMS["tune_budget_batches"]
    d_model = gcfg["d_model"]
    image_size = gcfg["image_size"]
    coefs = HYPERPARAMS["reward"]

    os.makedirs(STUDY_DIR, exist_ok=True)
    study = optuna.create_study(
        study_name="ocr_to_text",
        storage=f"sqlite:///{os.path.join(STUDY_DIR, 'ocr_to_text.db')}",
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
                image_tensor = _load_doc_image_tensor(row["image"], image_size).to(device)
                state = encode_to_state(model, image_tensor, row["input"])
                loss, _ = compute_task_loss(expert, state, row["target"], codec, device,
                                            coefs, hp["label_smoothing"])
                (loss / hp["batch_size"]).backward()
                accum += 1
                if accum == hp["batch_size"]:
                    optimizer.step()
                    optimizer.zero_grad()
                    accum = 0

            val_loss = validate(model, expert, codec, device, tune_val, coefs,
                                sample_size=len(tune_val), image_size=image_size)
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
    out = os.path.join(STUDY_DIR, "ocr_to_text_best_hparams.json")
    with open(out, "w") as f:
        json.dump(best_hp, f, indent=2)
    print(f"\nBest ocr_to_text hyperparameters: {best_hp}")
    print(f"Saved to {out}")
    return best_hp


def load_best_hparams():
    path = os.path.join(STUDY_DIR, "ocr_to_text_best_hparams.json")
    if os.path.isfile(path):
        with open(path) as f:
            hp = json.load(f)
        hp.setdefault("lr_min_scale", HYPERPARAMS["defaults"]["lr_min_scale"])
        hp.update(_HP_OVERRIDES)
        return hp
    print("[train] no tuned hyperparameters found; using defaults")
    return {**HYPERPARAMS["defaults"], **_HP_OVERRIDES}


# --------------------------------------------------------------------------- #
# Full (resumable) training over the entire compiled dataset
# --------------------------------------------------------------------------- #
def train(device, rank=0, world_size=1):
    from dist_utils import barrier, broadcast_parameters, is_main_process, rank0_first, sync_gradients

    is_distributed = world_size > 1
    main = is_main_process(rank)
    if main:
        print("\n===== TRAINING: ocr_to_text =====")
        checkpoint_space_preflight(WEIGHTS_DIR, CKPT_PREFLIGHT_GB)
    rank0_first(rank, world_size, ensure_dataset_ready)
    train_rows = load_rows(TRAIN_DIR)
    val_rows = load_rows(VAL_DIR)
    if main:
        print(f"[data] train rows: {len(train_rows)} | val rows: {len(val_rows)}")

    hp = load_best_hparams()
    gcfg = HYPERPARAMS["global"]
    coefs = HYPERPARAMS["reward"]
    d_model = gcfg["d_model"]
    image_size = gcfg["image_size"]

    # OCR2T_REPLAY: text_to_text rows mixed in every epoch (a new window of them each time) and into validation, so the text answers learned
    # before this stage are not forgotten while the page reading is learned. Off by default.
    base_train_rows, replay_pools, replay_total = train_rows, None, 0
    replay_caps = {}
    if main:
        layer = text_layer()
        marker = text_escape.write_marker(WEIGHTS_DIR, OWN_PREFIX, layer)
        print(f"[ocr2t] text layer: {layer or 'off'}" + (f" (marker {os.path.basename(marker)} written beside the weights)" if marker else ""))
    if OCR_REPLAY:
        # rows are read in the stage's own character space (t2t_replay converts them when the dataset's differs) and with their own token caps
        text_train = t2t_replay.read_rows(T2T_DATA_DIR, REPLAY_TAG, "train", OCR_REPLAY["sources"], text_layer(), meta=REPLAY_META,
                                          per_source_cap=REPLAY_POOL, seed=gcfg["seed"] + 4)
        text_val = t2t_replay.read_rows(T2T_DATA_DIR, REPLAY_TAG, "val", OCR_REPLAY["sources"], text_layer(), meta=REPLAY_META,
                                        per_source_cap=None, seed=gcfg["seed"] + 5)
        replay_caps = t2t_replay.target_caps(REPLAY_META, OCR_REPLAY["sources"])
        replay_total = replay_row_count(OCR_REPLAY["fraction"], len(base_train_rows))
        replay_pools = build_replay_pools(text_train, OCR_REPLAY["sources"], gcfg["seed"] + 2)
        extra_val, avail = replay_val_rows(text_train, text_val, OCR_REPLAY["sources"],
                                           replay_row_count(OCR_REPLAY["fraction"], len(val_rows)), gcfg["seed"] + 3)
        if not extra_val:
            raise RuntimeError("OCR2T_REPLAY left no validation rows of the replay sources (every question also occurs in training)")
        val_rows = val_rows + extra_val
        train_rows = base_train_rows + replay_rows_for_epoch(replay_pools, replay_total, 0)
        if main:
            shares = dict(zip(OCR_REPLAY["sources"], split_evenly(replay_total, len(OCR_REPLAY["sources"]))))
            print(f"[data] OCR2T_REPLAY={OCR_REPLAY['fraction']}: +{replay_total} text_to_text rows per epoch {shares} "
                  f"(a new window of pools of {({k: len(v) for k, v in replay_pools.items()})} each epoch), "
                  f"+{len(extra_val)} clean validation rows (available after the filter {avail}); "
                  f"train rows per epoch {len(train_rows)} | val rows {len(val_rows)}")
    if main:
        print(f"[ocr2t] starting point: " + (f"OCR2T_INIT_PREFIX={INIT_PREFIX} (used while no ocr2t_* weights exist)" if INIT_PREFIX
                                             else "this script's own weights, else fresh (no OCR2T_INIT_PREFIX)"))

    model = build_model(device, d_model, gcfg["half_precision_encoder"])
    expert = model.expert_registry.get_expert("text_output")
    codec = RowCodec(gcfg["max_target_len"], caps={**TARGET_CAPS, **replay_caps} if replay_caps else None)
    if main and replay_caps:
        print(f"[ocr2t] replayed targets keep their own token caps: {replay_caps}")

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=hp["learning_rate"], weight_decay=hp["weight_decay"],
    )

    epochs = HYPERPARAMS["epochs"]
    batch_size = hp["batch_size"]
    # Per-rank row count: truncated to a multiple of (batch_size * world_size)
    # so every rank's shard is itself an exact multiple of batch_size -- see
    # text_to_text.py's train() for the full reasoning (identical scheme).
    usable_rows = len(train_rows) - (len(train_rows) % (batch_size * world_size))
    rows_per_rank = usable_rows // world_size
    n_opt_steps_per_epoch = max(1, rows_per_rank // batch_size)
    total_steps = n_opt_steps_per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(hp["warmup_steps"], total_steps, hp["lr_min_scale"]),
    )

    # ---- Resume from the latest checkpoint if present ---------------------- #
    # build_model() already warm-started combine/router/expert_registry from
    # whatever's on disk (preferring 'best'). If ocr2t_expert_registry's own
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
    er_path, training_state = _load_weights_with_fallback(model.expert_registry, f"{STAGE_PREFIX}_expert_registry", device)
    if training_state:
        for module, name in ((model.combine, f"{STAGE_PREFIX}_combine"), (model.router, f"{STAGE_PREFIX}_router")):
            _load_weights_with_fallback(module, name, device)
        optimizer.load_state_dict(training_state["optimizer_state"])
        # training_state was loaded via ExpertRegistry.load_weights(...,
        # map_location=device) -- on a GPU rank that remaps every tensor in
        # the checkpoint, including this one, onto the GPU. set_rng_state()
        # rejects anything but a plain CPU torch.ByteTensor, so it must be
        # moved back explicitly regardless of where map_location put it.
        torch.set_rng_state(training_state["rng"].cpu())
        global_step, best_val = training_state["global_step"], training_state["best_val_loss"]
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
    tripwire = PageTripwire()
    self_correct_p = coefs["self_correct_prob"]
    koleo_coef = coefs["koleo_coef"]
    val_sample = min(len(val_rows), 500)
    if main and koleo_coef > 0:
        print(f"[ocr2t] state-diversity (KoLeo) term on, coefficient {koleo_coef}")

    model.train()
    for epoch in range(start_epoch, epochs):
        if replay_pools:
            train_rows = base_train_rows + replay_rows_for_epoch(replay_pools, replay_total, epoch)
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
            image_tensor = _row_image_tensor(row, image_size, device)
            state = encode_to_state(model, image_tensor, row["input"])
            loss, ce = compute_task_loss(expert, state, row["target"], codec.for_row(row), device,
                                         coefs, hp["label_smoothing"])

            if rng.random() < self_correct_p:
                loss = loss + coefs["self_correct_coef"] * self_correct_step(
                    model, expert, codec, device, image_tensor, row["input"],
                    row["target"], coefs, rng,
                )

            (loss / batch_size).backward()
            accum += 1

            if accum == batch_size:
                koleo_note = ""
                if koleo_coef > 0:
                    # Each row's graph was freed by its own backward() above, so the batch's rows are encoded once more (pages and questions through
                    # the frozen encoders, then combine and router) to get a live graph for the diversity term; its gradient joins this optimizer step.
                    koleo_rows = [train_rows[order[j]] for j in range(i - batch_size + 1, i + 1)]
                    koleo_states = torch.stack([encode_to_state(model, _row_image_tensor(r, image_size, device), r["input"]).mean(dim=1).squeeze(0)
                                                for r in koleo_rows], dim=0)
                    koleo_val = koleo_loss(koleo_states)
                    (koleo_coef * koleo_val).backward()
                    koleo_note = f" koleo={koleo_val.item():.4f}"
                sync_gradients(model.parameters(), world_size)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum = 0
                batch_idx += 1
                global_step += 1

                if main and global_step % 50 == 0:
                    print(f"  e{epoch} row{i} step{global_step} "
                          f"source={row['source']} ce={ce:.4f}{koleo_note} "
                          f"lr={scheduler.get_last_lr()[0]:.2e}")
                    wandb_log({"train/ce_loss": ce, "train/lr": scheduler.get_last_lr()[0],
                              "epoch": epoch, "row": i})

                # Rank-0-only: no collective involved, so other ranks just
                # move on to their next row instead of waiting.
                if main and global_step % eval_every == 0:
                    val = validate(model, expert, codec, device, val_rows, coefs,
                                   val_sample, image_size)
                    best_val = min(best_val, val)
                    reward = evaluate_rewards(model, expert, val_rows, sample_size=200,
                                              seed=global_step, image_size=image_size,
                                              device=device)
                    print(f"  [val] step {global_step}: val_loss={val:.4f} "
                          f"(best={best_val:.4f}) reward={reward:.3f}")
                    gap = page_gap(model, expert, codec, device, val_rows, coefs, image_size)
                    wandb_log({"val/loss": val, "val/reward": reward, **({"val/page_gap": gap["gap"]} if gap else {})})
                    tripwire.check(global_step, gap)
                    save_checkpoint(model, optimizer, epoch, i + 1, global_step, best_val,
                                    val_loss=val)
                elif main and global_step % ckpt_every == 0:
                    save_checkpoint(model, optimizer, epoch, i + 1, global_step, best_val)

        # ---- End-of-epoch validation + checkpoint --------------------------- #
        barrier(is_distributed)
        start_row = 0
        if not main:
            continue
        val = validate(model, expert, codec, device, val_rows, coefs, val_sample, image_size)
        best_val = min(best_val, val)
        reward = evaluate_rewards(model, expert, val_rows, sample_size=300, seed=epoch,
                                  image_size=image_size, device=device)
        print(f"[epoch {epoch}] val_loss={val:.4f} (best={best_val:.4f}) reward={reward:.3f}")
        tripwire.check(global_step, page_gap(model, expert, codec, device, val_rows, coefs, image_size))
        wandb_log({"val/epoch_loss": val, "epoch": epoch})
        save_checkpoint(model, optimizer, epoch, len(order), global_step, best_val,
                        val_loss=val, epoch_complete=True)

    barrier(is_distributed)
    if not main:
        return
    # 'best'/'latest' are maintained continuously by save_checkpoint (see its
    # docstring), so no finalize step is needed here -- just read them. The
    # embedded training-state payload is no longer needed now that training
    # has genuinely finished, so it's stripped from ocr2t_expert_registry's
    # tagged files (keeping the weights themselves, unlike the old wrapper
    # file, which was dropped outright).
    _require_last_checkpoint_saved()
    _strip_training_state(f"{STAGE_PREFIX}_expert_registry")
    best_text_output = find_weights(f"{STAGE_PREFIX}_text_output", "best")
    latest_text_output = find_weights(f"{STAGE_PREFIX}_text_output", "latest")
    print("\n[done] ocr_to_text training complete.")
    print("[next] acceptance of this stage: sbatch eval_ocr_docvqa.sh (the page controls); the phase 'ocr_reason' and the OCR RL do not start until its gate 'ocr_stage' has passed.")
    print(f"[optimal weights] text_output -> {best_text_output or latest_text_output}")
    print(f"[latest weights] text_output -> {latest_text_output}")


# --------------------------------------------------------------------------- #
# Stage driver
# --------------------------------------------------------------------------- #
def run_stages(args, device, rank=0, world_size=1):
    """The tune stage stays single-process (rank 0 only, other ranks idle at
    a barrier) -- see dist_utils.py's module docstring. The train stage runs
    on every rank via train()'s own distributed handling."""
    from dist_utils import barrier, is_main_process

    is_distributed = world_size > 1
    main = is_main_process(rank)
    check_data_mode(write=main)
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

    if "train" not in progress["completed"]:
        if main:
            init_wandb(args.wandb_key, "train")
        train(device, rank=rank, world_size=world_size)
        if main:
            mark_stage_done("train")
            finish_wandb()

    if main:
        print("\nAll ocr_to_text stages complete.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="OCR-to-text fine-tuning.")
    p.add_argument("--token", default="_", help="Hugging Face token.")
    p.add_argument("--wandb_key", default="_", help="Weights & Biases API key.")
    p.add_argument("--prepare_data_only", action="store_true",
                   help="Compile + split the dataset, then exit.")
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
    if EXT_MODE and main_process:
        print(f"[data] extended data options: {DATA_MODE} (folder {os.path.dirname(TRAIN_DIR)})")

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
