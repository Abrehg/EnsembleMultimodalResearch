"""
The v2 mixes of reasoning_to_text.py (R2T_MIX=v2; CHANGELOG_r2t_data.md, Round 1). Opt-in: nothing here runs unless R2T_MIX=v2 is set.

The user's mixes of 2026-11-10 (Logs/CHANGELOG_reasoning_to_text.md, "Review 2026-11-10 (evening)") for the five reasoning phases, with the rule "no second
dataset for a VAE phase: expand the existing one". One data folder per modality, every row tagged with a TIER:

    text   (trm_text trains on tier base, vae_text on base + extra)   <DATA_DIR>/v2/text/<source>/
    ocr    (trm_ocr)                                                  <DATA_DIR>/v2/ocr/<source>/
    rl_text (the RL sets that are not images)                         <DATA_DIR>/v2/rl_text/<source>/
    images (vae_image: the image stage's own store, base + extra)     image_to_text_data/ext_<slug>/  (img2t_data.py; IMG2T_EXTRA adds the extra rows)
    rl     = the vae_image rows (a sample of them) + rl_text

A source folder is the one of img2t_data.SourceWriter: train.jsonl, val.jsonl, images.bin, images.idx.json, DONE.json (text rows have image_key null).
A source is skipped when its DONE.json matches the options; a crash leaves finished sources. A problem is validation or training by a hash of its text
(`keyed_val`), the same in every phase and tier, so a GSM8K problem that is validation as text is validation as a rendered page too, and a row added later
(an extra source) never moves another row across the split.

Worked solutions come from the datasets (NuminaMath, GSM8K, MetaMathQA, OpenMathInstruct-2, AQuA-RAT, MathInstruct, hendrycks_math, StrategyQA / QASC facts,
HotpotQA supporting sentences, FinQA programs, TAT-QA / TAT-DQA derivations): no Qwen trajectories (reasoning_to_text.py skips traj_gen under v2).

Standard library at import; PIL, pyarrow, requests and huggingface_hub are imported when a build needs them. Tests inject the Hub through `Env`.
"""
import collections
import glob
import hashlib
import heapq
import io
import json
import math
import os
import random
import re
import sys
import time
import zipfile

import img2t_data as I

MIX_V2 = "v2"
MIX_V3 = "v3"          # the arms-and-modalities path of 2026-11-16 (CHANGELOG_reasoning_to_text.md Round 10): the v2 data layer, other phases
FORMAT_VERSION = 2          # 2: the keyed split ignores the source, repeated problems are removed, every math source is decontaminated (a v1 build is rebuilt)
VAL_FRACTION = 0.05

# ---- the sources of the v2 mixes ------------------------------------------------------------------------------------------------------------------------
TEXT_BASE = ["numinamath", "gsm8k", "commonsenseqa", "logi_glue", "truthfulqa", "metamath", "openmath2", "ruletaker", "strategyqa", "drop", "qasc", "finqa"]
TEXT_EXTRA = ["aqua_rat", "mathinstruct", "hendrycks_math", "hotpot_qa", "tat_qa"]           # (+ the second NuminaMath slice, tier extra, in the numinamath folder)
TEXT_SOURCES_V2 = TEXT_BASE + TEXT_EXTRA
OCR_SOURCES_V2 = ["docvqa", "rendered_logic", "rendered_math", "tatdqa", "rendered_drop", "rendered_finqa", "rendered_tatqa", "step_check"]
IMAGE_SOURCES_V2 = ["clevr", "clevr_math", "geoqa", "chartqa", "gqa", "vqav2", "textvqa"]
RL_TEXT_SOURCES = ["deepscaler", "openr1", "eurus", "bigmath"]
OCR_IMAGE_SOURCES_V2 = set(OCR_SOURCES_V2)
NO_REASONING_V2 = {"truthfulqa", "commonsenseqa", "vqav2", "textvqa"}
REASONING_V2 = (set(TEXT_SOURCES_V2) | set(OCR_SOURCES_V2) | set(IMAGE_SOURCES_V2) | set(RL_TEXT_SOURCES)) - NO_REASONING_V2
MATH_ANSWER_SOURCES = {"metamath", "openmath2", "aqua_rat", "mathinstruct", "hendrycks_math", "deepscaler", "openr1", "eurus", "bigmath"}
TAT_SOURCES = {"tat_qa", "tatdqa", "rendered_tatqa", "finqa", "rendered_finqa"}

DEFAULT_CAPS = {            # questions kept per source (None = all); R2T_OVERRIDES data.<name>_cap changes them
    "numinamath_base_cap": 60000, "numinamath_extra_cap": 30000, "metamath_cap": 40000, "openmath2_cap": 100000, "ruletaker_cap": 30000, "drop_cap": 30000,
    "aqua_rat_cap": 20000, "mathinstruct_cap": 15000, "hotpot_qa_cap": 20000,
    "rendered_logic_cap": None, "rendered_math_cap": 5000, "rendered_drop_cap": 10000, "rendered_finqa_cap": None, "rendered_tatqa_cap": 10000, "step_check_cap": 10000,
    "deepscaler_cap": None, "openr1_cap": 30000, "eurus_cap": 30000, "bigmath_cap": 30000, "rl_image_cap": 60000,
}

PHASES_V2 = {
    "trm_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("tune", "train"), "replay": ()},
    "trm_ocr": {"folder": "ocr", "tiers": ("base",), "sources": OCR_SOURCES_V2, "predecessor": "trm_text", "stages": ("train",), "replay": ("trm_text",)},
    "vae_text": {"folder": "text", "tiers": ("base", "extra"), "sources": TEXT_SOURCES_V2, "predecessor": "trm_ocr", "stages": ("train",), "replay": ("trm_ocr",)},
    "vae_image": {"folder": "images", "tiers": ("base", "extra"), "sources": IMAGE_SOURCES_V2, "predecessor": "vae_text", "stages": ("train",),
                  "replay": ("trm_text", "trm_ocr")},
    "rl": {"folder": "rl", "tiers": ("base", "extra"), "sources": IMAGE_SOURCES_V2 + RL_TEXT_SOURCES, "predecessor": "vae_image", "stages": ("train",),
           "replay": ("trm_text", "trm_ocr")},
}
FOLDER_SOURCES = {"text": TEXT_SOURCES_V2, "ocr": OCR_SOURCES_V2, "rl_text": RL_TEXT_SOURCES}

# v3 (2026-11-16): the two text arms are matched (same rows, same hyper-parameters, both from cb); the VAE of arm B is guided by the worked solution (ReGuLaR); the phases
# after them continue from the architecture the user picks (R2T_ARCH); reinforcement learning is split into a part that needs no images (before the student fine-tuning) and a
# part that does (after the image stages). `predecessor` of ocr_reason is filled from R2T_ARCH by reasoning_phases(); image_reason and rl_image are defined but not yet wired
# (their warm start combines the image stage's combine/router/decoder with the reasoning expert of rl_text): "ready": False makes the script refuse them with that explanation.
PHASES_V3 = {
    "trm_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("tune", "train"), "replay": (), "vae": False, "kind": "folder"},
    "trmvae_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("train",), "replay": (), "vae": "guided", "kind": "folder"},
    # the decoder-only CONTROL of the two arms (Round 11 of CHANGELOG_reasoning_to_text.md): the same rows, start weights, tuned hyper-parameters and loss terms, but no row goes through the
    # reasoning expert ("reasoning": False). What it separates: the matched evaluation's gain over `cb` mixes what the stage's training teaches the decoder (the answer formats of these
    # sources, the worked-solution writing) with what the reasoning module adds; only an arm that gets the first without the second can tell them apart.
    "dec_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("train",), "replay": (), "vae": False, "kind": "folder", "reasoning": False},
    # the DEPTH-TRAINED arm (Round 12): arm A's rows, start weights, tuned hyper-parameters and loss terms, but the TRM block runs a fixed number of recursive steps per row (sampled in
    # training, no halting) and the decoder is also trained to read the state after every intermediate step (deep supervision). Its weights have their own prefix, reasoning_trm2_text, so
    # arm A's files are never touched. Why: the analysis of arm A (RUNS_CATALOG.md section 48) found that ACT halted after the first step, so the recursion was never exercised.
    "trm2_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("train",), "replay": (), "vae": False, "kind": "folder", "recursion": "v2"},
    # the CONTEXT arms (Round 15): trm2 plus the question's token-level features as extra memory of the block (the combine encoder's pre-pooling output, the same tokens the decoder's optional
    # token memory reads, but given to the BLOCK and never to the decoder, so the decoder stays the control's). Why: the block reads only the pooled router state, in which digits are largely
    # gone, and the TRM it follows reasons over its input tokens. trm3p is the one-pass ablation (depth 1, nothing to supervise between steps): what the tokens give without recursion.
    "trm3_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("train",), "replay": (), "vae": False, "kind": "folder", "recursion": "v2", "context": "tokens"},
    "trm3p_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("train",), "replay": (), "vae": False, "kind": "folder", "recursion": "v2", "context": "tokens",
                   "depth": ((1, 1), 1)},                      # (the range a training call draws its depth from, the evaluation depth): one step, always
    # the READABLE, STEERABLE chain of thought (Logs/REASONING_COT_DESIGN.md, 2026-12-07): the block runs a fixed number of steps with the question's tokens as context; the text decoder
    # reads every step but the last as a short thought (the headline of a chunk of the worked solution) and the last as the answer; a thought can be steered by a guide text.
    "cot_text": {"folder": "text", "tiers": ("base",), "sources": TEXT_BASE, "predecessor": None, "stages": ("train",), "replay": (), "vae": False, "kind": "folder", "recursion": "v2",
                 "context": "tokens", "readout": True},
    "ocr_reason": {"folder": "ocr", "tiers": ("base",), "sources": OCR_SOURCES_V2, "predecessor": "ARCH", "stages": ("train",), "replay": ("trm_text",), "vae": "ARCH", "kind": "folder", "needs_aligned": True},
    "rl_text": {"folder": "rl_text", "tiers": ("base", "extra"), "sources": RL_TEXT_SOURCES, "predecessor": "ocr_reason", "stages": ("train",),
                "replay": ("trm_text", "ocr_reason"), "vae": "ARCH", "kind": "rl_text"},
    "image_reason": {"folder": "images", "tiers": ("base", "extra"), "sources": IMAGE_SOURCES_V2, "predecessor": "rl_text", "stages": ("train",),
                     "replay": ("trm_text", "ocr_reason"), "vae": "ARCH", "kind": "images", "ready": False},
    "rl_image": {"folder": "rl", "tiers": ("base", "extra"), "sources": IMAGE_SOURCES_V2 + RL_TEXT_SOURCES, "predecessor": "image_reason", "stages": ("train",),
                 "replay": ("trm_text", "ocr_reason"), "vae": "ARCH", "kind": "rl_mixed", "ready": False},
}


def parse_mix(raw):
    """None (the original five phases), "v2" or "v3". Anything else raises. v3 reads and writes the v2 data layer (folders, markers, progress-file names)."""
    text = (raw or "").strip().lower()
    if text in ("", "v1"):
        return None
    if text in (MIX_V2, MIX_V3):
        return text
    raise ValueError(f"R2T_MIX={raw!r}: expected v2 or v3 (or unset / v1 for the original mixes)")


def data_layer(mix):
    """The name the data folders, markers and progress files carry: v3 shares v2's."""
    return MIX_V2 if mix in (MIX_V2, MIX_V3) else mix


ARCHS = {"trm": "trm_text", "trmvae": "trmvae_text", "cot": "cot_text"}        # R2T_ARCH: the text phase whose weights the later phases continue from


def parse_arch(raw):
    text = (raw or "").strip().lower()
    if not text:
        return None
    if text not in ARCHS:
        raise ValueError(f"R2T_ARCH={raw!r}: expected one of {sorted(ARCHS)} (the architecture the later phases continue from: trm = TRM only, trmvae = TRM + guided VAE, cot = the readable, steerable chain of thought)")
    return text


# =========================================================================== #
# Text helpers: hashing, the keyed split, sampling, word limits
# =========================================================================== #
def h64(*parts):
    return int(hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:15], 16)


def keyed_val(source_family, key, seed, fraction=VAL_FRACTION):
    """True when the problem `key` is a validation problem: a hash of the key (the problem's text) and the seed ALONE, so the same in every phase, tier AND SOURCE:
    a problem that occurs in two sources (GSM8K problems are in NuminaMath, OpenMathInstruct-2 and the rendered pages too) is validation in all of them or in none.
    `source_family` is accepted for the callers' sake and ignored (the first version hashed it, which put 437 of 15,559 validation problems into another source's
    training split)."""
    return (h64("val", seed, key) % 100000) < fraction * 100000


def norm_words(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def fit_words(text, cap):
    """`text` when it has at most `cap` words, else None (a row is skipped, never cut: a cut problem is unanswerable)."""
    return text if cap is None or len(str(text).split()) <= cap else None


def sample_stream(rows, k, tag, seed, key_fn):
    """The k rows with the smallest hash of (seed, tag, key): a deterministic uniform sample that needs one pass and k rows in memory. k None = all."""
    if k is None:
        return list(rows)
    heap = []                                              # max-heap through negated hashes
    for r in rows:
        hv = h64("sample", seed, tag, key_fn(r))
        if len(heap) < k:
            heapq.heappush(heap, (-hv, id(r), r))
        elif -heap[0][0] > hv:
            heapq.heapreplace(heap, (-hv, id(r), r))
    return [r for _, _, r in sorted(heap, key=lambda t: -t[0])]


def unique_by(rows, key_fn):
    """The rows with the first occurrence of each key only (a repeated problem: MetaMathQA and OpenMathInstruct-2 hold several solutions of one problem, RuleTaker and
    DROP repeat identical rows). Sampling by hash of the problem would otherwise take every copy of a chosen problem and spend the cap on repeats."""
    seen = set()
    for r in rows:
        k = key_fn(r)
        if k not in seen:
            seen.add(k)
            yield r


class Decontaminator:
    """Rows whose problem shares a 13-word run (or, for a short problem, the whole normalised text) with a test question are dropped (the GSM8K and MATH tests
    for MetaMathQA / OpenMathInstruct-2, which derive from those training sets)."""

    def __init__(self, test_questions, n=13):
        self.n, self.grams, self.short = n, set(), set()
        for q in test_questions:
            w = norm_words(q)
            if len(w) < n:
                self.short.add(" ".join(w))
            for i in range(len(w) - n + 1):
                self.grams.add(hash(tuple(w[i:i + n])))

    def contaminated(self, text):
        w = norm_words(text)
        if len(w) < self.n:
            return " ".join(w) in self.short
        return any(hash(tuple(w[i:i + self.n])) in self.grams for i in range(len(w) - self.n + 1))


# =========================================================================== #
# Answer matchers (used by reasoning_to_text.compute_reward_metric)
# =========================================================================== #
_LATEX_DROP = [r"\\left", r"\\right", r"\\!", r"\\,", r"\\;", r"\\ ", r"\\displaystyle", r"\\%", r"\^\{\\circ\}", r"\^\\circ", r"\\mathrm", r"\\textbf"]


def strip_math(text):
    """A final answer in a comparable form: no $ or \\boxed{} or \\text{}, \\dfrac as \\frac, no spaces, no trailing period, thousands commas removed."""
    t = str(text).replace("$", "").strip()
    m = re.search(r"\\boxed\{(.*)\}\s*$", t)
    if m:
        t = m.group(1)
    t = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}", r"\1", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for pat in _LATEX_DROP:
        t = re.sub(pat, "", t)
    t = t.replace("\\%", "").replace("%", "")
    t = re.sub(r"\s+", "", t).rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    return t.lower()


def to_number(t):
    """A float for '12', '-3.5', '1/2', '\\frac{1}{2}', '\\frac12', else None."""
    t = strip_math(t)
    m = re.fullmatch(r"(-?)\\frac\{?(-?\d+(?:\.\d+)?)\}?\{?(-?\d+(?:\.\d+)?)\}?", t)
    if m:
        try:
            return (-1.0 if m.group(1) else 1.0) * float(m.group(2)) / float(m.group(3))
        except (ValueError, ZeroDivisionError):
            return None
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", t)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except ZeroDivisionError:
            return None
    try:
        return float(t)
    except ValueError:
        return None


def math_answer_match(prediction, golds, rel_tol=1e-6):
    """1.0 when the prediction equals a gold answer as a normalised string or as a number (fractions included), else 0.0."""
    p, pn = strip_math(prediction), to_number(prediction)
    for g in golds:
        if not str(g).strip():
            continue
        if p == strip_math(g) and p != "":
            return 1.0
        gn = to_number(g)
        if pn is not None and gn is not None and abs(pn - gn) <= rel_tol * max(1.0, abs(gn)):
            return 1.0
    return 0.0


_SCALE_WORDS = {"thousand", "million", "billion", "percent", "percentage"}


def _tat_clean(t):
    t = str(t).lower().replace("$", "").replace(",", "").replace("%", " ")
    return " ".join(w for w in re.split(r"\s+", t) if w and w not in _SCALE_WORDS)


def tat_match(prediction, golds, rel_tol=0.01):
    """FinQA / TAT-QA / TAT-DQA answers: numbers within 1 % (scale words, $, % and commas ignored), else the same words in any order."""
    pc = _tat_clean(prediction)
    try:
        pv = float(pc)
    except ValueError:
        pv = None
    for g in golds:
        gc = _tat_clean(g)
        if not gc:
            continue
        if pc == gc or sorted(pc.replace(",", " ").split()) == sorted(gc.replace(",", " ").split()):
            return 1.0
        try:
            gv = float(gc)
        except ValueError:
            continue
        if pv is not None and abs(pv - gv) <= rel_tol * max(1e-9, abs(gv)):
            return 1.0
    return 0.0


# =========================================================================== #
# Pages: the TrueType font finder of the OCR stage (the Pillow 9.4 bitmap font cannot write an en dash) and the page renderer
# =========================================================================== #
FONT_ENV = "R2T_FONT"
_FONT_CACHE = {}


def font_candidates():
    prefix = sys.prefix
    found = [os.path.join(prefix, "fonts", "DejaVuSans.ttf")]
    found += sorted(glob.glob(os.path.join(prefix, "lib", "python*", "site-packages", "matplotlib", "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")))
    found += ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
              "/Library/Fonts/Arial Unicode.ttf"]
    return found


def page_font(font_px):
    """(font, description): the file named by R2T_FONT, else Pillow's sized default font (10.1 and later), else the first TrueType file of font_candidates().
    Raises when there is none (see ocr_to_text.page_font: the cluster's Pillow 9.4 default font fails on non-Latin-1 characters)."""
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
        except TypeError:
            for path in font_candidates():
                if os.path.isfile(path):
                    try:
                        found = (ImageFont.truetype(path, font_px), path)
                        break
                    except OSError:
                        continue
    if found is None:
        raise RuntimeError(f"no TrueType font for the rendered pages: Pillow has no sized default font and none of {font_candidates()} exists. "
                           f"Set {FONT_ENV}=<path of a .ttf file, for example DejaVuSans.ttf>.")
    _FONT_CACHE[font_px] = found
    return found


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
    """`text` as black text on a white page: PNG bytes, or None when it does not fit on one page (a cut-off page would make the row unanswerable)."""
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
    return buf.getvalue()


def table_text(table):
    """A table (a list of rows of cells) as lines of ' | '-joined cells."""
    return "\n".join(" | ".join(str(c).strip() for c in row) for row in table)


# =========================================================================== #
# Env: what a build needs from outside (the real Hub, files and downloads, or the fakes of the tests)
# =========================================================================== #
class Env:
    def __init__(self, data_dir, seed=42, caps=None, word_caps=None, fetch=None, list_files=None, download=None, legacy=None, docvqa_dir=None,
                 tatdqa_pages=None, img=None, render=None, log=None, doc_image_size=896, mix=None):
        self.data_dir, self.seed, self.mix = data_dir, seed, mix
        self.caps = dict(DEFAULT_CAPS, **(caps or {}))
        self.word_caps = word_caps or {}
        self.fetch, self.list_files, self.download = fetch, list_files, download
        self.legacy = legacy or {}                      # name -> callable() returning the old loaders' rows (gsm8k, commonsenseqa, truthfulqa, logi_glue)
        self.docvqa_dir, self.tatdqa_pages = docvqa_dir, tatdqa_pages
        self.img = img                                  # (ext_dir, mode) of the image stage's store
        self.render = render or render_page
        self.doc_image_size = doc_image_size
        self.log = log or (lambda m: print(m, flush=True))
        self._cache = {}

    def cap(self, name):
        return self.caps.get(name)

    def word_cap(self, source, default=None):
        return self.word_caps.get(source, default)

    def folder_dir(self, folder):
        return os.path.join(self.data_dir, folder)

    def memo(self, name, fn):
        if name not in self._cache:
            self._cache[name] = fn()
        return self._cache[name]


def mkrow(env, source, question, answers, *, trajectory="", traj_answer="", tier="base", image_key=None, family=None, key=None, word_cap=None, skip_long=True):
    """One v2 row (a dict with the fields of the reasoning rows plus `_val`, the keyed validation side, removed when it is written), or None when it has no
    question or answer or its text is over the word limit (skipped, not cut). `family` and `key` identify the PROBLEM for the keyed split (a rendered page of a
    problem shares its family and key with the problem's text row)."""
    question = str(question).strip()
    cap = word_cap if word_cap is not None else env.word_cap(source)
    if cap is not None:
        if skip_long and len(question.split()) > cap:
            return None
        if not skip_long:
            question = " ".join(question.split()[:cap]) if len(question.split()) > cap else question
    answers = [x for x in (str(a).replace("|", " ").strip() for a in answers if a is not None) if x]
    if not question or not answers:
        return None
    family = family or source
    key = key if key is not None else question
    return {"input": question, "target": answers[0], "source": source, "aux": "|".join(dict.fromkeys(answers)), "trajectory": (trajectory or "").strip(),
            "traj_answer": (traj_answer or "").strip(), "tier": tier, "image_key": image_key, "_val": keyed_val(family, key, env.seed)}


# =========================================================================== #
# Readers
# =========================================================================== #
def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_parquet(path, columns=None, batch_size=2048):
    return I.iter_parquet_rows(path, columns, batch_size=batch_size)


def shards(env, repo, folder, split):
    """The `<split>-*.parquet` files of `repo` under `folder` (sorted)."""
    names = sorted(n for n in env.list_files(repo) if n.startswith(folder) and os.path.basename(n).startswith(split) and n.endswith(".parquet"))
    if not names:
        raise RuntimeError(f"{repo}: no '{split}*.parquet' files under '{folder}'")
    return names


def parquet_rows(env, repo, folder, split, columns=None):
    for name in shards(env, repo, folder, split):
        env.log(f"[data] {repo}: {name}")
        yield from read_parquet(env.fetch(repo, name), columns)


def _boxed(text):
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


def _answer_is(text):
    """The text after the last 'The answer is' (MetaMathQA, MathInstruct), or None."""
    m = None
    for m in re.finditer(r"[Tt]he answer is:?\s*(.+?)\s*$", text.strip(), flags=re.S):
        pass
    if not m:
        return None
    a = m.group(1).strip().splitlines()[0].strip().rstrip(".")
    return a or None


MCQ_LETTERS = "ABCDEFGH"


def format_mcq(question, choices):
    return f"{question}\n" + "\n".join(f"{MCQ_LETTERS[i]}) {c}" for i, c in enumerate(choices)) + "\nAnswer with the option's letter."


# =========================================================================== #
# Text sources. Each builder yields rows (mkrow dicts; a row with a page carries `_image` PNG bytes and an `image_key`).
# =========================================================================== #
def _legacy_list(env, name):
    """The rows of one of reasoning_to_text.py's original loaders (gsm8k, commonsenseqa, truthfulqa, logi_glue), memoised; GSM8K's training problems that share a 13-word
    run with a GSM8K or MATH test question (4 of 7,473 on the real data) are dropped, and with them the rendered and step-check rows derived from them."""
    def load():
        rows = list(env.legacy[name]())
        if name == "gsm8k":
            dec = _test_questions(env)
            kept = [r for r in rows if not dec.contaminated(r["input"])]
            env.log(f"[data]   gsm8k: {len(rows) - len(kept)} training problems dropped as test-set contamination")
            rows = kept
        return rows
    return env.memo("legacy_" + name, load)


def _legacy_rows(env, name, source=None, tier="base"):
    """The rows of one of reasoning_to_text.py's original loaders, as v2 rows; the keyed split uses the input."""
    for r in _legacy_list(env, name):
        row = mkrow(env, source or name, r["input"], [r["target"]] + [a for a in (r.get("aux") or "").split("|") if a], trajectory=r.get("trajectory", ""),
                    traj_answer=r.get("traj_answer", ""), tier=tier, family=name, key=r["input"], skip_long=False)
        if row:
            yield row


def b_gsm8k(env):
    yield from _legacy_rows(env, "gsm8k")


def b_commonsenseqa(env):
    yield from _legacy_rows(env, "commonsenseqa")


def b_truthfulqa(env):
    yield from _legacy_rows(env, "truthfulqa")


def b_logi_glue(env):
    yield from _legacy_rows(env, "logi_glue")


def _sample_clean(rows, k, tag, seed, key_fn, decon=None, slack=1.3):
    """k rows by hash order after dropping the contaminated ones: sample `slack` x k first (one pass), clean, trim."""
    pool = sample_stream(rows, None if k is None else int(k * slack) + 8, tag, seed, key_fn)
    if decon is not None:
        pool = [r for r in pool if not decon.contaminated(key_fn(r))]
    return pool if k is None else pool[:k]


def b_numinamath(env):
    """NuminaMath-CoT: the target is the final \\boxed{} answer, the dataset's own solution the trajectory. Two slices in one pass over the shards: the base
    slice (tier base, seed tag numina-base) and, for vae_text, a new slice with a new seed (tier extra) that never repeats a base row."""
    k1, k2 = env.cap("numinamath_base_cap"), env.cap("numinamath_extra_cap")
    wcap = env.word_cap("numinamath", 256)
    decon, repeated, contaminated, seen_problems = _test_questions(env), 0, 0, set()
    h1, h2, seen = [], [], 0
    slack = 0 if (k1 is None or k2 is None) else max(100, int(2 * k1 * k2 / 700000))
    for r in parquet_rows(env, "AI-MO/NuminaMath-CoT", "data/", "train", ["problem", "solution"]):
        problem, solution = r.get("problem"), r.get("solution")
        if not problem or not solution or len(problem.split()) > wcap:
            continue
        ans = _boxed(solution)
        if not ans:
            continue
        if problem in seen_problems:
            repeated += 1
            continue
        seen_problems.add(problem)
        if decon.contaminated(problem):
            contaminated += 1
            continue
        seen += 1
        item = (problem, solution, ans)
        for heap, tag, k in ((h1, "numina-base", k1), (h2, "numina-extra", None if k2 is None else k2 + slack)):
            if k is None:
                heap.append((0, 0, item))
                continue
            hv = h64("sample", env.seed, tag, problem)
            if len(heap) < k:
                heapq.heappush(heap, (-hv, len(heap), item))
            elif -heap[0][0] > hv:
                heapq.heapreplace(heap, (-hv, seen, item))
    base = [t for _, _, t in sorted(h1, key=lambda x: -x[0])]
    base_keys = {p for p, _, _ in base}
    extra = [t for _, _, t in sorted(h2, key=lambda x: -x[0]) if t[0] not in base_keys]
    if k2 is not None:
        extra = extra[:k2]
    env.log(f"[data]   numinamath: {seen} distinct problems with a boxed answer ({repeated} repeats and {contaminated} test-set contaminated dropped); base slice {len(base)}, extra slice {len(extra)}")
    for tier, items in (("base", base), ("extra", extra)):
        for problem, solution, ans in items:
            row = mkrow(env, "numinamath", problem, [ans], trajectory=solution, traj_answer=ans, tier=tier, key=problem, word_cap=None)
            if row:
                yield row


def _test_questions(env):
    """The GSM8K and MATH test questions (for the decontamination of MetaMathQA and OpenMathInstruct-2)."""
    def load():
        qs = [r["question"] for r in read_parquet(env.fetch("openai/gsm8k", "main/test-00000-of-00001.parquet"), ["question"])]
        names = sorted(n for n in env.list_files("EleutherAI/hendrycks_math") if "/test-" in n and n.endswith(".parquet"))
        if not names:
            raise RuntimeError("EleutherAI/hendrycks_math: no test shards found (needed for the decontamination)")
        for n in names:
            qs += [r["problem"] for r in read_parquet(env.fetch("EleutherAI/hendrycks_math", n), ["problem"])]
        env.log(f"[data] decontamination reference: {len(qs)} GSM8K and MATH test questions")
        return Decontaminator(qs)
    return env.memo("decon", load)


def _metamath_rows(env):
    def load():
        path = env.fetch("meta-math/MetaMathQA", "MetaMathQA-395K.json")
        wcap = env.word_cap("metamath", 256)
        out = []
        for r in read_json(path):
            q, resp = r.get("query"), r.get("response")
            if not q or not resp or len(q.split()) > wcap:
                continue
            a = _answer_is(resp)
            if a:
                out.append((q, resp, a))
        distinct = list(unique_by(out, lambda t: t[0]))                    # MetaMathQA holds several responses of one query
        env.log(f"[data]   metamath: {len(out)} rows, {len(distinct)} distinct problems (one row each)")
        return distinct
    return env.memo("metamath_rows", load)


def b_metamath(env):
    """MetaMathQA (MIT; GSM8K / MATH train rewritten by GPT-3.5): the response is the trajectory, 'The answer is: X' the target. Decontaminated."""
    rows = _sample_clean(_metamath_rows(env), env.cap("metamath_cap"), "metamath", env.seed, lambda t: t[0], _test_questions(env))
    env.log(f"[data]   metamath: {len(rows)} rows")
    for q, resp, a in rows:
        row = mkrow(env, "metamath", q, [a], trajectory=resp, traj_answer=a, key=q, word_cap=None)
        if row:
            yield row


def b_openmath2(env):
    """OpenMathInstruct-2 (CC BY 4.0, solutions written by a Llama model), the `train_1M` subset: expected_answer is the target, the solution the trajectory."""
    wcap = env.word_cap("openmath2", 256)

    def stream():
        for r in parquet_rows(env, "nvidia/OpenMathInstruct-2", "data/", "train_1M", ["problem", "generated_solution", "expected_answer"]):
            q, sol, a = r.get("problem"), r.get("generated_solution"), r.get("expected_answer")
            if q and sol and a is not None and str(a).strip() and len(q.split()) <= wcap:
                yield (q, sol, str(a).strip())
    # the subset holds several solutions of one problem: one row per problem (the cap is then a number of problems)
    rows = _sample_clean(unique_by(stream(), lambda t: t[0]), env.cap("openmath2_cap"), "openmath2", env.seed, lambda t: t[0], _test_questions(env))
    env.log(f"[data]   openmath2: {len(rows)} rows")
    for q, sol, a in rows:
        row = mkrow(env, "openmath2", q, [a], trajectory=sol, traj_answer=a, key=q, word_cap=None)
        if row:
            yield row


def b_ruletaker(env):
    wcap = env.word_cap("ruletaker", 360)

    def stream():
        for r in parquet_rows(env, "tasksource/ruletaker", "data/", "train", ["context", "question", "label"]):
            ctx, q, lab = r.get("context"), r.get("question"), r.get("label")
            if ctx and q and lab and len(ctx.split()) + len(q.split()) <= wcap:
                yield (f"Statement: {q}\nContext: {ctx}", str(lab).strip())
    rows = sample_stream(unique_by(stream(), lambda t: t[0]), env.cap("ruletaker_cap"), "ruletaker", env.seed, lambda t: t[0])
    env.log(f"[data]   ruletaker: {len(rows)} rows")
    for text, lab in rows:
        row = mkrow(env, "ruletaker", text, [lab], key=text, word_cap=None)
        if row:
            yield row


def b_strategyqa(env):
    for r in parquet_rows(env, "ChilleD/StrategyQA", "data/", "train", ["question", "answer", "facts"]):
        row = mkrow(env, "strategyqa", r.get("question"), [str(r.get("answer"))], trajectory=r.get("facts") or "", key=r.get("question"), skip_long=False)
        if row:
            yield row


def _drop_rows(env):
    def load():
        wcap = env.word_cap("drop", 360)
        out = []
        for r in parquet_rows(env, "ucinlp/drop", "data/", "train", ["passage", "question", "answers_spans"]):
            spans = [s for s in ((r.get("answers_spans") or {}).get("spans") or []) if str(s).strip()]
            p, q = r.get("passage"), r.get("question")
            if not (p and q and spans) or len(p.split()) + len(q.split()) > wcap:
                continue
            out.append((p, q, spans))
        return list(unique_by(out, lambda t: _drop_key(t[0], t[1])))
    return env.memo("drop_rows", load)


def _drop_key(p, q):
    return f"Passage: {p}\nQuestion: {q}"


def b_drop(env):
    rows = sample_stream(_drop_rows(env), env.cap("drop_cap"), "drop", env.seed, lambda t: _drop_key(t[0], t[1]))
    env.log(f"[data]   drop: {len(rows)} rows")
    for p, q, spans in rows:
        row = mkrow(env, "drop", _drop_key(p, q), [", ".join(spans)] + spans, key=_drop_key(p, q), word_cap=None)
        if row:
            yield row


def b_qasc(env):
    for r in parquet_rows(env, "allenai/qasc", "data/", "train", ["question", "choices", "answerKey", "fact1", "fact2", "combinedfact"]):
        texts = (r.get("choices") or {}).get("text") or []
        if not r.get("question") or not texts or r.get("answerKey") not in MCQ_LETTERS[:len(texts)]:
            continue
        row = mkrow(env, "qasc", format_mcq(r["question"], texts), [r["answerKey"]], key=r["question"], skip_long=False,
                    trajectory=f"{r.get('fact1', '')} + {r.get('fact2', '')} => {r.get('combinedfact', '')}")
        if row:
            yield row


def _finqa_examples(env):
    def load():
        path = env.download("https://github.com/czyssrs/FinQA/archive/refs/heads/main.zip", os.path.join(env.data_dir, "finqa_raw", "FinQA-main.zip"))
        out = []
        with zipfile.ZipFile(path) as z:
            for name in ("train.json", "dev.json"):
                member = next((n for n in z.namelist() if n.endswith("/dataset/" + name)), None)
                if member is None:
                    raise RuntimeError(f"FinQA archive has no dataset/{name}")
                out += json.loads(z.read(member))
        return out
    return env.memo("finqa_examples", load)


def _finqa_row_parts(ex):
    qa = ex.get("qa") or {}
    gold = qa.get("gold_inds") or {}
    context = "\n".join(str(v).strip() for v in gold.values() if str(v).strip())
    ans = str(qa.get("answer", "")).strip() or str(qa.get("exe_ans", "")).strip()
    return context, str(qa.get("question", "")).strip(), ans, str(qa.get("exe_ans", "")).strip(), str(qa.get("program", "")).strip(), str(ex.get("id", ""))


def b_finqa(env):
    """FinQA (CC BY 4.0), from the dataset's GitHub release: the context is the gold evidence (`gold_inds`: the sentences and table rows the answer uses), the
    target the printed answer, the trajectory the program of arithmetic steps."""
    wcap = env.word_cap("finqa", 330)
    n = 0
    for ex in _finqa_examples(env):
        context, q, ans, exe, program, fid = _finqa_row_parts(ex)
        if not context or not q or not ans:
            continue
        row = mkrow(env, "finqa", f"{context}\nQuestion: {q}", [ans, exe], trajectory=program, traj_answer=ans, key=fid, word_cap=wcap)
        if row:
            n += 1
            yield row
    env.log(f"[data]   finqa: {n} rows")


def b_aqua_rat(env):
    wcap = env.word_cap("aqua_rat", 200)

    def stream():
        for r in parquet_rows(env, "deepmind/aqua_rat", "raw/", "train", ["question", "options", "rationale", "correct"]):
            q, opts, rat, c = r.get("question"), r.get("options") or [], (r.get("rationale") or "").strip(), r.get("correct")
            if q and opts and c in MCQ_LETTERS[:len(opts)] and 8 <= len(rat) and len(rat.split()) <= 250 and len(q.split()) <= wcap:
                yield (q, opts, rat, c)
    rows = _sample_clean(unique_by(stream(), lambda t: t[0]), env.cap("aqua_rat_cap"), "aqua_rat", env.seed, lambda t: t[0], _test_questions(env))
    env.log(f"[data]   aqua_rat: {len(rows)} rows")
    for q, opts, rat, c in rows:
        row = mkrow(env, "aqua_rat", q + "\n" + "\n".join(opts) + "\nAnswer with the option's letter.", [c], trajectory=rat, tier="extra", key=q, word_cap=None)
        if row:
            yield row


MATHINSTRUCT_SKIP = ("gsm_rft.json", "gsm_train.json", "MATH_train.json", "aqua_rat.json", "mathqa.json")


def b_mathinstruct(env):
    """MathInstruct (MIT), chain-of-thought rows only, without the sets that repeat GSM8K, MATH and AQuA-RAT (they are other sources here)."""
    wcap = env.word_cap("mathinstruct", 256)

    def stream():
        for r in read_json(env.fetch("TIGER-Lab/MathInstruct", "MathInstruct.json")):
            src, q, out = r.get("source") or "", r.get("instruction"), r.get("output")
            if not src.startswith("data/CoT/") or os.path.basename(src) in MATHINSTRUCT_SKIP or not q or not out or len(q.split()) > wcap:
                continue
            a = _answer_is(out)
            if a:
                yield (q, out, a)
    rows = _sample_clean(unique_by(stream(), lambda t: t[0]), env.cap("mathinstruct_cap"), "mathinstruct", env.seed, lambda t: t[0], _test_questions(env))
    env.log(f"[data]   mathinstruct: {len(rows)} rows")
    for q, out, a in rows:
        row = mkrow(env, "mathinstruct", q, [a], trajectory=out, traj_answer=a, tier="extra", key=q, word_cap=None)
        if row:
            yield row


def b_hendrycks_math(env):
    wcap = env.word_cap("hendrycks_math", 256)
    names = sorted(n for n in env.list_files("EleutherAI/hendrycks_math") if "/train-" in n and n.endswith(".parquet"))
    if not names:
        raise RuntimeError("EleutherAI/hendrycks_math: no train shards found")
    n, dropped = 0, 0
    decon = _test_questions(env)            # MATH's training problems overlap its test problems (9.9 % of them share a 13-word run on the real data)
    for name in names:
        for r in read_parquet(env.fetch("EleutherAI/hendrycks_math", name), ["problem", "solution"]):
            if r.get("problem") and decon.contaminated(r["problem"]):
                dropped += 1
                continue
            a = _boxed(r.get("solution") or "")
            row = mkrow(env, "hendrycks_math", r.get("problem"), [a], trajectory=r.get("solution") or "", traj_answer=a or "", tier="extra", key=r.get("problem"),
                        word_cap=wcap) if a else None
            if row:
                n += 1
                yield row
    env.log(f"[data]   hendrycks_math: {n} rows ({dropped} dropped as MATH-test contamination)")


def b_hotpot_qa(env):
    """HotpotQA distractor (CC BY-SA 4.0): the context is the two supporting paragraphs, the trajectory their supporting sentences."""
    wcap = env.word_cap("hotpot_qa", 330)

    def stream():
        for r in parquet_rows(env, "hotpotqa/hotpot_qa", "distractor/", "train", ["id", "question", "answer", "supporting_facts", "context"]):
            sup, ctx = r.get("supporting_facts") or {}, r.get("context") or {}
            titles, sents = list(ctx.get("title") or []), list(ctx.get("sentences") or [])
            para = {t: " ".join(s).strip() for t, s in zip(titles, sents)}
            want = list(dict.fromkeys(sup.get("title") or []))
            if not r.get("question") or not r.get("answer") or not want or any(t not in para for t in want):
                continue
            facts = []
            for t, i in zip(sup.get("title") or [], sup.get("sent_id") or []):
                s = sents[titles.index(t)] if t in titles else []
                if 0 <= i < len(s):
                    facts.append(f"{t}: {s[i].strip()}")
            text = "\n".join(f"{t}: {para[t]}" for t in want) + f"\nQuestion: {r['question']}"
            if len(text.split()) <= wcap:
                yield (r.get("id") or r["question"], text, r["answer"], " ".join(facts))
    rows = sample_stream(stream(), env.cap("hotpot_qa_cap"), "hotpot_qa", env.seed, lambda t: t[0])
    env.log(f"[data]   hotpot_qa: {len(rows)} rows")
    for rid, text, ans, facts in rows:
        row = mkrow(env, "hotpot_qa", text, [ans], trajectory=facts, tier="extra", key=rid, word_cap=None)
        if row:
            yield row


def fmt_tat_answer(answer, scale=""):
    """TAT-QA / TAT-DQA answers: a string, a number or a list of them; with the scale ('million', 'percent') appended to a number."""
    vals = answer if isinstance(answer, list) else [answer]
    text = ", ".join(str(v).strip() for v in vals if str(v).strip())
    return (text + " " + scale).strip() if scale and re.fullmatch(r"-?[\d.,]+", text) else text


def _tatqa_docs(env, split="train"):
    path = env.fetch("next-tat/tat-qa", f"tatqa_dataset_{split}.json")
    return read_json(path)


def _tat_context(doc, q, size_cap=None):
    rel = {str(x) for x in (q.get("rel_paragraphs") or [])}
    paras = [p["text"] for p in doc.get("paragraphs") or [] if not rel or str(p.get("order")) in rel]
    table = table_text((doc.get("table") or {}).get("table") or [])
    return (table + "\n" + "\n".join(paras)).strip()


def _tat_rows(env, split="train"):
    """(question uid, context text, question, answer text, aliases, derivation) of TAT-QA."""
    out = []
    for doc in _tatqa_docs(env, split):
        for q in doc.get("questions") or []:
            ans = fmt_tat_answer(q.get("answer"), q.get("scale", ""))
            plain = fmt_tat_answer(q.get("answer"))
            if q.get("question") and ans:
                out.append((q["uid"], _tat_context(doc, q), q["question"], ans, [plain], (q.get("derivation") or "").strip()))
    return out


def b_tat_qa(env):
    """TAT-QA (CC BY 4.0): questions over a financial table and its paragraphs; the derivation of an arithmetic question is the trajectory."""
    wcap = env.word_cap("tat_qa", 450)
    n = 0
    for uid, ctx, q, ans, plain, deriv in env.memo("tat_rows", lambda: _tat_rows(env)):
        row = mkrow(env, "tat_qa", f"{ctx}\nQuestion: {q}", [ans] + plain, trajectory=deriv, traj_answer=ans if deriv else "", tier="extra", family="tat", key=uid,
                    word_cap=wcap)
        if row:
            n += 1
            yield row
    env.log(f"[data]   tat_qa: {n} rows")


# =========================================================================== #
# Page sources (the OCR phase): the problem text on a rendered page, the question as text
# =========================================================================== #
def _split_question(text):
    """A logi_glue prompt -> (page text, short question): the context on the page, 'Question: ... Options ...' as the text question (reasoning_to_text._split_question)."""
    marker = "\nQuestion:"
    if marker in text:
        page, q = text.split(marker, 1)
        return page.strip(), "Question:" + q
    return text, "Answer the question about the page."


def _page_row(env, source, page_text, question, answers, family, key, *, trajectory="", font_px=22):
    png = env.render(page_text, size=env.doc_image_size, font_px=font_px)
    if png is None:
        return None
    row = mkrow(env, source, question, answers, trajectory=trajectory, family=family, key=key, skip_long=False,
                image_key=f"{source}/{hashlib.md5(page_text.encode('utf-8')).hexdigest()[:16]}")
    if row:
        row["_image"] = png
    return row


def _render_sample(env, items, cap, tag, key_fn, make):
    """Rows from `items` in hash order until `cap` pages were rendered (None = all); an item whose page does not fit is skipped. Reports how many did not fit."""
    n, skipped = 0, 0
    order = sorted(items, key=lambda t: h64("render", env.seed, tag, key_fn(t)))
    for it in order:
        if cap is not None and n >= cap:
            break
        row = make(it)
        if row is None:
            skipped += 1
            continue
        n += 1
        yield row
    env.log(f"[data]   {tag}: {n} pages ({skipped} skipped: no page fits or no usable text)")


def b_rendered_logic(env):
    items = list(_legacy_list(env, "logi_glue"))

    def make(r):
        page, q = _split_question(r["input"])
        return _page_row(env, "rendered_logic", page, q, [r["target"]] + [a for a in (r.get("aux") or "").split("|") if a], "logi_glue", r["input"],
                         trajectory=r.get("trajectory", ""))
    yield from _render_sample(env, items, env.cap("rendered_logic_cap"), "rendered_logic", lambda r: r["input"], make)


def b_rendered_math(env):
    items = list(_legacy_list(env, "gsm8k"))

    def make(r):
        return _page_row(env, "rendered_math", r["input"], "Solve the problem on the page. Reply with only the final number.",
                         [r["target"]] + [a for a in (r.get("aux") or "").split("|") if a], "gsm8k", r["input"], trajectory=r.get("trajectory", ""))
    yield from _render_sample(env, items, env.cap("rendered_math_cap"), "rendered_math", lambda r: r["input"], make)


def b_rendered_drop(env):
    items = list(_drop_rows(env))

    def make(t):
        p, q, spans = t
        return _page_row(env, "rendered_drop", p, f"Question: {q}", [", ".join(spans)] + spans, "drop", _drop_key(p, q))
    yield from _render_sample(env, items, env.cap("rendered_drop_cap"), "rendered_drop", lambda t: _drop_key(t[0], t[1]), make)


def b_rendered_finqa(env):
    items = []
    for ex in _finqa_examples(env):
        context, q, ans, exe, program, fid = _finqa_row_parts(ex)
        if context and q and ans:
            items.append((fid, context, q, ans, exe, program))

    def make(t):
        fid, context, q, ans, exe, program = t
        return _page_row(env, "rendered_finqa", context, f"Question: {q}", [ans, exe], "finqa", fid, trajectory=program)
    yield from _render_sample(env, items, env.cap("rendered_finqa_cap"), "rendered_finqa", lambda t: t[0], make)


def b_rendered_tatqa(env):
    items = [t for t in env.memo("tat_rows", lambda: _tat_rows(env)) if t[1]]

    def make(t):
        uid, ctx, q, ans, plain, deriv = t
        return _page_row(env, "rendered_tatqa", ctx, f"Question: {q}", [ans] + plain, "tat", uid, trajectory=deriv, font_px=18)
    yield from _render_sample(env, items, env.cap("rendered_tatqa_cap"), "rendered_tatqa", lambda t: t[0], make)


def split_steps(solution):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", solution or "") if s.strip()]


def corrupt_step(step, rng):
    """`step` with one of its numbers replaced by a different one (or None when it has no number)."""
    nums = list(re.finditer(r"\d+(?:\.\d+)?", step))
    if not nums:
        return None
    m = rng.choice(nums)
    old = m.group(0)
    try:
        val = float(old)
    except ValueError:
        return None
    new = val + rng.choice([1, 2, 3, 5, 10]) * rng.choice([1, -1]) if "." not in old else val * rng.choice([2.0, 0.5, 1.1, 0.9])
    new_s = str(int(new)) if "." not in old else ("%.2f" % new).rstrip("0").rstrip(".")
    if new_s == old:
        new_s = str(int(val) + 1) if "." not in old else old + "1"
    return step[:m.start()] + new_s + step[m.end():]


def b_step_check(env):
    """Step checking on a rendered solution: a GSM8K problem with its worked solution printed step by step on a page, in half of the cases with one number of one
    step changed; the question is whether a step is wrong (yes / no). The trajectory says which step and what it should read. The problem's keyed split is the
    GSM8K text row's."""
    items = []
    for r in _legacy_list(env, "gsm8k"):
        steps = split_steps(r.get("trajectory", ""))
        if len(steps) >= 2 and any(re.search(r"\d", s) for s in steps):
            items.append((r["input"], steps))

    def make(t):
        problem, steps = t
        rng = random.Random(h64("step_check", env.seed, problem))
        wrong = h64("corrupt", env.seed, problem) % 2 == 0
        shown, note = list(steps), "Every step is correct."
        if wrong:
            idx = [i for i, s in enumerate(steps) if re.search(r"\d", s)]
            k = rng.choice(idx)
            bad = corrupt_step(steps[k], rng)
            if bad is None:
                return None
            shown[k], note = bad, f"Step {k + 1} is wrong; it should read: {steps[k]}"
        page = f"Problem: {problem}\nSolution:\n" + "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(shown))
        return _page_row(env, "step_check", page, "Does one of the steps of the solution on the page contain an error? Reply with only yes or no.",
                         ["yes" if wrong else "no"], "gsm8k", problem, trajectory=note)
    yield from _render_sample(env, items, env.cap("step_check_cap"), "step_check", lambda t: t[0], make)


def b_docvqa(env):
    """DocVQA (apache-2.0), all of it: read from the OCR stage's extended dataset (OCR2T_DOCVQA_TRAIN=1: the 39,463 training questions and the official
    validation split, pages that are in both dropped), so the page bytes are shared and nothing is downloaded again."""
    if not env.docvqa_dir or not os.path.isdir(env.docvqa_dir):
        raise RuntimeError("R2T_DOCVQA_DIR must name the OCR stage's extended dataset folder (ocr_to_text_data/ext_dvqa-train_...; built by ocr_prepare_data.sh)")
    from datasets import Image, load_from_disk
    n = collections.Counter()
    for split in ("train", "val"):
        path = os.path.join(env.docvqa_dir, split)
        if not os.path.isdir(path):
            raise RuntimeError(f"{path} not found")
        ds = load_from_disk(path).cast_column("image", Image(decode=False))
        for r in ds:
            if r.get("source") != "docvqa" or not (r.get("image") or {}).get("bytes"):
                continue
            png = r["image"]["bytes"]
            aux = [a for a in (r.get("aux") or "").split("|") if a]
            row = mkrow(env, "docvqa", r["input"], [r["target"]] + aux, image_key="docvqa/" + hashlib.sha1(png).hexdigest()[:16], key=r["input"], skip_long=False)
            if row:
                row["_image"], row["_val"] = png, split == "val"
                n[split] += 1
                yield row
    env.log(f"[data]   docvqa: {n['train']} train / {n['val']} val questions from {env.docvqa_dir}")


def b_tatdqa(env):
    """TAT-DQA (CC BY 4.0): the TAT-QA questions on page images. The Hub zip holds only 224 x 224 thumbnails of the pages (unreadable for the OCR encoder), so the pages
    must be rendered from the PDFs once (render_tatdqa_pages.py) into R2T_TATDQA_PAGES as <uid>_<page>.png. The train questions only, split by the same keyed
    hash as TAT-QA's (the same questions)."""
    if not env.tatdqa_pages or not os.path.isdir(env.tatdqa_pages):
        raise RuntimeError("R2T_TATDQA_PAGES must name a folder of rendered TAT-DQA pages (<uid>_<page>.png); make it with render_tatdqa_pages.py (see its header)")
    data = read_json(env.fetch("next-tat/TAT-DQA", "tatdqa_dataset_train.json"))
    n, missing = 0, 0
    for item in data:
        doc = item["doc"]
        path = os.path.join(env.tatdqa_pages, f"{doc['uid']}_{doc['page']}.png")
        if not os.path.isfile(path):
            missing += 1
            continue
        with open(path, "rb") as f:
            png = f.read()
        for q in item.get("questions") or []:
            ans = fmt_tat_answer(q.get("answer"), q.get("scale", ""))
            if not (q.get("question") and ans):
                continue
            row = mkrow(env, "tatdqa", q["question"], [ans, fmt_tat_answer(q.get("answer"))], trajectory=(q.get("derivation") or "").strip(), family="tat", key=q["uid"],
                        image_key=f"tatdqa/{doc['uid']}_{doc['page']}", skip_long=False)
            if row:
                row["_image"] = png
                n += 1
                yield row
    env.log(f"[data]   tatdqa: {n} questions ({missing} pages missing from {env.tatdqa_pages})")


# =========================================================================== #
# The RL sets (text, verifiable answers)
# =========================================================================== #
def _rl_rows(env, source, items, wcap=256):
    """items: (key, problem, answer) -> rows (skip a problem over the word cap or an answer that is long (the reward compares short answers))."""
    for key, problem, answer in items:
        answer = str(answer).strip()
        if not problem or not answer or "\n" in answer or len(answer) > 60 or len(str(problem).split()) > wcap:
            continue
        row = mkrow(env, source, problem, [answer], key=key, word_cap=None)
        if row:
            yield row


def b_deepscaler(env):
    data = read_json(env.fetch("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json"))
    items = sample_stream(((r.get("problem"), r.get("problem"), r.get("answer")) for r in data), env.cap("deepscaler_cap"), "deepscaler", env.seed, lambda t: t[0])
    yield from _rl_rows(env, "deepscaler", items, env.word_cap("deepscaler", 256))


def b_openr1(env):
    # the `default` configuration (93,733 problems, 10 shards of the `data/` folder, 2.2 GB); not `all/` (225k problems with every generation, 8.4 GB) or `extended/`
    names = [n for n in env.list_files("open-r1/OpenR1-Math-220k") if n.startswith("data/") and os.path.basename(n).startswith("train-") and n.endswith(".parquet")]
    if not names:
        raise RuntimeError("open-r1/OpenR1-Math-220k: no data/train-*.parquet files found")

    def stream():
        for name in sorted(names):
            env.log(f"[data] open-r1/OpenR1-Math-220k: {name}")
            for r in read_parquet(env.fetch("open-r1/OpenR1-Math-220k", name), ["problem", "answer"]):
                yield (r.get("problem"), r.get("problem"), r.get("answer"))
    items = sample_stream(stream(), None if env.cap("openr1_cap") is None else env.cap("openr1_cap") * 3, "openr1", env.seed, lambda t: t[0])
    rows = list(_rl_rows(env, "openr1", items, env.word_cap("openr1", 256)))
    yield from rows[:env.cap("openr1_cap")] if env.cap("openr1_cap") else rows


def b_eurus(env):
    """Eurus-2-RL-Data (MIT), the math rows: the prompt's long system message is dropped, the problem is the user message, the answer the rule reward's ground truth."""
    def stream():
        for r in read_parquet(env.fetch("PRIME-RL/Eurus-2-RL-Data", "train.parquet"), ["prompt", "ability", "reward_model"]):
            if r.get("ability") != "math":
                continue
            user = [m.get("content") for m in (r.get("prompt") or []) if m.get("role") == "user"]
            gt = (r.get("reward_model") or {}).get("ground_truth")
            if user and gt:
                yield (user[-1], user[-1], gt)
    items = sample_stream(stream(), None if env.cap("eurus_cap") is None else env.cap("eurus_cap") * 3, "eurus", env.seed, lambda t: t[0])
    rows = list(_rl_rows(env, "eurus", items, env.word_cap("eurus", 256)))
    yield from rows[:env.cap("eurus_cap")] if env.cap("eurus_cap") else rows


def b_bigmath(env):
    """Big-Math-RL-Verified (apache-2.0, gated): loads only for an account that has accepted its terms on the Hub page."""
    try:
        path = env.fetch("SynthLabsAI/Big-Math-RL-Verified", "data/train-00000-of-00001.parquet")
    except Exception as e:
        raise RuntimeError(f"SynthLabsAI/Big-Math-RL-Verified could not be downloaded ({type(e).__name__}: {str(e)[:120]}). The dataset is gated: accept its terms on "
                           f"https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified with the account whose token the job uses, then run again.") from e
    items = sample_stream(((r.get("problem"), r.get("problem"), r.get("answer")) for r in read_parquet(path, ["problem", "answer"])),
                          None if env.cap("bigmath_cap") is None else env.cap("bigmath_cap") * 3, "bigmath", env.seed, lambda t: t[0])
    rows = list(_rl_rows(env, "bigmath", items, env.word_cap("bigmath", 256)))
    yield from rows[:env.cap("bigmath_cap")] if env.cap("bigmath_cap") else rows


BUILDERS = {"numinamath": b_numinamath, "gsm8k": b_gsm8k, "commonsenseqa": b_commonsenseqa, "logi_glue": b_logi_glue, "truthfulqa": b_truthfulqa,
            "metamath": b_metamath, "openmath2": b_openmath2, "ruletaker": b_ruletaker, "strategyqa": b_strategyqa, "drop": b_drop, "qasc": b_qasc, "finqa": b_finqa,
            "aqua_rat": b_aqua_rat, "mathinstruct": b_mathinstruct, "hendrycks_math": b_hendrycks_math, "hotpot_qa": b_hotpot_qa, "tat_qa": b_tat_qa,
            "docvqa": b_docvqa, "rendered_logic": b_rendered_logic, "rendered_math": b_rendered_math, "tatdqa": b_tatdqa, "rendered_drop": b_rendered_drop,
            "rendered_finqa": b_rendered_finqa, "rendered_tatqa": b_rendered_tatqa, "step_check": b_step_check,
            "deepscaler": b_deepscaler, "openr1": b_openr1, "eurus": b_eurus, "bigmath": b_bigmath}
SOURCE_FOLDER = {**{s: "text" for s in TEXT_SOURCES_V2}, **{s: "ocr" for s in OCR_SOURCES_V2}, **{s: "rl_text" for s in RL_TEXT_SOURCES}}
assert set(BUILDERS) == set(SOURCE_FOLDER)
SOURCE_CAP_KEYS = {"numinamath": ["numinamath_base_cap", "numinamath_extra_cap"], "metamath": ["metamath_cap"], "openmath2": ["openmath2_cap"], "ruletaker": ["ruletaker_cap"],
                   "drop": ["drop_cap"], "aqua_rat": ["aqua_rat_cap"], "mathinstruct": ["mathinstruct_cap"], "hotpot_qa": ["hotpot_qa_cap"],
                   "rendered_logic": ["rendered_logic_cap"], "rendered_math": ["rendered_math_cap"], "rendered_drop": ["rendered_drop_cap", "drop_cap"],
                   "rendered_finqa": ["rendered_finqa_cap"], "rendered_tatqa": ["rendered_tatqa_cap"], "step_check": ["step_check_cap"],
                   "deepscaler": ["deepscaler_cap"], "openr1": ["openr1_cap"], "eurus": ["eurus_cap"], "bigmath": ["bigmath_cap"]}


# =========================================================================== #
# Build and load
# =========================================================================== #
PAGE_MAX_SIDE = 1600


def source_record(env, name):
    rec = {"source": name, "mix": MIX_V2, "format": FORMAT_VERSION, "seed": env.seed, "caps": {k: env.caps.get(k) for k in SOURCE_CAP_KEYS.get(name, [])},
           "word_cap": env.word_caps.get(name)}
    if name == "docvqa":
        rec["docvqa_dir"] = env.docvqa_dir
    if name == "tatdqa":
        rec["pages"] = env.tatdqa_pages
    return rec


def build_source(env, name):
    """Builds one source into <data_dir>/<folder>/<name>/ unless a finished build with the same options is there. Returns its counts."""
    folder = SOURCE_FOLDER[name]
    src_dir = os.path.join(env.folder_dir(folder), name)
    record = source_record(env, name)
    if I.source_done(src_dir, record):
        with open(os.path.join(src_dir, "DONE.json")) as f:
            counts = json.load(f)["counts"]
        env.log(f"[data] {name}: already built ({counts['train']} train / {counts['val']} val)")
        return counts
    started = time.time()
    env.log(f"[data] ===== building {name} ({folder}) =====")
    out = I.SourceWriter(src_dir, PAGE_MAX_SIDE, log=env.log)
    seen, repeats = set(), 0
    try:
        for row in BUILDERS[name](env):
            png, val = row.pop("_image", None), row.pop("_val")
            ident = (row["input"], row.get("image_key"))
            if ident in seen:                         # a safety net: the builders drop repeats before they sample; this catches the rest
                repeats += 1
                continue
            seen.add(ident)
            if png is not None and not out.image(row["image_key"], png):
                continue
            out.row("val" if val else "train", row)
    except BaseException:
        out._bin.close()
        for f in out._rows.values():
            f.close()
        raise
    if out.counts["train"] == 0:
        raise RuntimeError(f"{name}: the build kept no training rows (partial files stay in {out.dir})")
    done = out.close(record)
    env.log(f"[data] {name}: {done['counts']['train']} train / {done['counts']['val']} val rows, {done['counts']['images']} images"
            + (f", {repeats} repeated rows dropped" if repeats else "") + f", {(time.time() - started) / 60:.1f} min")
    return done["counts"]


def build_folder(env, folder, sources=None):
    """Builds every source of `folder` that has no finished build. Returns {source: counts}."""
    names = sources or FOLDER_SOURCES[folder]
    counts = {n: build_source(env, n) for n in names}
    total = sum(c["train"] for c in counts.values())
    env.log(f"[data] {folder}: train rows per source (share): " + ", ".join(f"{n} {c['train']} ({100.0 * c['train'] / max(1, total):.1f} %)" for n, c in counts.items()))
    return counts


def folder_done(env, folder, sources=None):
    return all(I.source_done(os.path.join(env.folder_dir(folder), n), source_record(env, n)) for n in (sources or FOLDER_SOURCES[folder]))


def load_split(env, folder, split, tiers, sources=None):
    """The `split` rows of the built sources of `folder` whose tier is in `tiers`, each with `image` = ImageRef or None, in a seeded shuffle."""
    names = sources or FOLDER_SOURCES[folder]
    if not folder_done(env, folder, names):
        raise RuntimeError(f"{env.folder_dir(folder)} holds no finished v2 build of {names}; run --prepare_data_only for the phase first")
    store = I.get_store(env.folder_dir(folder), names)
    rows = []
    for name in names:
        with open(os.path.join(env.folder_dir(folder), name, split + ".jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("tier", "base") not in tiers:
                    continue
                key = r.pop("image_key", None)
                if key is not None and key not in store.entries:
                    raise RuntimeError(f"{name}/{split}.jsonl refers to image {key!r}, which images.bin does not hold")
                r["image"] = I.ImageRef(store, key) if key is not None else None
                rows.append(r)
    random.Random(f"{env.seed}|{folder}|{split}|v2").shuffle(rows)
    return rows


def load_image_rows(env, split, tiers):
    """The image stage's rows (img2t_data store: base, and extra when asked), as reasoning rows."""
    ext_dir, mode = env.img
    rows = I.load_rows(ext_dir, mode, split, tiers=tuple(tiers))
    for r in rows:
        r.setdefault("trajectory", "")
        r.setdefault("traj_answer", "")
    return rows


def phase_table(mix):
    return PHASES_V3 if mix == MIX_V3 else PHASES_V2


def phase_kind(cfg, phase):
    return cfg.get("kind") or {"vae_image": "images", "rl": "rl_mixed"}.get(phase, "folder")


def load_phase_rows(env, phase, split):
    """All rows of `phase` in `split` ('train' or 'val'): its folder's tiers; for an image phase the image store; for the mixed RL phase a sample of the image rows plus the RL text
    sets; for the text-only RL phase the RL text sets alone."""
    cfg = phase_table(env.mix)[phase]
    kind = phase_kind(cfg, phase)
    if kind == "images":
        return load_image_rows(env, split, cfg["tiers"])
    if kind == "rl_mixed":
        imgs = load_image_rows(env, split, cfg["tiers"])
        cap = env.cap("rl_image_cap")
        if cap is not None and split == "train" and len(imgs) > cap:
            imgs = random.Random(f"{env.seed}|rl-images").sample(imgs, cap)
        rows = imgs + load_split(env, "rl_text", split, cfg["tiers"], RL_TEXT_SOURCES)
        random.Random(f"{env.seed}|rl|{split}").shuffle(rows)
        return rows
    if kind == "rl_text":
        rows = load_split(env, "rl_text", split, cfg["tiers"], RL_TEXT_SOURCES)
        random.Random(f"{env.seed}|rl-text|{split}").shuffle(rows)
        return rows
    return load_split(env, cfg["folder"], split, cfg["tiers"], [s for s in cfg["sources"]])


RL_TEXT_FROMS = ("ocr_reason", "arm")


def parse_rl_text_from(raw):
    """R2T_RL_TEXT_FROM: where the text-only RL phase (v3 rl_text) continues from. Unset or `ocr_reason` (the default, as built in Round 10): from the OCR-reasoning phase, replaying its OCR rows.
    `arm` (Round 17, the user's decision of 2026-11-30: text-only RL can skip OCR): from the chosen text arm (R2T_ARCH), replaying text rows only, loading no OCR encoder."""
    text = (raw or "").strip().lower() or "ocr_reason"
    if text not in RL_TEXT_FROMS:
        raise ValueError(f"R2T_RL_TEXT_FROM={raw!r}: expected one of {list(RL_TEXT_FROMS)}")
    return text


def reasoning_phases(mix=None, arch=None, rl_text_from=None):
    """The phase table in the shape reasoning_to_text.py's PHASES has (sources, data_phase, vae, predecessor, stages, replay). For v3 `arch` ('trm' or 'trmvae', R2T_ARCH) fills the
    predecessor of ocr_reason and the VAE switch of the phases after the text arms; without it those phases keep predecessor None and `needs_arch` True (the script refuses them)."""
    if mix == MIX_V3:
        text_phase = ARCHS.get(arch)
        out = {}
        for p, c in PHASES_V3.items():
            pred = c["predecessor"] if c["predecessor"] != "ARCH" else text_phase
            vae = c["vae"]
            if vae == "ARCH":
                vae = {"trm": False, "trmvae": "guided", "cot": False}.get(arch, False)
            replay = tuple(c["replay"])
            if p == "rl_text" and rl_text_from == "arm":               # text-only RL without the OCR path: continue from the text arm, replay text rows only
                pred, replay = text_phase, tuple(r for r in replay if r != "ocr_reason")
            shape = c
            if arch == "cot" and (c["predecessor"] == "ARCH" or c["vae"] == "ARCH"):          # the phases after the arms run the chosen block: the readable chain of thought keeps its settings
                shape = dict(c, recursion=PHASES_V3["cot_text"]["recursion"], context=PHASES_V3["cot_text"]["context"], readout=True)
                replay = tuple("cot_text" if r == "trm_text" else r for r in replay)
            out[p] = {"sources": list(c["sources"]), "data_phase": c["folder"], "vae": vae, "predecessor": pred, "stages": tuple(c["stages"]), "replay": replay,
                      "kind": phase_kind(c, p), "needs_arch": c["predecessor"] == "ARCH" or c["vae"] == "ARCH", "ready": c.get("ready", True),
                      "needs_aligned": c.get("needs_aligned", False), "reasoning": c.get("reasoning", True), "recursion": shape.get("recursion"), "context": shape.get("context"), "depth": c.get("depth"),
                      "readout": bool(shape.get("readout", False))}
        return out
    vae = {"trm_text": False, "trm_ocr": False, "vae_text": True, "vae_image": True, "rl": True}
    return {p: {"sources": list(c["sources"]), "data_phase": c["folder"], "vae": vae[p], "predecessor": c["predecessor"], "stages": tuple(c["stages"]),
                "replay": tuple(c["replay"])} for p, c in PHASES_V2.items()}
