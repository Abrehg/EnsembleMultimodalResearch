"""
Reading pretraining of the OCR encoder (CHANGELOG_ocr_to_text.md Round 11): the repair of the encoder that returned the same 256 tokens for every page.

What was wrong. enc_pre.py's ocr_train put its content, spatial and line-coherence losses on the stage-1 patch tokens, and the only loss on the encoder's OUTPUT (the 256
refined tokens the later stages read) was a batch-wide KoLeo spread, which any fixed set of 256 distinct vectors satisfies. Training found that solution: a text page and a blank
page differ by 0.1% in relative L2, and the OCR stage and the DocVQA evaluation (job 4914863) showed the page had no effect on anything downstream.

What this does. The encoder (the same OCREncoder class and weights file format, so every downstream loader works unchanged) is trained to READ: a small reader head (a 4-layer
text decoder) cross-attends to the 256 output tokens and writes the text inside a queried region of the page (the query is the region's box, four coordinates quantised to 32
bins). A constant output cannot do that. The pages are synthetic and rendered on the fly (no download, no licence question, unlimited, exact labels): paragraphs in one or two
columns, tables, forms and receipts, in the serif / sans / monospace fonts of the environment, 9 to 30 px at the encoder's resolution, with scan-like degradation (blur, noise,
JPEG, small rotation, shading); the text comes from a corpus file plus generators for names, amounts, dates and codes (DocVQA answers are mostly such fields). Several regions
per page share one (expensive) encoder pass. A small ink-presence loss on the patch tokens is kept (weight 0.1); the spatial and line-coherence losses, which smooth away exactly
what reading needs, and the KoLeo spread are dropped.

Initialisation (--init): `old-local` (default) loads the old encoder's local and global stages (ink-aware patch features) and starts the compression bridge and refiner fresh
(they were the collapsed part); `scratch`; or the path of a weights file. The reader head is thrown away after pretraining except as the gate's instrument.

The gate (this file, `--gate-only` or at the end of training; Logs/STAGE_GATES.md) is what the later stages require (stage_gates.require('ocr_encoder', ...)):
    rel_l2_page_vs_blank     >= 0.20  the output tokens move when the page is replaced by a white one (the failed encoder: 0.001)
    rel_l2_content_only      >= 0.10  same layout, other letters (monospace, identical boxes): the tokens move with WHAT is written
    cer (font >= 14 px)      <= 0.30  held-out synthetic regions read back by the reader head
    cer with a blank page    >= 0.80  control: the reader cannot guess the text from priors
    cer with another page's tokens >= 0.80  control
    real pages (optional, --real-val-dir): rel_l2 against a blank page and against other pages >= 0.15
The CER profile by font size (10, 12, 14, 18, 24 px) is recorded without a threshold below 14 px: it tells how small a text the encoder at this resolution can read.

    torchrun --standalone --nproc_per_node=6 ocr_read_pretrain.py [--steps N ...]        # see ocr_read_pretrain.sh
    python ocr_read_pretrain.py --gate-only [--encoder-file F --head-file H --dense-file D]              # re-run the gate on saved weights
"""
import argparse
import csv
import glob
import io
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

WEIGHTS_DIR = os.environ.get("OCRREAD_WEIGHTS_DIR") or os.path.join(ROOT, "weights")
TOKENIZER_PATH = os.path.join(ROOT, "models", "Encoders", "multimodal_bpe.model")
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
GATE_SEED = 777_000                       # the gate's pages: fixed, never trained on (training indices start at 0 and use another seed base)
BINS = 32
SIZES_TRAIN = [9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 30, 36, 42]
SIZE_PROFILE = [10, 12, 14, 18, 24]
THRESHOLDS = {"rel_l2_page_vs_blank": 0.20, "rel_l2_content_only": 0.10, "cer_max": 0.30, "cer_min_size": 14, "cer_blank_min": 0.80, "cer_shuffled_min": 0.80,
              "rel_l2_real_min": 0.15,
              # the dense objective (Round 13): the share of the page's characters that the output tokens name, judged by the dense head; first guesses, to be set from the first run's numbers
              "dense_f1_min": 0.50, "dense_gain_min": 0.25}
ENCODER_COMPONENT, HEAD_COMPONENT, DENSE_COMPONENT = "ocr_read_encoder", "ocr_read_head", "ocr_read_dense"
# The dense objective (CHANGELOG_ocr_to_text.md Round 13): every patch of the page is asked WHICH characters lie in it, and every output token which characters lie in each of its `slots`
# sub-runs of patches. No alignment has to be learned (the renderer knows where it drew every character), which is what the reader-only objective could not do.
PATCH = 16
DENSE_CHARS = [chr(c) for c in range(33, 127)]            # the 94 printable ASCII characters except the space
DENSE_INDEX = {c: i for i, c in enumerate(DENSE_CHARS)}
DENSE_V = len(DENSE_CHARS)
DENSE_NMAX = 8192                                         # characters per page that are labelled (the fullest page of the training sizes has 8,073)
DENSE_POS_WEIGHT = 10.0                                   # a patch holds 2 to 3 of 94 characters: the positives are weighted up
ORDER_PATCH_M = 4                                         # ordered local transcription (Round 18): characters per 16 px patch the patch-level head can name in reading order (2.7 at the smallest size)
DENSE_BIAS0 = -4.0                                        # the heads start at 'no character here' (prior 2%), not at 'every character is 50% likely' (a loss of 65 per patch)


# =========================================================================== #
# Tokenizers
# =========================================================================== #
class SpmCodec:
    name = "spm"

    def __init__(self, path=TOKENIZER_PATH):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(path)
        self.vocab = self.sp.get_piece_size()

    def encode(self, text, max_len):
        return self.sp.encode_as_ids(text)[: max_len - 1] + [EOS_ID]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS_ID:
                break
            if i > EOS_ID:
                out.append(i)
        return self.sp.decode_ids(out)


class CharCodec:
    """Printable ASCII, one id per character (ids 4 and up): the codec of the unit tests and of the small ablations."""
    name = "chars"

    def __init__(self):
        self.chars = [chr(c) for c in range(32, 127)]
        self.index = {c: i + 4 for i, c in enumerate(self.chars)}
        self.vocab = len(self.chars) + 4

    def encode(self, text, max_len):
        return [self.index.get(c, UNK_ID) for c in text][: max_len - 1] + [EOS_ID]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS_ID:
                break
            if i >= 4:
                out.append(self.chars[i - 4])
        return "".join(out)


def make_codec(name):
    if name == "spm":
        return SpmCodec()
    if name == "chars":
        return CharCodec()
    raise ValueError(f"codec {name!r}: expected spm or chars")


# =========================================================================== #
# Fonts and text
# =========================================================================== #
FONT_STEMS = ("DejaVuSans", "DejaVuSans-Bold", "DejaVuSerif", "DejaVuSerif-Bold", "DejaVuSansMono", "DejaVuSansMono-Bold", "STIXGeneral", "STIXGeneralBol", "cmr10", "cmss10",
              "cmtt10", "Inconsolata-Regular", "Inconsolata-Bold", "SourceCodePro-Regular", "SourceCodePro-Bold", "LiberationSans-Regular", "LiberationSerif-Regular",
              "LiberationMono-Regular", "Arial", "Times New Roman", "Courier New", "Menlo", "Monaco", "Verdana")
MONO_HINTS = ("mono", "cmtt", "inconsolata", "sourcecode", "courier", "menlo", "monaco")
SERIF_HINTS = ("serif", "stix", "cmr", "times")


def font_dirs():
    dirs = [os.environ.get("OCRREAD_FONT_DIR"), os.path.join(sys.prefix, "fonts")]
    try:
        import matplotlib
        dirs.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf"))
    except Exception:
        pass
    dirs += ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/truetype/liberation", "/System/Library/Fonts", "/System/Library/Fonts/Supplemental",
             "/Library/Fonts"]
    return [d for d in dirs if d and os.path.isdir(d)]


def find_fonts():
    found = {}
    for d in font_dirs():
        for path in sorted(glob.glob(os.path.join(d, "*.ttf")) + glob.glob(os.path.join(d, "*.ttc")) + glob.glob(os.path.join(d, "*.otf"))):
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in FONT_STEMS and stem not in found:
                found[stem] = path
    return [found[s] for s in sorted(found)]


class FontBank:
    """Fonts by path and pixel size; with no font file at all Pillow's sized default font (Pillow 10.1 and later) is the one font."""

    def __init__(self, paths=None):
        self.paths = list(paths) if paths is not None else find_fonts()
        self._cache = {}
        if not self.paths:
            from PIL import ImageFont
            try:
                ImageFont.load_default(size=12)
            except TypeError:
                raise RuntimeError("no TrueType font found (set OCRREAD_FONT_DIR to a folder with DejaVu fonts) and this Pillow has no sized default font")
        self.mono = [p for p in self.paths if any(h in os.path.basename(p).lower() for h in MONO_HINTS)]

    def get(self, path, size):
        from PIL import ImageFont
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
        return self._cache[key]

    def pick(self, rng, mono=False):
        pool = self.mono if (mono and self.mono) else self.paths
        return rng.choice(pool) if pool else None


FIRST = ["Robert", "Mary", "James", "Linda", "William", "Patricia", "Thomas", "Barbara", "Charles", "Susan", "Daniel", "Karen", "Paul", "Nancy", "Mark", "Helen", "George", "Ruth",
         "Henry", "Alice", "Edward", "Grace", "Frank", "Ellen", "Walter", "Julia", "Peter", "Carol", "Arthur", "Diana"]
LAST = ["Welch", "Johnson", "Miller", "Davis", "Wilson", "Moore", "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris", "Martin", "Thompson", "Garcia", "Clark", "Lewis",
        "Walker", "Hall", "Allen", "Young", "King", "Wright", "Scott", "Green", "Baker", "Adams", "Nelson", "Hill", "Campbell"]
ORGS = ["Foundation", "Corporation", "Company", "Institute", "Association", "Society", "Council", "Laboratories", "Industries", "Committee", "University", "Department"]
LABELS = ["Date", "Total", "Name", "Address", "Invoice No.", "Amount", "Page", "Company", "Phone", "City", "State", "Account", "Reference", "Subtotal", "Tax", "Balance", "Quantity",
          "Price", "Description", "Signature", "Title", "Department", "Approved by", "Check No."]
WORDS = ("report study results table figure sample number percent total average year month day period group member study data annual research committee program budget "
         "report office service product market sales tax cost income value rate level change effect factor method result analysis section chapter volume series record file "
         "letter memo review status plan project grant award payment receipt order item unit store cash credit change thank you").split()


class TextSource:
    def __init__(self, sentences=None):
        self.sentences = [s for s in (sentences or []) if 8 <= len(s) <= 400]

    def sentence(self, rng, max_words=18):
        if self.sentences and rng.random() < 0.85:
            words = rng.choice(self.sentences).split()
            if len(words) > max_words:
                i = rng.randrange(0, len(words) - max_words + 1)
                words = words[i:i + max_words]
            return " ".join(words)
        n = rng.randint(min(4, max_words), max_words)
        s = " ".join(rng.choice(WORDS) for _ in range(n))
        return s.capitalize() + rng.choice([".", ".", ",", ""])

    def number(self, rng):
        k = rng.randrange(8)
        if k == 0:
            return f"{rng.randint(1, 99999):,}"
        if k == 1:
            return f"${rng.randint(1, 9999):,}.{rng.randint(0, 99):02d}"
        if k == 2:
            return f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.randint(1950, 2024)}"
        if k == 3:
            return f"{rng.uniform(0, 100):.{rng.randint(0, 2)}f}"
        if k == 4:
            return str(rng.randint(1900, 2024))
        if k == 5:
            return f"{rng.randint(1, 100)}%"
        if k == 6:
            return f"No. {rng.randint(100, 99999)}"
        return f"{rng.choice('ABCDEFGH')}-{rng.randint(10, 9999)}"

    def code(self, rng):
        """A random string (ids, codes, serial numbers, scrambled words): nothing but the page can tell the reader what it says."""
        n = rng.randint(3, 10)
        k = rng.randrange(3)
        alphabet = "abcdefghijklmnopqrstuvwxyz" if k == 0 else ("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if k == 1 else "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        return "".join(rng.choice(alphabet) for _ in range(n))

    def name(self, rng):
        k = rng.randrange(4)
        if k == 0:
            return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if k == 1:
            return f"{rng.choice(FIRST)} {rng.choice('ABCDEFGHJKLMNPRSTW')}. {rng.choice(LAST)}"
        if k == 2:
            return f"The {rng.choice(LAST)} {rng.choice(ORGS)}"
        return f"{rng.choice(LAST)} & {rng.choice(LAST)} {rng.choice(ORGS)}"

    def value(self, rng):
        k = rng.random()
        if k < 0.30:
            return self.code(rng)
        if k < 0.65:
            return self.number(rng)
        return self.name(rng) if rng.random() < 0.6 else self.sentence(rng, 5)


def load_corpus(path, max_sentences=200_000):
    """Sentences from a .txt, .jsonl ('text', 'input' or 'target') or .csv ('input', 'target') file; [] when there is none (the generators then use their word list)."""
    if not path or not os.path.isfile(path):
        return []
    out = []
    ext = os.path.splitext(path)[1].lower()

    def add(text):
        for part in re.split(r"(?<=[.!?])\s+|\n+", str(text)):
            part = " ".join(part.split())
            if part:
                out.append(part)

    try:
        if ext == ".csv":
            csv.field_size_limit(1 << 30)
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    for k in ("input", "target", "text"):
                        if row.get(k):
                            add(row[k])
                    if len(out) >= max_sentences:
                        break
        elif ext == ".jsonl":
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    r = json.loads(line)
                    for k in ("text", "input", "target"):
                        if r.get(k):
                            add(r[k])
                    if len(out) >= max_sentences:
                        break
        else:
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    add(line)
                    if len(out) >= max_sentences:
                        break
    except Exception as e:
        print(f"[corpus] {path} could not be read ({e}); using the generators only", flush=True)
        return []
    return out[:max_sentences]


# =========================================================================== #
# Page synthesis
# =========================================================================== #
class Page:
    """Draw operations plus the reading units (one drawn text string each, with its box); `row` groups the units of one table / form row (joined by a space), rows are joined
    by a newline."""

    def __init__(self, size):
        self.size = size
        self.ops = []                 # ("text", x, y, string, path, px, gray) | ("line", x0, y0, x1, y1, width, gray)
        self.units = []               # {"text", "box", "row", "block", "fontpath", "px"}

    def text(self, fonts, x, y, s, path, px, gray, row, block):
        font = fonts.get(path, px)
        w = font.getlength(s)
        box = (x, y, x + w, y + px * 1.15)
        if box[2] > self.size - 4 or box[3] > self.size - 4 or not s.strip():
            return False
        self.ops.append(("text", x, y, s, path, px, gray))
        self.units.append({"text": s, "box": box, "row": row, "block": block, "fontpath": path, "px": px})
        return True


def wrap(fonts, text, path, px, width):
    font, lines, cur = fonts.get(path, px), [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if font.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def layout_paragraphs(rng, S, fonts, texts, px, mono=False):
    page, path = Page(S), fonts.pick(rng, mono)
    cols, margin, gutter = rng.choice([1, 1, 2]), int(S * rng.uniform(0.022, 0.078)), int(S * 0.027)
    colw = (S - 2 * margin - gutter * (cols - 1)) / cols
    lh, row, block = px * rng.uniform(1.2, 1.6), 0, 0
    gray = rng.randint(0, 60)
    for c in range(cols):
        x, y = margin + c * (colw + gutter), margin
        if rng.random() < 0.6:                                         # a heading
            hp = min(40, int(px * rng.uniform(1.3, 1.8)))
            page.text(fonts, x, y, texts.sentence(rng, 6)[:60], path, hp, gray, row, block)
            row, block, y = row + 1, block + 1, y + hp * 1.7
        while y + px * 1.2 < S - margin:
            if rng.random() < 0.12:                                    # a paragraph of scrambled words: reading is the only way to know them
                para = " ".join(texts.code(rng).lower() for _ in range(rng.randint(8, 30)))
            else:
                para = " ".join(texts.sentence(rng, 14) for _ in range(rng.randint(2, 6)))
            for line in wrap(fonts, para, path, px, colw):
                if y + px * 1.2 >= S - margin:
                    break
                page.text(fonts, x, y, line, path, px, gray, row, block)
                row, y = row + 1, y + lh
            block, y = block + 1, y + lh * 0.5
    return page


def layout_table(rng, S, fonts, texts, px, mono=False):
    page, path = Page(S), fonts.pick(rng, mono)
    margin, nrows, ncols = int(S * rng.uniform(0.022, 0.067)), rng.randint(4, 30), rng.randint(2, 5)
    weights = [rng.uniform(0.6, 1.6) for _ in range(ncols)]
    total = sum(weights)
    xs = [margin]
    for w in weights:
        xs.append(xs[-1] + (S - 2 * margin) * w / total)
    rh, y0, gray = px * rng.uniform(1.7, 2.3), margin + int(S * rng.uniform(0, 0.045)), rng.randint(0, 60)
    for r in range(nrows + 1):
        y = y0 + r * rh
        if y + rh > S - margin:
            nrows = max(1, r - 1)
            break
    for r in range(nrows + 1):
        page.ops.append(("line", xs[0], y0 + r * rh, xs[-1], y0 + r * rh, 1, 90))
    for c in range(ncols + 1):
        page.ops.append(("line", xs[c], y0, xs[c], y0 + nrows * rh, 1, 90))
    for r in range(nrows):
        for c in range(ncols):
            s = (texts.sentence(rng, 3)[:24] if (r == 0 or c == 0 or rng.random() < 0.3) else (texts.code(rng) if rng.random() < 0.3 else texts.number(rng)))
            page.text(fonts, xs[c] + 4, y0 + r * rh + (rh - px * 1.15) / 2, s, path, px, gray, r, r)
    return page


def layout_form(rng, S, fonts, texts, px, mono=False):
    page, path = Page(S), fonts.pick(rng, mono)
    receipt = rng.random() < 0.35
    margin = int(S * rng.uniform(0.022, 0.067)) if not receipt else int(S * rng.uniform(0.2, 0.32))
    x0, x1 = margin, S - margin
    y, lh, gray, row = margin, px * rng.uniform(1.3, 1.9), rng.randint(0, 60), 0
    if rng.random() < 0.7:
        hp = min(40, int(px * 1.5))
        page.text(fonts, x0, y, texts.name(rng)[:40], path, hp, gray, row, 0)
        row, y = row + 1, y + hp * 1.9
    labw = (x1 - x0) * rng.uniform(0.3, 0.5)
    font = fonts.get(path, px)
    while y + px * 1.2 < S - margin:
        label = rng.choice(LABELS)
        lab = label + (":" if not receipt else "")
        val = texts.value(rng)
        if receipt:
            left = texts.sentence(rng, 3)[:22]
            if font.getlength(val) + font.getlength(left) + 12 > x1 - x0:        # no overlap between the item and its price
                val = texts.number(rng)
            val_x = x1 - font.getlength(val)
            ok = page.text(fonts, x0, y, left, path, px, gray, row, row)
            ok &= val_x >= x0 + font.getlength(left) + 8 and page.text(fonts, val_x, y, val, path, px, gray, row, row)
        else:
            ok = page.text(fonts, x0, y, lab, path, px, gray, row, row)
            ok &= page.text(fonts, x0 + labw, y, val, path, px, gray, row, row)
        if not ok:
            break
        row, y = row + 1, y + lh
    return page


LAYOUTS = (("paragraphs", layout_paragraphs, 0.45), ("table", layout_table, 0.25), ("form", layout_form, 0.30))


def degrade(img, rng, strength=1.0, angle_out=None):
    from PIL import Image, ImageFilter
    S = img.size[0]
    if rng.random() < 0.5 * strength:
        angle = rng.uniform(-1.2, 1.2)
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        if angle_out is not None:
            angle_out.append(angle)                                       # the labels of the dense objective follow the page through this rotation
    if rng.random() < 0.6 * strength:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.6 * strength:
        yy = np.linspace(rng.uniform(0.85, 1.0), rng.uniform(0.85, 1.0), S)[:, None, None]
        arr = arr * yy                                                   # scan shading
    bg = rng.randint(228, 255)
    arr = np.minimum(arr, 255.0) * (bg / 255.0) + (255 - bg) * 0.0
    if rng.random() < 0.7 * strength:
        nrng = np.random.RandomState(rng.randrange(1 << 30))
        arr = arr + nrng.normal(0, rng.uniform(1, 9), size=arr.shape[:2])[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5 * strength:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(40, 92))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def draw_page(page, fonts, bg=255):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (page.size, page.size), (bg, bg, bg))
    d = ImageDraw.Draw(img)
    for op in page.ops:
        if op[0] == "text":
            _, x, y, s, path, px, gray = op
            d.text((x, y), s, fill=(gray, gray, gray), font=fonts.get(path, px))
        else:
            _, x0, y0, x1, y1, w, gray = op
            d.line((x0, y0, x1, y1), fill=(gray, gray, gray), width=w)
    return img


def pick_regions(rng, page, fonts, n, word_p=0.20):
    """n regions of the page: one line / row, a run of 2 to 5 rows of one block, or 1 to 3 words of a unit. Returns [(box, text, px)]."""
    if not page.units:
        return []
    rows = {}
    for u in page.units:
        rows.setdefault((u["block"], u["row"]), []).append(u)
    keys = sorted(rows)
    out = []
    for _ in range(n * 3):
        if len(out) >= n:
            break
        k = rng.random()
        if k < word_p:                                                     # a few words
            u = rng.choice(page.units)
            words = u["text"].split()
            if not words:
                continue
            i = rng.randrange(len(words))
            j = min(len(words), i + rng.randint(1, 3))
            font = fonts.get(u["fontpath"], u["px"])
            x0 = u["box"][0] + font.getlength(" ".join(words[:i]) + (" " if i else ""))
            x1 = u["box"][0] + font.getlength(" ".join(words[:j]))
            out.append(((x0, u["box"][1], x1, u["box"][3]), " ".join(words[i:j]), u["px"]))
            continue
        i = rng.randrange(len(keys))
        span = 1 if k < max(word_p, 0.65) else rng.randint(2, 5)
        group = [keys[i]]
        for t in range(1, span):
            if i + t < len(keys) and keys[i + t][0] == keys[i][0]:
                group.append(keys[i + t])
        units = [u for g in group for u in sorted(rows[g], key=lambda u: u["box"][0])]
        text = "\n".join(" ".join(u["text"] for u in sorted(rows[g], key=lambda u: u["box"][0])) for g in group)
        box = (min(u["box"][0] for u in units), min(u["box"][1] for u in units), max(u["box"][2] for u in units), max(u["box"][3] for u in units))
        out.append((box, text, units[0]["px"]))
    return out


def make_rotation(angle, S):
    """The map (x, y) -> (x', y') of a point of an S x S page after PIL's `rotate(angle)` (degrees, counter-clockwise about the centre, y pointing down); checked against a rendered dot."""
    c, a = S / 2.0, math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    return lambda x, y: (c + (x - c) * ca + (y - c) * sa, c - (x - c) * sa + (y - c) * ca)


def char_labels(page, fonts, angle, S, patch=PATCH):
    """Where every drawn character lies, as (patch index, character id) pairs in raster order of the patch grid of an S x S page that was rotated by `angle` degrees (PIL's rotate: counter-
    clockwise about the centre, checked against a rendered dot to 0.1 px). A character belongs to the patch that holds the centre of its advance box, one 0.6 px-height below the top of
    the text line."""
    G = S // patch
    rot = make_rotation(angle, S)
    pos, ids = [], []
    for op in page.ops:
        if op[0] != "text":
            continue
        _, x, y, s, path, px, gray = op
        font = fonts.get(path, px)
        cy = y + 0.6 * px
        if len(s) <= 200:
            xs = [font.getlength(s[:i]) for i in range(len(s) + 1)]       # prefix lengths include kerning when the font engine applies it
        else:
            xs, acc = [0.0], 0.0
            for ch in s:
                acc += font.getlength(ch)
                xs.append(acc)
        for i, ch in enumerate(s):
            cid = DENSE_INDEX.get(ch)
            if cid is None:
                continue
            rx, ry = rot(x + 0.5 * (xs[i] + xs[i + 1]), cy)
            gx, gy = int(rx // patch), int(ry // patch)
            if 0 <= gx < G and 0 <= gy < G:
                pos.append(gy * G + gx)
                ids.append(cid)
    return pos, ids


def quantise(box, S):
    return [max(0, min(BINS - 1, int(v / S * BINS))) for v in box]


class SynthPages(torch.utils.data.Dataset):
    """Page i of the stream `seed_base`: a deterministic function of (seed_base, i). Returns the image (uint8 [3, S, S]), the target ids [R, L], the boxes [R, 4] and the font sizes."""

    def __init__(self, n, seed_base, image_size, regions, codec, fonts, texts, max_len=96, sizes=None, degrade_strength=1.0, forced_layout=None, font_scale=None, easy_pages=0, dense=False):
        self.n, self.seed_base, self.S, self.R, self.codec, self.fonts, self.texts = n, seed_base, image_size, regions, codec, fonts, texts
        self.dense = dense                                            # also return the position of every character (cpos, cid) for the dense objective
        self.max_len, self.sizes, self.strength, self.forced = max_len, sizes or SIZES_TRAIN, degrade_strength, forced_layout
        self.easy_pages = easy_pages                                  # pages with index below this use only the larger half of the sizes (reading starts on easy text)
        self.scale = font_scale or image_size / 896.0                # font sizes are defined at the 896 px canvas of the OCR stage (--font-scale 1 = pixels as given)

    def __len__(self):
        return self.n

    def make(self, i):
        return self._build(i)[:3]

    def _build(self, i):
        rng = random.Random(f"{self.seed_base}|{i}")
        names, fns, ws = zip(*LAYOUTS)
        if self.forced:
            fn = dict(zip(names, fns))[self.forced]
        else:
            fn = rng.choices(fns, weights=ws)[0]
        sizes, easy = self.sizes, i < self.easy_pages
        if easy and len(sizes) > 2:
            sizes = sorted(sizes)[len(sizes) // 2:]
        px = max(6, int(round(rng.choice(sizes) * self.scale)))
        for _ in range(8):
            page = fn(rng, self.S, self.fonts, self.texts, px, mono=rng.random() < 0.3)
            regs = pick_regions(rng, page, self.fonts, self.R, word_p=0.8 if easy else 0.20)
            if len(regs) >= 1:
                break
        else:                                                          # a page too small for its layout (tiny test canvases): one line of text, so that a page always has a region
            page = Page(self.S)
            page.text(self.fonts, 2, 2, self.texts.number(rng)[:4], self.fonts.pick(rng), px, 0, 0, 0)
            regs = pick_regions(rng, page, self.fonts, self.R)
            if not regs:
                raise RuntimeError("a page with no text region")
        while len(regs) < self.R:
            regs.append(regs[rng.randrange(len(regs))])
        angle = []
        img = degrade(draw_page(page, self.fonts, rng.randint(240, 255)), rng, self.strength, angle)
        return img, regs, px, page, (angle[0] if angle else 0.0)

    def __getitem__(self, i):
        if self.dense:
            img, regs, px, page, angle = self._build(i)
        else:
            img, regs, px = self.make(i)
        arr = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)
        ids = torch.zeros(self.R, self.max_len, dtype=torch.long)
        box = torch.zeros(self.R, 4, dtype=torch.long)
        sz = torch.zeros(self.R)
        for r, (b, text, p) in enumerate(regs):
            t = self.codec.encode(text, self.max_len)
            ids[r, : len(t)] = torch.tensor(t)
            box[r] = torch.tensor(quantise(b, self.S))
            sz[r] = p / self.scale
        out = {"image": arr, "ids": ids, "box": box, "size": sz}
        if self.dense:
            pos, cid = char_labels(page, self.fonts, angle, self.S)
            if len(pos) > DENSE_NMAX:                                  # an overfull page keeps an evenly spread subset (the rest would be false negatives)
                keep = np.linspace(0, len(pos) - 1, DENSE_NMAX).astype(int)
                pos, cid = [pos[k] for k in keep], [cid[k] for k in keep]
            cpos = torch.full((DENSE_NMAX,), -1, dtype=torch.int32)
            ccid = torch.zeros(DENSE_NMAX, dtype=torch.int32)
            cpos[: len(pos)] = torch.tensor(pos, dtype=torch.int32)
            ccid[: len(cid)] = torch.tensor(cid, dtype=torch.int32)
            out["cpos"], out["cid"] = cpos, ccid
        return out


def mono_pair(i, S, fonts, variant, px=None):
    """Two pages with the same geometry and other letters (the gate's content-only control): fixed-width lines of random words, word breaks at the same positions."""
    from PIL import Image
    rng_layout = random.Random(f"mono|{i}")
    rng_text = random.Random(f"mono|{i}|{variant}")
    path = fonts.pick(random.Random(0), mono=True)
    px = px or max(8, int(round(16 * S / 896)))
    font = fonts.get(path, px)
    cw = max(1.0, font.getlength("M"))
    chars = int((S - 60) // cw)
    page = Page(S)
    y = 24
    while y + px * 1.2 < S - 24:
        n = rng_layout.randint(chars // 2, chars)
        breaks = sorted(rng_layout.sample(range(3, max(4, n - 2)), k=min(max(1, n // 8), max(1, n - 5))))
        s = "".join(rng_text.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))
        s = "".join((" " if j in breaks else c) for j, c in enumerate(s))
        page.text(fonts, 24, y, s, path, px, 20, 0, 0)
        y += px * 1.5
    return draw_page(page, fonts, 255)


def to_tensor(img):
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1)


# =========================================================================== #
# The reader head
# =========================================================================== #
class RegionReader(nn.Module):
    """Writes the text inside a queried box from the encoder's output tokens, NON-autoregressively: every output position is a query (the box plus the position) that cross-attends to
    the tokens and predicts the character at that position; the positions never see the characters before them. This is the point of the design. A teacher-forced autoregressive
    head can explain most of a region's text from the previous characters and the language prior alone, and then nothing pushes the encoder to carry the page: the toy runs of
    this file collapsed to a constant output exactly that way (relative L2 against a blank page 0.0005) while the head learned digit frequencies. Here the only source of the
    character at position i is the page, and a prior can only give character frequencies."""

    def __init__(self, d_enc, vocab, n_slots, d=512, layers=4, heads=8, ff=2048, max_len=128, dropout=0.1, d_ord=0):
        super().__init__()
        self.d, self.max_len = d, max_len
        # Round 20: with d_ord > 0 the memory also carries, for every output token, the PREDICTIONS of the ordered heads (the probabilities of their characters per ordinal, no gradient into the
        # heads or the encoder) through a projection that starts at ZERO, so the reader starts exactly where it was and learns to use them. The ordered heads are a small function of the
        # tokens: the reader still reads nothing but the tokens, but through a stronger feature extractor. The heads are bound as a plain reference (bind_ordered), not as a submodule.
        self.d_ord = int(d_ord)
        self._ordered = []
        if self.d_ord:
            self.ord_proj = nn.Linear(self.d_ord, d)
            nn.init.zeros_(self.ord_proj.weight)
            nn.init.zeros_(self.ord_proj.bias)
        self.proj = nn.Sequential(nn.Linear(d_enc, d), nn.LayerNorm(d))
        self.slot = nn.Parameter(torch.randn(1, n_slots, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.box = nn.ModuleList([nn.Embedding(BINS, d) for _ in range(4)])
        layer = nn.TransformerDecoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab)

    def bind_ordered(self, heads):
        """The dense heads whose ordered predictions feed the memory (a reader built with d_ord > 0 needs them before its first call)."""
        if heads is None or not getattr(heads, "ordered", 0) or heads.slots * heads.ordered * (DENSE_V + 1) != self.d_ord:
            raise ValueError(f"this reader reads {self.d_ord} ordered-head features per output token; the heads given do not provide that (ordered {getattr(heads, 'ordered', None)}, slots {getattr(heads, 'slots', None)})")
        self._ordered = [heads]

    def memory(self, tokens):
        m = self.proj(tokens) + self.slot[:, : tokens.size(1)]
        if self.d_ord:
            if not self._ordered:
                raise RuntimeError("this reader reads the ordered heads' predictions: call bind_ordered(heads) first")
            m = m + self.ord_proj(self._ordered[0].ordered_probs(tokens))
        return m

    def query(self, box):                                          # box [N, 4] -> [N, 1, d]
        return sum(emb(box[:, i]) for i, emb in enumerate(self.box)).unsqueeze(1)

    def forward(self, tokens, box, length=None):
        """tokens [B, S, d_enc]; box [B, R, 4]. Returns logits [B, R, L, V] for the first L (default max_len) character positions of every queried region."""
        B, R = box.shape[:2]
        L = length or self.max_len
        mem = self.memory(tokens).repeat_interleave(R, dim=0)
        x = self.query(box.reshape(B * R, 4)) + self.pos[:, :L]
        h = self.decoder(x, mem)
        return self.out(self.norm(h)).reshape(B, R, L, -1)

    @torch.no_grad()
    def greedy(self, tokens, box, max_len=None):
        """The most likely character at every position, cut at the first EOS (the rest PAD): ids [B, R, L]."""
        logits = self.forward(tokens, box, max_len)
        logits[..., PAD_ID] = float("-inf")
        ids = logits.argmax(-1)
        is_eos = ids == EOS_ID
        seen = is_eos.cumsum(-1)
        return torch.where((seen == 0) | (is_eos & (seen == 1)), ids, torch.full_like(ids, PAD_ID))


def reading_loss(reader, tokens, box, ids):
    """Cross-entropy of the region text. ids [B, R, L] holds the characters, then EOS, then PAD (ignored)."""
    logits = reader(tokens, box, ids.size(-1))
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids.reshape(-1), ignore_index=PAD_ID)


class DenseHeads(nn.Module):
    """Two small heads that ask the encoder 'which characters are here': one on every patch token (what the local stage must make explicit) and one on every output token, which answers
    for each of its `slots` consecutive sub-runs of patches (what must survive the bridge, in coarse order). They are trained with the encoder and kept with it; the OCR stage never
    sees them."""

    def __init__(self, d_model, slots=4, hidden=512, ordered=0):
        super().__init__()
        self.slots = slots
        self.ordered = int(ordered)

        def mlp(out):
            m = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, out))
            nn.init.constant_(m[-1].bias, DENSE_BIAS0)
            return m
        self.patch, self.out = mlp(DENSE_V), mlp(slots * DENSE_V)
        if self.ordered:
            # ORDERED LOCAL TRANSCRIPTION (Round 18): the bag heads above say which characters a sub-run holds, never in what order, and a sub-run holds about 6 of them at 14 px; even a
            # perfect encoder trained on them reads at a CER of 0.51 to 0.62 (shuffled within its sub-runs). These heads name, for every sub-run (output tokens) and every patch, the
            # characters in reading order: the class at ordinal j is the j-th character of the bin, or `none`. A plain softmax head, no bias prior.
            def seq(out):
                return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, out))
            self.ord = seq(slots * self.ordered * (DENSE_V + 1))
            self.ord_patch = seq(ORDER_PATCH_M * (DENSE_V + 1))

    def forward(self, patch_tokens, refined):
        B, n = refined.shape[:2]
        return self.patch(patch_tokens).float(), self.out(refined).float().reshape(B, n, self.slots, DENSE_V)

    def ordered_probs(self, tokens):
        """The ordered output head's class probabilities per output token, flattened to [B, n, slots * M * (V + 1)]: what a reader built with `d_ord` reads. No gradient."""
        with torch.no_grad():
            B, n = tokens.shape[:2]
            return torch.softmax(self.ord(tokens.float()).float().reshape(B, n, self.slots * self.ordered, DENSE_V + 1), dim=-1).reshape(B, n, -1)

    def ordered_logits(self, patch_tokens, refined):
        """(patch-level [B, P, ORDER_PATCH_M, V+1], output-level [B, n * slots, M, V+1]) logits of the ordered heads."""
        B, n = refined.shape[:2]
        return (self.ord_patch(patch_tokens).float().reshape(B, patch_tokens.size(1), ORDER_PATCH_M, DENSE_V + 1),
                self.ord(refined).float().reshape(B, n * self.slots, self.ordered, DENSE_V + 1))


def dense_targets(cpos, cid, n_patches, n_out, slots):
    """Multi-hot targets from the renderer's labels. cpos/cid [B, N] (patch index, character id; cpos < 0 pads). Returns the patch targets [B, P, V] and the output-token targets
    [B, n_out, slots, V]: a sub-run holds a character if any of the patches the bridge pools into it does (the same bins as adaptive pooling over the token axis)."""
    B = cpos.size(0)
    idx = cpos.long()
    idx = torch.where((idx < 0) | (idx >= n_patches), torch.full_like(idx, n_patches), idx)
    mh = torch.zeros(B, n_patches + 1, DENSE_V, device=cpos.device)
    mh[torch.arange(B, device=cpos.device)[:, None], idx, cid.long().clamp(0, DENSE_V - 1)] = 1.0
    mh = mh[:, :n_patches]
    runs = F.adaptive_max_pool1d(mh.transpose(1, 2), n_out * slots).transpose(1, 2)
    return mh, runs.reshape(B, n_out, slots, DENSE_V)


def dense_loss(logits, target):
    """Binary cross-entropy per character class (the positives, 2 to 3 per patch, weigh DENSE_POS_WEIGHT), summed and divided by the number of labelled characters in the batch, so that its scale
    does not depend on how full the pages are: about 40 at the start (a character the head gives 2%), a few at the end. The first version summed over patches and started at 100."""
    w = torch.tensor(DENSE_POS_WEIGHT, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=w, reduction="sum") / target.sum().clamp(min=1.0)


def dense_f1(logits, target):
    """Micro F1 of the predicted character sets against the true ones. The decision threshold is where the weighted loss puts probability 1/2 (log of the positive weight)."""
    pred = logits > math.log(DENSE_POS_WEIGHT)
    true = target > 0.5
    tp = float((pred & true).sum())
    return 2.0 * tp / max(1.0, float(pred.sum()) + float(true.sum()))


def ordered_targets(cpos, cid, n_patches, n_bins, M):
    """Ordered targets from the renderer's labels (cpos/cid [B, N]: patch index and character id in READING order, cpos < 0 pads). Each character goes to bin cpos * n_bins // n_patches and
    takes the next free ordinal of that bin in list order (the renderer lists a line's characters left to right, a rotated line along its direction). Returns
      tgt    [B, n_bins, M]  the character id at every ordinal, or DENSE_V ('none')
      mask   [B, n_bins, M]  True where the position is supervised: the ordinals up to the number of characters of the bin, plus the one after the last (the 'none' that ends it); an empty bin
                             supervises its first ordinal only, so the empty page is not drowned in 'none'
      count  [B, n_bins]     characters of the bin (before the cap at M)
    Characters beyond the M-th of a bin are not in the target (counted in `count`)."""
    B, N = cpos.shape
    dev = cpos.device
    pos = cpos.long()
    valid = (pos >= 0) & (pos < n_patches)
    bins = torch.where(valid, (pos * n_bins) // n_patches, torch.full_like(pos, n_bins))
    key, order = torch.sort(bins, dim=1, stable=True)                  # stable: the list order is kept inside a bin
    first = torch.searchsorted(key, key, right=False)                  # index of the first element of each element's bin
    rank = torch.arange(N, device=dev).expand(B, N) - first
    ids = torch.gather(cid.long().clamp(0, DENSE_V - 1), 1, order)
    tgt = torch.full((B, n_bins + 1, M), DENSE_V, dtype=torch.long, device=dev)
    keep = (rank < M) & (key < n_bins)
    rows = torch.arange(B, device=dev)[:, None].expand(B, N)
    tgt[rows[keep], key[keep], rank[keep]] = ids[keep]
    count = torch.zeros(B, n_bins + 1, dtype=torch.long, device=dev).scatter_add_(1, bins, valid.long())
    tgt, count = tgt[:, :n_bins], count[:, :n_bins]
    mask = torch.arange(M, device=dev).view(1, 1, M) <= count.unsqueeze(-1)
    return tgt, mask, count


def ordered_loss(logits, tgt, mask):
    """Cross-entropy of the ordered heads over the supervised positions (logits [B, n_bins, M, V + 1])."""
    sel = mask.reshape(-1)
    if not bool(sel.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits.reshape(-1, DENSE_V + 1)[sel], tgt.reshape(-1)[sel])


def ordered_cer(logits, tgt, cap=200):
    """The dense read-out, with no learned reader: for every bin in order take the characters the head names until its first 'none', and compare that sequence with the true characters of
    the bins in the same order (edit distance over the characters). The first `cap` true characters of each page are compared (the bins up to the one that holds the cap-th). This
    measures whether the tokens carry the characters in order, per position; it does not measure the page's reading order across lines or columns, which is the reader's job.
    Returns (CER, accuracy), the accuracy being the share of true characters named at their own bin and ordinal."""
    pred = logits.argmax(-1)
    B, n_bins, M = tgt.shape
    truth_pos = tgt != DENSE_V
    err = tot = 0
    for b in range(B):
        cum = truth_pos[b].sum(-1).cumsum(0)
        if int(cum[-1]) == 0:
            continue
        last = min(n_bins - 1, int((cum < cap).sum()))
        t, q = tgt[b, : last + 1], pred[b, : last + 1]
        truth = t[t != DENSE_V].tolist()
        seq = []
        for row in q.tolist():
            for x in row:
                if x == DENSE_V:
                    break
                seq.append(x)
        err += levenshtein(seq, truth)
        tot += len(truth)
    n_true = int(truth_pos.sum())
    acc = float(((pred == tgt) & truth_pos).sum()) / max(1, n_true)
    return err / max(1, tot), acc


def heads_from_state(sd, d_model, slots):
    """DenseHeads of the shape of a saved state dict (the ordered heads are present or not, with their M)."""
    ordered = 0
    if "ord.3.weight" in sd:
        ordered = sd["ord.3.weight"].shape[0] // (slots * (DENSE_V + 1))
    return DenseHeads(d_model, slots, ordered=ordered)


def ord_text(q):
    """The ordered-transcription part of an evaluation line ('' when the heads are off)."""
    if "ord_cer" not in q:
        return ""
    return f" | ordered: accuracy {q['ord_acc']:.3f} read-out CER {q['ord_cer']:.3f} (patches: accuracy {q['ord_acc_patch']:.3f}; loss {q['ord_loss']:.2f})"


def grad_scale(x, s):
    """x in the forward pass, a fraction `s` of the gradient in the backward pass: the reader may shape the tokens, but gently, while it has not learned anything yet."""
    return x * s + x.detach() * (1.0 - s)


def reader_weight_at(step, args):
    if getattr(args, "objective", "reader") != "dense":
        return 1.0
    if step < args.reader_start:
        return 0.0
    return args.reader_weight * min(1.0, (step - args.reader_start + 1) / max(1, args.reader_ramp))


def ink_loss(content_logits, images, patch, threshold=0.08):
    """The old ink-presence loss, kept small: is there ink in this patch (labels from pixel statistics)."""
    ink = (1.0 - images.mean(dim=1, keepdim=True)).clamp(min=0)
    frac = F.avg_pool2d((ink > 0.25).float(), patch).flatten(1)
    return F.binary_cross_entropy_with_logits(content_logits, (frac > threshold).float())


def levenshtein(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_of(pairs):
    d = sum(levenshtein(p, t) for p, t in pairs)
    n = sum(len(t) for _, t in pairs)
    return d / max(1, n)


def rel_l2(a, b):
    """Mean over the batch of the relative L2 distance of the output tokens (the quantity that was 0.0011 for the failed encoder)."""
    return float(((a - b).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1).clamp(min=1e-6)).mean())


# =========================================================================== #
# Model assembly, weights
# =========================================================================== #
def build_encoder(d_model, output_tokens, local_layers=6, global_layers=3, refiner_layers=2, nhead=8, slots=1):
    from models.Encoders.OCREncoder import createOCREncoder
    return createOCREncoder(dim=d_model, local_layers=local_layers, global_layers=global_layers, refiner_layers=refiner_layers, num_output_tokens=output_tokens, direct_bridge=slots)


def enc_slots(args):
    """Sub-positions per output token in the bridge's direct path: 1 for the reader objective (the earlier encoder), --slots for the dense one."""
    return args.slots if getattr(args, "objective", "reader") == "dense" else 1


def forward_parts(enc, images):
    patch_tokens, gh, gw = enc.local_encoder(images)
    refined = enc.refiner(enc.compression_bridge(enc.global_encoder(patch_tokens)))
    return patch_tokens, refined


def weight_name(component, tag, epoch, val_loss):
    return os.path.join(WEIGHTS_DIR, f"{component}_{tag}_epoch_{epoch:04d}_complete_valLoss{val_loss:.4f}.pt")


def find_weights(component, tag):
    files = glob.glob(os.path.join(WEIGHTS_DIR, f"{component}_{tag}_epoch_*_complete_valLoss*.pt"))
    if not files:
        return None
    val = lambda p: float(re.search(r"valLoss(\d+\.\d+)", p).group(1))
    ep = lambda p: int(re.search(r"_epoch_(\d+)_", p).group(1))
    return min(files, key=val) if tag == "best" else max(files, key=ep)


def save_pt(obj, path):
    from models.weight_io import atomic_torch_save
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_torch_save(obj, path)


def save_component(component, tag, epoch, val_loss, state_dict):
    path = weight_name(component, tag, epoch, val_loss)
    save_pt(state_dict, path)
    for old in glob.glob(os.path.join(WEIGHTS_DIR, f"{component}_{tag}_epoch_*_complete_valLoss*.pt")):
        if old != path:
            try:
                os.remove(old)
            except OSError:
                pass
    return path


def init_encoder(enc, how, device):
    """'scratch' | 'old-local' (the old encoder's local and global stages) | a path."""
    if how == "scratch":
        return "scratch"
    path = how
    if how == "old-local":
        path = glob.glob(os.path.join(WEIGHTS_DIR, "ocr_encoder_best_epoch_*.pt"))
        path = sorted(path)[0] if path else None
        if path is None:
            print("[init] no old OCR encoder file found: starting from scratch", flush=True)
            return "scratch"
    state = torch.load(path, map_location=device)
    if how == "old-local":
        keep = {k: v for k, v in state.items() if k.startswith(("local_encoder.", "global_encoder."))}
        missing = enc.load_state_dict(keep, strict=False)
        print(f"[init] loaded {len(keep)} tensors of the old encoder's local and global stages from {os.path.basename(path)}; the bridge and refiner start fresh", flush=True)
        return os.path.basename(path)
    enc.load_state_dict(state)
    print(f"[init] loaded {os.path.basename(path)}", flush=True)
    return os.path.basename(path)


# =========================================================================== #
# Gate
# =========================================================================== #
@torch.no_grad()
def run_gate(enc, reader, codec, fonts, texts, args, device, real_images=None, log=print, page_factory=None, pair_factory=None, dense=None):
    """Measures the properties the later stages rely on, with controls that must fail. Returns (metrics, passed, details)."""
    enc.eval()
    reader.eval()
    S = args.image_size
    amp = device.startswith("cuda") and args.amp != "off"
    if getattr(args, "gate_cer", "reader") == "ordered" and not getattr(dense, "ordered", 0):
        raise SystemExit("--gate-cer ordered judges the CER check by the ordered heads' read-out: the dense heads of this run have no ordered heads")

    def tokens_of(imgs):
        out = []
        for i in range(0, len(imgs), args.gate_batch):
            x = imgs[i:i + args.gate_batch].to(device).float() / 255.0
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                out.append(enc(x).float())
        return torch.cat(out)

    m, details = {}, {}
    blank = torch.full((1, 3, S, S), 255, dtype=torch.uint8)
    # sensitivity and reading on the held-out pages, by font size
    per_size, all_blank, all_page = {}, [], []
    cer_blank_pairs, cer_shuf_pairs = [], []
    f1 = {"real": {}, "blank": {}, "shuffled": {}}
    ocer = {"real": {}, "blank": {}, "shuffled": {}}                  # the ordered heads' read-out CER (information; no check is attached to it)
    oacc = {"real": {}, "blank": {}, "shuffled": {}}
    if dense is not None:
        dense.eval()
    for px in args.gate_sizes:
        ds = (page_factory or SynthPages)(args.gate_pages, GATE_SEED + px, S, args.regions, codec, fonts, texts, args.max_len, sizes=[px], degrade_strength=0.7, font_scale=args.font_scale,
                                          **({"dense": True} if dense is not None else {}))
        items = [ds[i] for i in range(len(ds))]
        imgs = torch.stack([it["image"] for it in items])
        box = torch.stack([it["box"] for it in items]).to(device)
        ids = torch.stack([it["ids"] for it in items])
        tok = tokens_of(imgs)
        tok_blank = tokens_of(blank.expand(len(items), -1, -1, -1))
        all_page.append(tok)
        all_blank.append(tok_blank)
        if dense is not None:                                                 # which characters do the output tokens name: the real tokens, the white page's tokens, another page's tokens
            _, runs = dense_targets(torch.stack([it["cpos"] for it in items]).to(device), torch.stack([it["cid"] for it in items]).to(device), (S // PATCH) ** 2, tok.size(1), dense.slots)
            for name, tk in (("real", tok), ("blank", tok_blank), ("shuffled", torch.roll(tok, 1, dims=0))):
                f1[name][px] = dense_f1(dense.out(tk).float().reshape(tk.size(0), tk.size(1), dense.slots, DENSE_V), runs)
            if getattr(dense, "ordered", 0):
                og, _, _ = ordered_targets(torch.stack([it["cpos"] for it in items]).to(device), torch.stack([it["cid"] for it in items]).to(device), (S // PATCH) ** 2,
                                           tok.size(1) * dense.slots, dense.ordered)
                for name, tk in (("real", tok), ("blank", tok_blank), ("shuffled", torch.roll(tok, 1, dims=0))):
                    ocer[name][px], oacc[name][px] = ordered_cer(dense.ord(tk).float().reshape(tk.size(0), tk.size(1) * dense.slots, dense.ordered, DENSE_V + 1), og)
        pairs, pairs_blank, pairs_shuf = [], [], []
        for lo in range(0, len(items), args.gate_batch):
            sl = slice(lo, lo + args.gate_batch)
            for tk, store in ((tok[sl], pairs), (tok_blank[sl], pairs_blank), (torch.roll(tok[sl], 1, dims=0), pairs_shuf)):
                gen = reader.greedy(tk, box[sl], args.max_len).cpu()
                for g, t in zip(gen.reshape(-1, gen.size(-1)), ids[sl].reshape(-1, ids.size(-1))):
                    tgt = codec.decode(t.tolist())
                    if tgt:
                        store.append((codec.decode(g.tolist()), tgt))
        per_size[px] = cer_of(pairs)
        if px >= THRESHOLDS["cer_min_size"]:
            cer_blank_pairs += pairs_blank
            cer_shuf_pairs += pairs_shuf
    page_tok, blank_tok = torch.cat(all_page), torch.cat(all_blank)
    m["rel_l2_page_vs_blank"] = rel_l2(page_tok, blank_tok)
    m["cer_by_size"] = {str(k): round(v, 4) for k, v in per_size.items()}
    big = [v for k, v in per_size.items() if k >= THRESHOLDS["cer_min_size"]]
    m["cer"] = float(sum(big) / max(1, len(big)))
    m["cer_blank"] = cer_of(cer_blank_pairs)
    m["cer_shuffled"] = cer_of(cer_shuf_pairs)
    if dense is not None:
        pick = lambda d: [v for k, v in d.items() if k >= THRESHOLDS["cer_min_size"]] or list(d.values())
        mean = lambda xs: float(sum(xs) / max(1, len(xs)))
        m["dense_f1_by_size"] = {str(k): round(v, 4) for k, v in f1["real"].items()}
        m["dense_f1"], m["dense_f1_blank"], m["dense_f1_shuffled"] = mean(pick(f1["real"])), mean(pick(f1["blank"])), mean(pick(f1["shuffled"]))
        if getattr(dense, "ordered", 0):
            m["ordered_cer_by_size"] = {str(k): round(v, 4) for k, v in ocer["real"].items()}
            m["ordered_cer"], m["ordered_cer_blank"], m["ordered_cer_shuffled"] = mean(pick(ocer["real"])), mean(pick(ocer["blank"])), mean(pick(ocer["shuffled"]))
            m["ordered_acc"] = mean(pick(oacc["real"]))
            if getattr(args, "gate_cer", "reader") == "ordered":
                # opt-in (the user's choice of instrument; Round 20): the CER check (limit and controls unchanged) is judged on the ordered read-out of the output tokens at page level (no learned
                # reader, no region geometry) instead of the learned reader; the reader's own numbers stay in the record under *_reader
                m["cer_reader"], m["cer_blank_reader"], m["cer_shuffled_reader"], m["cer_by_size_reader"] = m["cer"], m["cer_blank"], m["cer_shuffled"], m["cer_by_size"]
                m["cer"], m["cer_blank"], m["cer_shuffled"], m["cer_by_size"] = m["ordered_cer"], m["ordered_cer_blank"], m["ordered_cer_shuffled"], m["ordered_cer_by_size"]
                m["cer_instrument"] = "ordered read-out of the output tokens (page level), not the learned reader"
    # content only: same geometry, other letters
    mpx = max(6, int(round(16 * (args.font_scale or S / 896.0))))
    pair = pair_factory or mono_pair
    a = torch.stack([to_tensor(pair(i, S, fonts, 0, mpx)) for i in range(args.gate_pairs)])
    b = torch.stack([to_tensor(pair(i, S, fonts, 1, mpx)) for i in range(args.gate_pairs)])
    m["rel_l2_content_only"] = rel_l2(tokens_of(a), tokens_of(b))
    m["rel_l2_same_page_twice"] = rel_l2(tokens_of(a), tokens_of(a))
    thr = THRESHOLDS
    checks = {
        "rel_l2_page_vs_blank": m["rel_l2_page_vs_blank"] >= thr["rel_l2_page_vs_blank"],
        "rel_l2_content_only": m["rel_l2_content_only"] >= thr["rel_l2_content_only"],
        "cer": m["cer"] <= thr["cer_max"],
        "cer_blank_control": m["cer_blank"] >= thr["cer_blank_min"],
        "cer_shuffled_control": m["cer_shuffled"] >= thr["cer_shuffled_min"],
    }
    if dense is not None:
        checks["dense_f1"] = m["dense_f1"] >= thr["dense_f1_min"]
        checks["dense_gain_over_controls"] = m["dense_f1"] - max(m["dense_f1_blank"], m["dense_f1_shuffled"]) >= thr["dense_gain_min"]
    if real_images is not None and len(real_images):
        rt = tokens_of(real_images)
        m["rel_l2_real_vs_blank"] = rel_l2(rt, tokens_of(blank.expand(len(real_images), -1, -1, -1)))
        m["rel_l2_real_vs_other"] = rel_l2(rt, torch.roll(rt, 1, dims=0))
        checks["real_vs_blank"] = m["rel_l2_real_vs_blank"] >= thr["rel_l2_real_min"]
        checks["real_vs_other"] = m["rel_l2_real_vs_other"] >= thr["rel_l2_real_min"]
    m["checks"] = checks
    passed = all(checks.values())
    for k, v in m.items():
        log(f"[gate] {k}: {json.dumps(v) if isinstance(v, (dict, str)) else round(v, 4)}")
    log(f"[gate] {'PASSED' if passed else 'FAILED'}: " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in checks.items()))
    return m, passed


@torch.no_grad()
def quick_check(enc, reader, ds, device, amp, codec, dense=None):
    """Teacher-forced reading cross-entropy on real pages, with the page replaced by a white one: the gap is the tripwire of the training loop."""
    enc.eval()
    reader.eval()
    items = [ds[i] for i in range(len(ds))]
    imgs = torch.stack([it["image"] for it in items]).to(device).float() / 255.0
    box = torch.stack([it["box"] for it in items]).to(device)
    ids = torch.stack([it["ids"] for it in items]).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        if dense is not None:
            patch_tokens, refined = forward_parts(enc, imgs)
            tok = refined.float()
            lp, lo = dense(patch_tokens, refined)
        else:
            tok = enc(imgs).float()
        tok_b = enc(torch.ones_like(imgs)).float()
    extra = {}
    if dense is not None and "cpos" in items[0]:
        mh, runs = dense_targets(torch.stack([it["cpos"] for it in items]).to(device), torch.stack([it["cid"] for it in items]).to(device), patch_tokens.size(1), tok.size(1), dense.slots)
        extra = {"dense_f1_patch": dense_f1(lp, mh), "dense_f1_out": dense_f1(lo, runs), "dense_loss": float(dense_loss(lp, mh) + dense_loss(lo, runs))}
        if getattr(dense, "ordered", 0):
            cp_, cd_ = torch.stack([it["cpos"] for it in items]).to(device), torch.stack([it["cid"] for it in items]).to(device)
            lop, loo = dense.ordered_logits(patch_tokens.float(), refined.float())
            to, mo, _ = ordered_targets(cp_, cd_, patch_tokens.size(1), refined.size(1) * dense.slots, dense.ordered)
            tp, mp, _ = ordered_targets(cp_, cd_, patch_tokens.size(1), patch_tokens.size(1), ORDER_PATCH_M)
            o_cer, o_acc = ordered_cer(loo, to)
            extra.update({"ord_loss": float(ordered_loss(loo, to, mo)), "ord_cer": o_cer, "ord_acc": o_acc, "ord_acc_patch": ordered_cer(lop, tp)[1]})
    ce = float(reading_loss(reader, tok, box, ids))
    ce_blank = float(reading_loss(reader, tok_b, box, ids))
    # the distance to ANOTHER written page is the collapse check: job 4923717 ended with 0.43 against a white page and 0.0001 against any other page (a constant output for every page of text)
    other = rel_l2(tok, tok.roll(1, 0)) if tok.size(0) > 1 else float("nan")
    return {"ce": ce, "ce_blank": ce_blank, "gap": ce_blank - ce, "rel_l2_vs_blank": rel_l2(tok, tok_b), "rel_l2_other_page": other, **extra}


def build_cer_pages(args, codec, fonts, texts, n_per_size):
    """The pages of the CER that is printed with every evaluation: the gate's font sizes at or above its `cer_min_size` (all of them if none is), rendered once. The seeds are not the
    gate's, so the pages that decide the verdict are never looked at during training. Returns {size: (images, boxes, ids)}."""
    sizes = [px for px in args.gate_sizes if px >= THRESHOLDS["cer_min_size"]] or list(args.gate_sizes)
    out = {}
    for px in sizes:
        ds = SynthPages(n_per_size, GATE_SEED + 50_000 + px, args.image_size, args.regions, codec, fonts, texts, args.max_len, sizes=[px], degrade_strength=0.7, font_scale=args.font_scale)
        items = [ds[i] for i in range(len(ds))]
        out[px] = (torch.stack([it["image"] for it in items]), torch.stack([it["box"] for it in items]), torch.stack([it["ids"] for it in items]))
    return out


@torch.no_grad()
def cer_probe(enc, reader, pages, codec, device, amp, max_len, batch=8):
    """The gate's character error rate (greedy reading, edit distance over the characters of the target), on a few pages, so that the number the gate will judge can be watched while the
    run trains. Same three readings as the gate: the real tokens, the white page's tokens (must be bad: the reader may not invent text from nothing) and another page's tokens (must be bad:
    the text has to come from THIS page). Monitoring only: nothing in the run depends on it."""
    enc.eval()
    reader.eval()
    by_size, blank_pairs, other_pairs = {}, [], []

    def encode(x):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            return enc(x).float()

    def read(tokens, box, ids, store):
        for lo in range(0, tokens.size(0), batch):
            sl = slice(lo, lo + batch)
            gen = reader.greedy(tokens[sl], box[sl], max_len).cpu()
            for g, t in zip(gen.reshape(-1, gen.size(-1)), ids[sl].reshape(-1, ids.size(-1))):
                target = codec.decode(t.tolist())
                if target:
                    store.append((codec.decode(g.tolist()), target))

    for px, (imgs, box, ids) in pages.items():
        tok = torch.cat([encode(imgs[lo:lo + batch].to(device).float() / 255.0) for lo in range(0, imgs.size(0), batch)])
        blank = encode(torch.ones(1, *imgs.shape[1:], device=device)).expand(tok.size(0), -1, -1)
        pairs = []
        box_d = box.to(device)
        read(tok, box_d, ids, pairs)
        read(blank, box_d, ids, blank_pairs)
        read(torch.roll(tok, 1, dims=0), box_d, ids, other_pairs)       # rolled over the whole set, so no page is paired with itself
        by_size[px] = cer_of(pairs)
    return {"cer_by_size": by_size, "cer": float(sum(by_size.values()) / max(1, len(by_size))), "cer_blank": cer_of(blank_pairs), "cer_other": cer_of(other_pairs)}


def cer_text(q):
    """The CER part of an evaluation line ('' when the probe did not run)."""
    if "cer" not in q:
        return ""
    return f" | CER {q['cer']:.3f} (" + ", ".join(f"{k}px {v:.3f}" for k, v in q["cer_by_size"].items()) + f") blank page {q['cer_blank']:.3f} other page {q['cer_other']:.3f}"


# =========================================================================== #
# Training
# =========================================================================== #
class LossScaler:
    """Dynamic loss scaling that every rank applies identically (a rank that sees an overflow makes all ranks skip the step, so the replicas cannot drift apart)."""

    def __init__(self, enabled, init=2.0 ** 14, interval=1000):
        self.enabled, self.scale, self.interval, self.good = enabled, init if enabled else 1.0, interval, 0

    def step(self, params, optimizer, world_size, device, sync, clip):
        """backward() has run on loss * scale. Unscale, average the gradients over the ranks, clip, step; False when the step was skipped for an overflow."""
        if not self.enabled:
            sync()
            clip()
            optimizer.step()
            return True
        grads = [p.grad for p in params if p.grad is not None]
        finite = all(bool(torch.isfinite(g).all()) for g in grads)
        flag = torch.tensor([0.0 if finite else 1.0], device=device)
        if world_size > 1:
            import torch.distributed as dist
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if float(flag) > 0:
            self.scale = max(1.0, self.scale / 2)
            self.good = 0
            optimizer.zero_grad(set_to_none=True)
            return False
        for g in grads:
            g.div_(self.scale)
        sync()
        clip()
        optimizer.step()
        self.good += 1
        if self.good % self.interval == 0:
            self.scale = min(2.0 ** 24, self.scale * 2)
        return True


def lr_at(step, total, warmup, lr, floor=0.05):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


AS_SCRIPT = False                                             # True only when this file is run as the program (see the end of the file)


def arm_exit_watchdog(seconds, code, dump_after=None):
    """Whatever happens next, this process is gone `seconds` from now. Jobs 4923342 and 4923717 finished their training and their gate and then stayed in the queue (13 h; 31 h until the
    wall time) without printing anything more, and the first fix (every rank waits for rank 0, then a forced exit) did not stop it, so the cause is unknown. Everything is on disk when this
    is armed. `dump_after`: the Python stacks of all threads go to stderr after that many seconds if the process is still alive, so the next hang names the call it is stuck in."""
    import faulthandler
    import threading
    if not AS_SCRIPT:                                         # tests call main() inside their own process: a timer there would kill the test runner
        return
    if dump_after:
        faulthandler.dump_traceback_later(dump_after, repeat=False, file=sys.stderr)

    def _leave():
        print(f"[watchdog] still alive {seconds}s after the gate: leaving with exit code {code} (the stacks above, in the error log, show where it was stuck)", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    t = threading.Timer(seconds, _leave)
    t.daemon = True
    t.start()


def leave(dist_on, code):
    """The one way out of train(). Jobs 4923342, 4923717 and 4931254 all ended the same way: the verdict, the weights and the gate record were on disk, and every rank then stayed for ever
    inside dist.destroy_process_group() (the stack dumps of job 4931254 name it: dist_utils.py line 84, called from the end of train(), on rank 0 after 2 minutes and on the other ranks after
    15). The timer in arm_exit_watchdog never fired there (its message never reached the log), so the job held six GPUs until the wall time. Run as the program, leave at once with os._exit and
    never call the teardown that hangs; inside a test (AS_SCRIPT is False) tear down normally and return the code."""
    if AS_SCRIPT:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    from dist_utils import cleanup_distributed
    cleanup_distributed(dist_on)
    return code


def train(args):
    from dist_utils import barrier, broadcast_parameters, cleanup_distributed, init_distributed, is_main_process, sync_gradients
    rank, world, local_rank, dist_on, device = init_distributed()
    main = is_main_process(rank)
    torch.manual_seed(args.seed + rank)
    codec = make_codec(args.codec)
    fonts = FontBank()
    texts = TextSource(load_corpus(args.corpus))
    if main:
        print(f"[ocr_read] device {device} world {world} | image {args.image_size} px, {args.output_tokens} output tokens, d_model {args.d_model} | codec {codec.name} "
              f"(vocab {codec.vocab}) | fonts {len(fonts.paths)} | corpus sentences {len(texts.sentences)}", flush=True)
    dense_on = args.objective == "dense"
    enc = build_encoder(args.d_model, args.output_tokens, args.local_layers, args.global_layers, args.refiner_layers, slots=enc_slots(args)).to(device)
    if args.reader_ordered and not (dense_on and args.ordered):
        raise SystemExit("--reader-ordered feeds the reader the ordered heads' predictions: it needs --objective dense and --ordered M")
    reader = RegionReader(args.d_model, codec.vocab, args.output_tokens, d=args.reader_dim, layers=args.reader_layers, heads=8, ff=4 * args.reader_dim, max_len=args.max_len,
                          d_ord=(args.slots * args.ordered * (DENSE_V + 1) if args.reader_ordered else 0)).to(device)
    content_head = nn.Linear(args.d_model, 1).to(device)
    if args.ordered and not dense_on:
        raise SystemExit("--ordered is a head of the dense objective (--objective dense)")
    heads = DenseHeads(args.d_model, args.slots, ordered=args.ordered).to(device) if dense_on else None
    if reader.d_ord:
        reader.bind_ordered(heads)
    start_from = init_encoder(enc, args.init, device) if not args.no_init else "none"
    # the ordered heads (Round 18) are a THIRD parameter group, so that a resume file written before they existed (two groups) loads and the new heads start fresh beside it
    ord_params = (list(heads.ord.parameters()) + list(heads.ord_patch.parameters())) if (dense_on and heads.ordered) else []
    ord_ids = {id(q) for q in ord_params}
    rproj_params = list(reader.ord_proj.parameters()) if reader.d_ord else []               # Round 20: the reader's ordered input, a FOURTH group (same reason as the third)
    rproj_ids = {id(q) for q in rproj_params}
    head_params = [q for q in reader.parameters() if id(q) not in rproj_ids] + list(content_head.parameters()) + ([q for q in heads.parameters() if id(q) not in ord_ids] if dense_on else [])
    params = list(enc.parameters()) + head_params + ord_params + rproj_params
    groups = [{"params": list(enc.parameters()), "lr": args.lr_encoder}, {"params": head_params, "lr": args.lr_head}]
    # optional parameter groups, in the order they were introduced: a resume file carries the first k of them, the rest start fresh beside it
    extra = ([(ord_params, f"[resume] the resume file has no ordered heads: they start fresh (ordered weight ramps over {args.ordered_ramp} steps), the rest continues")] if ord_params else []) \
        + ([(rproj_params, "[resume] the resume file has no ordered input for the reader: its projection starts at zero, the reader continues exactly as it was")] if rproj_params else [])
    resume = os.path.join(WEIGHTS_DIR, "ocr_read_resume_latest.pt")
    st = torch.load(resume, map_location=device) if (args.resume and os.path.isfile(resume)) else None
    saved_extra = max(0, len(st["opt"]["param_groups"]) - 2) if st is not None else 0
    if saved_extra > len(extra):
        raise SystemExit(f"the resume file {resume} was written by a run with more optional heads than this one has (the ordered heads, and the reader's ordered input): pass --ordered "
                         f"(and --reader-ordered) with the same values (or move the old ocr_read_* files aside, or --no-resume)")
    n_in = len(extra) if st is None else saved_extra
    for ps, _ in extra[:n_in]:
        groups.append({"params": ps, "lr": args.lr_head})
    if main:
        print(f"[ocr_read] objective {args.objective}" + (f" | dense weight {args.dense_weight}, reader starts at step {args.reader_start} (ramp {args.reader_ramp}, encoder gradient share {args.reader_enc_grad}), "
              f"{args.slots} sub-positions per output token" + (f", ORDERED heads: {args.ordered} ordinals per sub-run, weight {args.ordered_weight} (ramp {args.ordered_ramp} steps)" if args.ordered else "")
                      + (", the READER reads the ordered heads' predictions" if args.reader_ordered else "")
              if dense_on else "") + f" | learning rates encoder {args.lr_encoder:g}, heads {args.lr_head:g}", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    base = [g["lr"] for g in groups]
    amp = device.startswith("cuda") and args.amp != "off"
    scaler = LossScaler(amp)
    step, best, bad_evals, best_phase = 0, float("inf"), 0, None
    if st is not None:
        if ("dense" in st) != dense_on:
            raise SystemExit(f"the resume file {resume} belongs to the {'dense' if 'dense' in st else 'reader'} objective and this run is '{args.objective}': move the old ocr_read_* files aside "
                             f"(or pass --no-resume) instead of continuing a different training")
        enc.load_state_dict(st["encoder"])
        rres = reader.load_state_dict(st["reader"], strict=False)
        rstray = [k for k in rres.missing_keys if not k.startswith("ord_proj.")] + list(rres.unexpected_keys)
        if rstray:
            raise SystemExit(f"the reader of the resume file does not fit this run's reader: {rstray[:6]}")
        content_head.load_state_dict(st["content"]); opt.load_state_dict(st["opt"])
        if dense_on:
            res = heads.load_state_dict(st["dense"], strict=False)
            stray = [k for k in res.missing_keys if not k.startswith(("ord.", "ord_patch."))] + list(res.unexpected_keys)
            if stray:
                raise SystemExit(f"the dense heads of the resume file do not fit this run's heads: {stray[:6]}")
        for ps, message in extra[n_in:]:
            opt.add_param_group({"params": ps, "lr": args.lr_head})
            if main:
                print(message, flush=True)
        step, best, scaler.scale, best_phase = st["step"], st["best"], st.get("scale", scaler.scale), st.get("best_phase")
        if main:
            print(f"[resume] {resume}: step {step}, best {best:.4f}", flush=True)
    base = [args.lr_encoder, args.lr_head] + [args.lr_head] * (len(opt.param_groups) - 2)
    if world > 1:
        broadcast_parameters(params, src=0)
    barrier(dist_on)

    per_rank = args.batch_size
    ds = SynthPages(10 ** 9, args.seed, args.image_size, args.regions, codec, fonts, texts, args.max_len, sizes=args.train_sizes, font_scale=args.font_scale,
                    easy_pages=args.easy_pages, dense=dense_on)
    val_ds = SynthPages(args.val_pages, GATE_SEED - 1, args.image_size, args.regions, codec, fonts, texts, args.max_len, sizes=args.train_sizes, degrade_strength=0.7,
                        font_scale=args.font_scale, dense=dense_on)
    cer_pages = build_cer_pages(args, codec, fonts, texts, args.eval_cer_pages) if main and args.eval_cer_pages > 0 else None

    class Stream(torch.utils.data.Dataset):               # page indices of this rank for the steps still to run: deterministic, so a resume continues the same stream
        def __len__(self):
            return (args.steps - step) * per_rank

        def __getitem__(self, k):
            return ds[((step + k // per_rank) * world + rank) * per_rank + (k % per_rank)]

    loader = torch.utils.data.DataLoader(Stream(), batch_size=per_rank, num_workers=args.workers, shuffle=False, drop_last=True,
                                         persistent_workers=args.workers > 0, prefetch_factor=2 if args.workers > 0 else None)
    step0 = step                                              # after a resume the rate counts only the steps of this run (job 4933441 printed 16.8 pages/s for a true 8.4)
    t0, run = time.time(), {"loss": 0.0, "read": 0.0, "ink": 0.0, "dense": 0.0, "ord": 0.0, "n": 0}
    bad_run = 0                                           # consecutive steps with a non-finite loss
    enc.train(); reader.train()
    if dense_on:
        heads.train()
    stop_at = min(args.steps, args.stop_after) if args.stop_after else args.steps
    for batch in loader:
        if step >= stop_at:
            break
        for g, b in zip(opt.param_groups, base):
            g["lr"] = lr_at(step, args.steps, args.warmup, b)
        imgs = batch["image"].to(device).float() / 255.0
        box, ids = batch["box"].to(device), batch["ids"].to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            patch_tokens, refined = forward_parts(enc, imgs)
            l_ink = ink_loss(content_head(patch_tokens).squeeze(-1).float(), imgs, 16) if args.ink_weight > 0 else torch.zeros((), device=device)
            if dense_on:
                lp, lo = heads(patch_tokens, refined)
                if heads.ordered:
                    lop, loo = heads.ordered_logits(patch_tokens, refined)
        l_dense = torch.zeros((), device=device)
        l_ord = torch.zeros((), device=device)
        if dense_on:
            if patch_tokens.size(1) != (args.image_size // PATCH) ** 2:
                raise SystemExit(f"the encoder returned {patch_tokens.size(1)} patch tokens for a {args.image_size} px page, the labels have {(args.image_size // PATCH) ** 2}: use an image size that is a multiple of 112")
            cpos_b, cid_b = batch["cpos"].to(device), batch["cid"].to(device)
            mh, runs = dense_targets(cpos_b, cid_b, patch_tokens.size(1), refined.size(1), heads.slots)
            l_dense = dense_loss(lp, mh) + dense_loss(lo, runs)
            if heads.ordered:
                to_, mo_, _ = ordered_targets(cpos_b, cid_b, patch_tokens.size(1), refined.size(1) * heads.slots, heads.ordered)
                tp_, mp_, _ = ordered_targets(cpos_b, cid_b, patch_tokens.size(1), patch_tokens.size(1), ORDER_PATCH_M)
                l_ord = ordered_loss(loo, to_, mo_) + ordered_loss(lop, tp_, mp_)
        rw = reader_weight_at(step, args)
        l_read = torch.zeros((), device=device)
        if rw > 0:
            # the reader's attention and loss in fp32: job 4923717 went NaN at step 4850 in its fp16 forward (the training loss) while the same reader in fp32 (the evaluation) stayed finite
            tok = grad_scale(refined.float(), args.reader_enc_grad) if dense_on else refined.float()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=False):
                l_read = reading_loss(reader, tok, box, ids)
        ow = args.ordered_weight * min(1.0, (step - step0 + 1) / max(1, args.ordered_ramp))     # the new objective is phased in over the first steps of THIS run, so it does not jolt the encoder
        loss = args.dense_weight * l_dense + ow * l_ord + rw * l_read + args.ink_weight * l_ink
        if not math.isfinite(float(loss)):
            bad_run += 1
            if bad_run == 1 and main:
                print(f"[nonfinite] step {step + 1}: loss {float(loss)} read {float(l_read)} ink {float(l_ink)} | patch tokens finite {bool(torch.isfinite(patch_tokens).all())}, max {float(patch_tokens.detach().float().abs().max()):.1f} "
                      f"| refined tokens finite {bool(torch.isfinite(refined).all())}, max {float(refined.detach().float().abs().max()):.1f} | loss scale {scaler.scale:.0f}", flush=True)
        else:
            bad_run = 0
        (loss * scaler.scale).backward()
        scaler.step(params, opt, world, device, lambda: sync_gradients(params, world) if world > 1 else None,
                    lambda: torch.nn.utils.clip_grad_norm_(params, args.clip) if args.clip > 0 else None)
        step += 1
        if step % args.log_every == 0 and args.max_nonfinite > 0:
            flag = torch.tensor([1.0 if bad_run >= args.max_nonfinite else 0.0], device=device)
            if world > 1:
                import torch.distributed as dist
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if float(flag) > 0:
                if main:
                    print(f"\n[NONFINITE] the loss has been NaN or infinite for {args.max_nonfinite} steps in a row at step {step} (loss scale {scaler.scale:.0f}); every such step is skipped, so the weights have stopped changing. "
                          f"Stopping instead of spending the wall time (job 4923717 ran 55,000 steps like this). Last good evaluation and weights are on disk.", flush=True)
                return leave(dist_on, 4)
        run["loss"] += float(loss); run["read"] += float(l_read); run["ink"] += float(l_ink); run["dense"] += float(l_dense); run["ord"] += float(l_ord); run["n"] += 1      # a NaN stays visible in the log line
        if main and step % args.log_every == 0:
            n = max(1, run["n"])
            rate = (step - step0) * per_rank * world / max(1e-9, time.time() - t0)
            print(f"[step {step}/{args.steps}] loss {run['loss'] / n:.4f} read {run['read'] / n:.4f} ink {run['ink'] / n:.4f}" + (f" dense {run['dense'] / n:.4f}" if dense_on else "") + (f" ord {run['ord'] / n:.4f}" if dense_on and heads.ordered else "")
                  + f" | lr {opt.param_groups[0]['lr']:.2e} | scale {scaler.scale:.0f} | {rate:.1f} pages/s overall", flush=True)
            run = {"loss": 0.0, "read": 0.0, "ink": 0.0, "dense": 0.0, "ord": 0.0, "n": 0}
        if step % args.eval_every == 0 or step == stop_at:
            if main:
                q = quick_check(enc, reader, val_ds, device, amp, codec, heads)
                if cer_pages:
                    try:
                        q.update(cer_probe(enc, reader, cer_pages, codec, device, amp, args.max_len))
                    except Exception as e:                       # a monitor must never end a run that has trained for hours
                        print(f"[eval {step}] the CER probe failed ({type(e).__name__}: {e}); the run goes on without it", flush=True)
                        cer_pages = None
                print(f"[eval {step}] reading CE {q['ce']:.4f} | with a blank page {q['ce_blank']:.4f} | gap {q['gap']:.4f} | output tokens vs blank page (rel L2) {q['rel_l2_vs_blank']:.4f} | vs another page {q['rel_l2_other_page']:.4f}"
                      + (f" | dense F1 patches {q['dense_f1_patch']:.3f} output tokens {q['dense_f1_out']:.3f} (loss {q['dense_loss']:.2f})" if dense_on else "") + ord_text(q) + cer_text(q), flush=True)
                epoch = step // args.eval_every
                # the number that picks 'best': the reading CE for the reader objective (as before); for the dense one 1 - F1 of the output tokens, plus the reading CE once the reader is on. The comparison
                # restarts when the reader switches on: a checkpoint without a trained reader cannot be compared with one that has it.
                reader_on = reader_weight_at(step, args) > 0
                ordered_on = dense_on and bool(heads.ordered) and "ord_cer" in q
                phase = ("ordered" if ordered_on else "reader") if reader_on else "dense"     # the comparison restarts when the ordered heads join: their read-out CER is part of the score
                score = q["ce"] if not dense_on else (1.0 - q["dense_f1_out"]) + (q["ce"] if reader_on else 0.0) + (q["ord_cer"] if ordered_on else 0.0)
                if dense_on and phase != best_phase:
                    best, best_phase = float("inf"), phase
                save_component(ENCODER_COMPONENT, "latest", epoch, score, enc.state_dict())
                save_component(HEAD_COMPONENT, "latest", epoch, score, reader.state_dict())
                if dense_on:
                    save_component(DENSE_COMPONENT, "latest", epoch, score, heads.state_dict())
                if score < best:
                    best, bad_evals = score, 0
                    save_component(ENCODER_COMPONENT, "best", epoch, score, enc.state_dict())
                    save_component(HEAD_COMPONENT, "best", epoch, score, reader.state_dict())
                    if dense_on:
                        save_component(DENSE_COMPONENT, "best", epoch, score, heads.state_dict())
                dead = step >= args.sanity_at and q["gap"] < args.min_gap and q["rel_l2_vs_blank"] < args.min_rel_l2 and not dense_on
                collapsed = step >= args.collapse_after and q["rel_l2_other_page"] < args.min_other_l2
                stalled = dense_on and step >= args.dense_check_at and q["dense_f1_out"] < args.dense_min_f1
                flag = torch.tensor([1.0 if (dead or collapsed or stalled) else 0.0], device=device)
            else:
                flag = torch.zeros(1, device=device)
            if world > 1:
                import torch.distributed as dist
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if float(flag) > 0:
                if main and stalled and not collapsed:
                    print(f"\n[STALLED] after {step} steps the output tokens name {q['dense_f1_out']:.3f} of the page's characters (F1; the check is at least {args.dense_min_f1} from step {args.dense_check_at}): "
                          f"the dense objective is not learning. Stopping; the evaluation lines above show the trend. See Logs/CHANGELOG_ocr_to_text.md Round 13.", flush=True)
                    return leave(dist_on, 5)
                if main and collapsed and not dead:
                    print(f"\n[TRIPWIRE] COLLAPSE after {step} steps: two different written pages give the same output tokens (relative L2 {q['rel_l2_other_page']:.4f}, threshold {args.min_other_l2}): the encoder returns one "
                          f"constant for every page of text (it still tells a white page apart: {q['rel_l2_vs_blank']:.4f}). This is the failure of the first OCR encoder and of job 4923717. Stopping.", flush=True)
                elif main:
                    print(f"\n[TRIPWIRE] after {step} steps the encoder's output still does not depend on the page (reading CE gap with a blank page {q['gap']:.4f} nats, relative L2 "
                          f"{q['rel_l2_vs_blank']:.4f}). Stopping: this is the failure of the first OCR encoder. See Logs/CHANGELOG_ocr_to_text.md Round 11.", flush=True)
                return leave(dist_on, 3)
            enc.train(); reader.train()
            if dense_on:
                heads.train()
        if main and (step % args.ckpt_every == 0 or step == stop_at):
            state = {"encoder": enc.state_dict(), "reader": reader.state_dict(), "content": content_head.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "scale": scaler.scale}
            if dense_on:
                state["dense"], state["best_phase"] = heads.state_dict(), best_phase
            save_pt(state, resume)
    barrier(dist_on)
    code = 0
    if not main:
        arm_exit_watchdog(1800, 0, dump_after=900)           # rank 0 judges for a minute or two; these ranks wait for it at the barrier below
    if main:
        print(f"[ocr_read] training finished at step {step}; running the gate on the best weights", flush=True)
        code = gate_from_files(args, device, codec, fonts, texts, enc_file=find_weights(ENCODER_COMPONENT, "best"), head_file=find_weights(HEAD_COMPONENT, "best"), start_from=start_from,
                               dense_file=find_weights(DENSE_COMPONENT, "best") if dense_on else None)
    # Job 4923342 (2026-11-17): the log ended at the gate record and the job stayed in squeue for 13 hours. Ranks 1 to 5 used to leave here, tear down the process group and exit while
    # rank 0 was still judging, and rank 0 then tore down its half alone. Now every rank waits for rank 0's verdict (the process group's timeout is 24 h; a crash of rank 0 makes torchrun
    # kill the others) and they all leave together.
    if main:
        arm_exit_watchdog(300, code, dump_after=120)         # the verdict and the weights are on disk; leave within 5 minutes whatever the shutdown does
    barrier(dist_on)
    return leave(dist_on, code)


def load_real_images(args, n=100):
    if not args.real_val_dir:
        return None
    from datasets import Image as HFImage, load_from_disk
    from PIL import Image
    ds = load_from_disk(args.real_val_dir).cast_column("image", HFImage(decode=False))
    out = []
    rng = random.Random(0)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    S = args.image_size
    for i in idx:
        im = Image.open(io.BytesIO(ds[i]["image"]["bytes"])).convert("RGB")
        w, h = im.size
        s = S / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))))
        canvas = Image.new("RGB", (S, S), (255, 255, 255))
        canvas.paste(im, (0, 0))
        out.append(to_tensor(canvas))
    return torch.stack(out)


def gate_from_files(args, device, codec, fonts, texts, enc_file, head_file, start_from="", dense_file=None):
    import stage_gates
    if not enc_file or not head_file:
        print("[gate] no encoder / head weights to judge", flush=True)
        return 2
    dense_on = getattr(args, "objective", "reader") == "dense"
    if dense_on and not dense_file:
        print("[gate] the dense objective was trained but there are no dense-head weights to judge", flush=True)
        return 2
    enc = build_encoder(args.d_model, args.output_tokens, args.local_layers, args.global_layers, args.refiner_layers, slots=enc_slots(args)).to(device)
    enc.load_state_dict(torch.load(enc_file, map_location=device))
    heads = None
    if dense_on:
        sd = torch.load(dense_file, map_location=device)
        heads = heads_from_state(sd, args.d_model, args.slots).to(device)
        heads.load_state_dict(sd)
    reader_sd = torch.load(head_file, map_location=device)
    d_ord = reader_sd["ord_proj.weight"].shape[1] if "ord_proj.weight" in reader_sd else 0
    reader = RegionReader(args.d_model, codec.vocab, args.output_tokens, d=args.reader_dim, layers=args.reader_layers, heads=8, ff=4 * args.reader_dim, max_len=args.max_len, d_ord=d_ord).to(device)
    reader.load_state_dict(reader_sd)
    if d_ord:
        if heads is None or not getattr(heads, "ordered", 0):
            print("[gate] this reader reads the ordered heads' predictions and the dense-head weights have no ordered heads to give them", flush=True)
            return 2
        reader.bind_ordered(heads)
    metrics, passed = run_gate(enc, reader, codec, fonts, texts, args, device, real_images=load_real_images(args), dense=heads)
    path = stage_gates.write_record("ocr_encoder", passed, metrics, THRESHOLDS, [enc_file],
                                    notes=f"reader head {os.path.basename(head_file)}; init {start_from}; image {args.image_size}; output tokens {args.output_tokens}; codec {codec.name}; objective {'dense' if dense_on else 'reader'}"
                                          + (f"; dense heads {os.path.basename(dense_file)}; {args.slots} sub-positions" + (f"; ordered heads, {heads.ordered} ordinals per sub-run" if heads.ordered else "") if dense_on else "")
                                          + ("; the reader reads the ordered heads' predictions" if d_ord else "")
                                          + ("; THE CER CHECK USED THE ORDERED READ-OUT OF THE OUTPUT TOKENS (--gate-cer ordered, page level), not the learned reader; the reader's own CER is in cer_reader"
                                             if getattr(args, "gate_cer", "reader") == "ordered" else ""))
    print(f"[gate] record written: {path}", flush=True)
    return 0 if passed else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=int(os.environ.get("OCRREAD_STEPS", 60000)), help="optimizer steps (pages per step = batch-size x GPUs)")
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("OCRREAD_BATCH", 4)), help="pages per GPU per step")
    p.add_argument("--regions", type=int, default=6, help="queried regions per page")
    p.add_argument("--image-size", type=int, default=int(os.environ.get("OCRREAD_IMAGE_SIZE", 896)))
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--d-model", type=int, default=1024)
    p.add_argument("--local-layers", type=int, default=6)
    p.add_argument("--global-layers", type=int, default=3)
    p.add_argument("--refiner-layers", type=int, default=2)
    p.add_argument("--reader-dim", type=int, default=512)
    p.add_argument("--reader-layers", type=int, default=4)
    p.add_argument("--max-len", type=int, default=int(os.environ.get("OCRREAD_MAX_LEN", 128)), help="characters per region (longer text is cut)")
    p.add_argument("--easy-pages", type=int, default=int(os.environ.get("OCRREAD_EASY_PAGES", 40000)), help="the first pages use only the larger fonts (a curriculum)")
    p.add_argument("--font-scale", type=float, default=None, help="pixels per nominal font px (default image-size / 896); 1 draws the sizes as given (small test images)")
    p.add_argument("--train-sizes", type=lambda v: [int(x) for x in v.split(",")], default=None, help="comma list of nominal font sizes (default 9 to 30)")
    p.add_argument("--codec", default=os.environ.get("OCRREAD_CODEC", "chars"), choices=["spm", "chars"], help="characters (default; the reader is non-autoregressive, so positions must align with characters)")
    p.add_argument("--corpus", default=os.environ.get("OCRREAD_CORPUS"), help=".txt / .jsonl / .csv with text for the pages (default: the generators only)")
    p.add_argument("--init", default=os.environ.get("OCRREAD_INIT", "old-local"), help="old-local | scratch | a weights file")
    p.add_argument("--no-init", action="store_true")
    p.add_argument("--lr-encoder", type=float, default=float(os.environ.get("OCRREAD_LR_ENCODER", 1e-4)))
    p.add_argument("--lr-head", type=float, default=float(os.environ.get("OCRREAD_LR_HEAD", 3e-4)))
    p.add_argument("--objective", choices=["reader", "dense"], default=os.environ.get("OCRREAD_OBJECTIVE", "reader"),
                   help="reader: the reader head only (the objective of jobs 4923342 and 4923717, which never left the character prior); dense: every patch and every output token must name the characters "
                        "inside it (Round 13), the reader is switched on later at a low gradient share")
    p.add_argument("--slots", type=int, default=int(os.environ.get("OCRREAD_SLOTS", 4)), help="dense objective: sub-positions each output token keeps of the patches it summarises (the bridge's direct path)")
    p.add_argument("--dense-weight", type=float, default=1.0)
    p.add_argument("--ordered", type=int, default=int(os.environ.get("OCRREAD_ORDERED", 0)), help="dense objective: ordinals per sub-run of the ORDERED local-transcription heads (0 = off; 10 covers 99% of the characters at 12 px and up)")
    p.add_argument("--reader-ordered", type=int, default=int(os.environ.get("OCRREAD_READER_ORD", 0)), help="the reader also reads the ordered heads' predictions (needs --ordered); a projection starting at zero")
    p.add_argument("--gate-cer", choices=["reader", "ordered"], default=os.environ.get("OCRREAD_GATE_CER", "reader"),
                   help="which instrument judges the gate's CER check: the learned reader (default, unchanged) or the ordered read-out of the output tokens (page level; needs the ordered heads; same limit and controls)")
    p.add_argument("--ordered-weight", type=float, default=float(os.environ.get("OCRREAD_ORDERED_WEIGHT", 1.0)))
    p.add_argument("--ordered-ramp", type=int, default=int(os.environ.get("OCRREAD_ORDERED_RAMP", 500)), help="steps over which the ordered loss is phased in from 0 at the start of a run")
    p.add_argument("--reader-start", type=int, default=int(os.environ.get("OCRREAD_READER_START", 3000)), help="dense objective: the reading loss is off before this step")
    p.add_argument("--reader-ramp", type=int, default=1000, help="dense objective: steps over which the reading loss goes from 0 to --reader-weight")
    p.add_argument("--reader-weight", type=float, default=1.0)
    p.add_argument("--reader-enc-grad", type=float, default=float(os.environ.get("OCRREAD_READER_ENC_GRAD", 0.1)),
                   help="dense objective: share of the reader's gradient that reaches the encoder (the dense loss keeps shaping it; a reader that has learned nothing yet must not push it)")
    p.add_argument("--dense-check-at", type=int, default=int(os.environ.get("OCRREAD_DENSE_CHECK_AT", 2000)), help="dense objective: from this step an evaluation with the output-token F1 below --dense-min-f1 stops the run (exit code 5)")
    p.add_argument("--dense-min-f1", type=float, default=0.02)
    p.add_argument("--stop-after", type=int, default=int(os.environ.get("OCRREAD_STOP_AFTER", 0)),
                   help="stop (evaluate, save, run the gate) at this step while the learning-rate schedule stays that of --steps: a short first run that the full run continues without a restart of the schedule")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ink-weight", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=int(os.environ.get("OCRREAD_WORKERS", 4)))
    p.add_argument("--amp", default="auto", choices=["auto", "off"])
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-pages", type=int, default=32)
    p.add_argument("--eval-cer-pages", type=int, default=int(os.environ.get("OCRREAD_EVAL_CER_PAGES", 16)), help="pages per font size for the CER printed with every evaluation (0 = off); monitoring only")
    p.add_argument("--sanity-at", type=int, default=8000, help="from this step on, a run whose output still ignores the page (reading-CE gap below --min-gap) stops")
    p.add_argument("--min-gap", type=float, default=0.05)
    p.add_argument("--min-rel-l2", type=float, default=0.02, help="the tripwire needs the output tokens to be this insensitive to the page as well (the first encoder: 0.001)")
    p.add_argument("--collapse-after", type=int, default=int(os.environ.get("OCRREAD_COLLAPSE_AFTER", 2000)), help="from this step on, an evaluation in which two different written pages give (almost) the same output tokens stops the run")
    p.add_argument("--min-other-l2", type=float, default=0.02, help="relative L2 distance between the output tokens of two different pages below which the encoder has collapsed (job 4923717: 0.0001; healthy trial: 0.40)")
    p.add_argument("--max-nonfinite", type=int, default=30, help="stop after this many steps in a row with a NaN or infinite loss (0 = never)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--gate-only", action="store_true")
    p.add_argument("--encoder-file", default=None)
    p.add_argument("--head-file", default=None)
    p.add_argument("--dense-file", default=None, help="--gate-only on a dense run: the dense-head weights to judge (default: the best ocr_read_dense file)")
    p.add_argument("--gate-pages", type=int, default=24, help="pages per font size in the gate")
    p.add_argument("--gate-pairs", type=int, default=24)
    p.add_argument("--gate-sizes", type=lambda v: [int(x) for x in v.split(",")], default=SIZE_PROFILE, help="font sizes of the gate's reading profile (nominal px at 896)")
    p.add_argument("--gate-batch", type=int, default=8)
    p.add_argument("--real-val-dir", default=os.environ.get("OCRREAD_REAL_VAL_DIR"), help="the OCR stage's validation folder (DocVQA pages) for the real-page sensitivity checks")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.gate_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        codec = make_codec(args.codec)
        # Job 4940054 (2026-11-30): gate-only never looked for the dense-head weights, so on a dense run (the launcher's default objective) it stopped with exit 2
        # ("no dense-head weights to judge") although ocr_read_dense_* was on disk. It finds them the way it finds the encoder and the reader.
        dense_file = (args.dense_file or find_weights(DENSE_COMPONENT, "best")) if getattr(args, "objective", "reader") == "dense" else None
        return gate_from_files(args, device, codec, FontBank(), TextSource(load_corpus(args.corpus)), args.encoder_file or find_weights(ENCODER_COMPONENT, "best"),
                               args.head_file or find_weights(HEAD_COMPONENT, "best"), "gate-only", dense_file=dense_file)
    return train(args)


if __name__ == "__main__":
    AS_SCRIPT = True
    _code = main()
    # Everything is on disk by now (weights, resume file, gate record). A process that cannot leave (a data-loader worker, a communication thread) must not keep six GPUs for the rest of
    # the wall time, as job 4923342 did: flush and leave without waiting for interpreter shutdown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_code if isinstance(_code, int) else 0)
