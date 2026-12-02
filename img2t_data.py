"""
Extended data options of image_to_text.py (CHANGELOG_img2t_data.md, Round 1). Opt-in: nothing here runs unless IMG2T_SOURCES is set.

Why a module of its own: the original data path of image_to_text.py (five sources, `Dataset.from_list` of rows that each carry a decoded PIL image) cannot hold
the image mix of 2026-11-10 (CLEVR, CLEVR-Math, GQA, VQAv2, TextVQA, ChartQA, Geometry3K; about 3.3 million questions over about 340,000 images): one
decoded copy of an image per question is hundreds of GB. Here every image is stored ONCE and the questions point at it:

    <DATA_DIR>/ext_<slug>/<source>/train.jsonl    one JSON object per question: input, target, source, aux, image_key
                                   val.jsonl
                                   images.bin       the image files, back to back, exactly as they were downloaded (see MAX SIDE)
                                   images.idx.json  {image_key: [offset, length]}
                                   DONE.json        what was built, with which options (a source is skipped when its marker matches)
    <DATA_DIR>/ext_<slug>/DONE.json                  the whole build

Nothing but one image is in memory while a source is built, and a build resumes at the next unfinished source (downloads are kept by the Hub cache and by
`.part` files). At training time the question rows are a few hundred MB of strings and the images are read from images.bin with os.pread: the file is
shared through the page cache by every rank, so the per-rank memory does not grow with the number of images.

IMG2T_SOURCES   comma list from SOURCES; unset = the original five-source path, unchanged. ai2d and scienceqa are not available here (they failed the
                paper's licence rule, see Logs/LICENSE_AUDIT.md).
IMG2T_CAP       questions kept per source, TRAINING split (default: no cap). Chosen by IMAGE GROUP: random images are taken whole (all their questions)
                until the cap is reached, so no image is stored for one question. A source whose training split has at most CAP questions is kept whole;
                a source above it keeps min(CAP, 75 % of its training split) (effective_cap): the user's rule "at most 75 % of the original entries".
IMG2T_VAL_CAP   validation questions kept per source (default 2000; 0 = the whole official validation split). Validation always comes from the
                dataset's own validation split, whose images are disjoint from the training split's.
IMG2T_EXTRA     (Round 2) EXTRA questions per capped source, taken after the base ones and tagged `tier: "extra"` in the rows. The image stage trains on the
                base rows only (load_rows' default); the reasoning stage's vae_image phase trains on base + extra ("expand the existing dataset", not a
                second dataset). The total kept per source is still at most 75 % of its training split. Default: no extra rows, as before.
IMG2T_MAX_SIDE  longest side, in pixels, of a stored image (default 1024). An image at or below it is stored byte for byte as downloaded; a larger one
                is resized (PNG stays PNG, anything else becomes JPEG quality 92, 4:4:4). The default keeps nearly every image at its original size, so no
                resolution ceiling is baked into the data: the model input size is a separate setting of image_to_text.py.
The three numbers are part of the folder name: a different value builds a new folder, and the progress file refuses a run whose options changed.

Standard library at import; PIL, pyarrow, requests and huggingface_hub are imported when a build needs them. Tests inject the Hub, the downloads and the
local datasets through `Context` (test_img2t_data.py).
"""
import collections
import hashlib
import io
import json
import os
import random
import shutil
import time
import zipfile

SOURCES = ("clevr", "clevr_math", "gqa", "vqav2", "textvqa", "chartqa", "geoqa")
UNAVAILABLE_HERE = {"ai2d": "failed the paper's licence rule (Logs/LICENSE_AUDIT.md)", "scienceqa": "failed the paper's licence rule (Logs/LICENSE_AUDIT.md)"}
CAP_MAX_FRACTION = 0.75           # a capped source keeps at most this share of its training split
DEFAULT_VAL_CAP = 2000
DEFAULT_MAX_SIDE = 1024
MIN_MAX_SIDE = 64
FORMAT_VERSION = 1
VQA_SOURCES = ("vqav2", "textvqa")        # the 10 human answers are kept with their repeats (aux), for the VQA accuracy of the reward

# Training-split sizes that cost a download to count; measured on the Hub in 2026-11. Only used for the cap's 75 % ceiling.
KNOWN_TRAIN_QUESTIONS = {"vqav2": 443757}

CLEVR_MATH_REPO, CLEVR_MATH_ZIP = "dali-does/clevr-math", "data/clevr-math.zip"
GQA_REPO, VQAV2_REPO, CHARTQA_REPO = "lmms-lab/GQA", "lmms-lab/VQAv2", "HuggingFaceM4/ChartQA"
TEXTVQA_URLS = {
    "train_json": "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_train.json",
    "val_json": "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json",
    "images_zip": "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip",      # members: train_images/<image_id>.jpg (train and val)
}


# =========================================================================== #
# Options
# =========================================================================== #
def parse_sources(raw):
    """None when unset or empty (the original path), else the sorted, validated list. A typo raises: a source must not silently drop out of the mix."""
    text = (raw or "").strip()
    if not text:
        return None
    names = [n.strip() for n in text.split(",")]
    for n in names:
        if n in UNAVAILABLE_HERE:
            raise ValueError(f"IMG2T_SOURCES: {n!r} is not available in the extended data path: it {UNAVAILABLE_HERE[n]}")
        if n not in SOURCES:
            raise ValueError(f"IMG2T_SOURCES: unknown source {n!r}; choose from {', '.join(SOURCES)} (comma separated)")
    if len(set(names)) != len(names):
        raise ValueError(f"IMG2T_SOURCES lists a source twice: {text!r}")
    return sorted(names)


def parse_count(name, raw, default):
    """default when unset, None for 0 ('no limit'), else the positive integer. Anything else raises."""
    text = (raw or "").strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return value or None


def parse_mode(env, seed):
    """The extended-data options as a plain dict (the progress file records it, the folder name comes from it), or None when IMG2T_SOURCES is unset. The
    other three variables belong to the extended path: set without IMG2T_SOURCES they raise instead of being ignored."""
    sources = parse_sources(env.get("IMG2T_SOURCES"))
    if sources is None:
        stray = [n for n in ("IMG2T_CAP", "IMG2T_VAL_CAP", "IMG2T_MAX_SIDE", "IMG2T_EXTRA") if (env.get(n) or "").strip()]
        if stray:
            raise ValueError(f"{', '.join(stray)} set without IMG2T_SOURCES: these options belong to the extended data path, set IMG2T_SOURCES to use them "
                             f"(left alone they would be silently ignored)")
        return None
    max_side = parse_count("IMG2T_MAX_SIDE", env.get("IMG2T_MAX_SIDE"), DEFAULT_MAX_SIDE)
    if max_side is None or max_side < MIN_MAX_SIDE:
        raise ValueError(f"IMG2T_MAX_SIDE must be at least {MIN_MAX_SIDE} pixels, got {env.get('IMG2T_MAX_SIDE')!r}")
    cap = parse_count("IMG2T_CAP", env.get("IMG2T_CAP"), None)
    extra = parse_count("IMG2T_EXTRA", env.get("IMG2T_EXTRA"), None)
    if extra and cap is None:
        raise ValueError("IMG2T_EXTRA needs IMG2T_CAP: without a cap every question is already kept, there is nothing to add")
    return {"sources": sources, "cap": cap, "cap_max_fraction": CAP_MAX_FRACTION, "val_cap": parse_count("IMG2T_VAL_CAP", env.get("IMG2T_VAL_CAP"), DEFAULT_VAL_CAP),
            "max_side": max_side, "seed": seed, "format": FORMAT_VERSION, "extra": extra}


def data_slug(mode):
    """The folder name of one combination of options (a different mix never lands in, or is read from, another's folder)."""
    return "ext_%s_cap%s_val%s_side%d_s%d%s" % ("+".join(mode["sources"]), mode["cap"] or "all", mode["val_cap"] or "all", mode["max_side"], mode["seed"],
                                                 "_extra%d" % mode["extra"] if mode.get("extra") else "")


def effective_cap(n, cap, fraction=CAP_MAX_FRACTION):
    """Questions kept of a training split of `n`: all of them when there is no cap or the split is no larger than the cap, else the cap, but never more
    than `fraction` of the split. (Just above the cap the result steps down to `fraction` of the split: the ceiling wins over the cap.)"""
    if cap is None or n <= cap:
        return n
    return max(1, min(cap, int(n * fraction)))


def limits(n, mode):
    """(base, total) training questions kept of a split of `n`: `base` is the cap rule of effective_cap, `total` adds IMG2T_EXTRA under the same 75 % ceiling
    (total >= base; equal when there is no extra or the whole split is already kept). The rows after the first `base` are tagged tier "extra"."""
    base = effective_cap(n, mode["cap"], mode["cap_max_fraction"])
    if not mode.get("extra") or base >= n:
        return base, base
    return base, max(base, min(mode["cap"] + mode["extra"], int(n * mode["cap_max_fraction"])))


def source_record(mode, name):
    return {"source": name, "cap": mode["cap"], "cap_max_fraction": mode["cap_max_fraction"], "val_cap": mode["val_cap"], "max_side": mode["max_side"],
            "seed": mode["seed"], "format": mode["format"], "extra": mode.get("extra")}


# =========================================================================== #
# Rows and images
# =========================================================================== #
def truncate_words(text, max_words):
    """image_to_text._truncate_words: unchanged (newlines of an MCQ included) up to max_words words, else the first max_words joined by single spaces."""
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def majority_answer(answers):
    """The most frequent non-empty answer; the earliest one among equals."""
    counts = collections.Counter(a for a in answers if a)
    return counts.most_common(1)[0][0] if counts else ""


def make_row(ctx, question, target, aliases, source, image_key, keep_counts=False):
    """One question row, or None when it has no question or answer. `aliases` end up pipe-joined in `aux` (the reward reads them): a "|" inside an
    answer would split it, so it becomes a space. keep_counts keeps repeated aliases (VQA accuracy counts how many humans gave an answer)."""
    question = truncate_words(str(question).strip(), ctx.max_words)
    target = str(target).replace("|", " ").strip() if target is not None else ""
    aliases = [str(a).replace("|", " ").strip() for a in aliases if a is not None and str(a).strip()]
    if not question or not target:
        return None
    aux = "|".join(aliases if keep_counts else list(dict.fromkeys([target] + aliases)))
    return {"input": question, "target": target, "source": source, "aux": aux, "image_key": image_key, "tier": "base"}


def prepare_image_bytes(raw, max_side):
    """The bytes to store for one image. The image is decoded completely first (a corrupt file raises here, in the build, not in a training job). At or
    below max_side on its longest side the original bytes are returned untouched; above it the image is resized (PNG stays PNG, anything else is
    re-encoded as JPEG quality 92 without chroma subsampling)."""
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        w, h = im.size
        if max(w, h) <= max_side:
            return raw
        scale = max_side / float(max(w, h))
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        fmt = (im.format or "").upper()
        small = im.convert("RGB").resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    if fmt == "PNG":
        small.save(buf, "PNG")
    else:
        small.save(buf, "JPEG", quality=92, subsampling=0)
    return buf.getvalue()


class SourceWriter:
    """Writes one source into `<final_dir>.partial` and moves it to `final_dir` on close(). Rows and images go straight to disk as they arrive."""

    def __init__(self, final_dir, max_side, log=print):
        self.final_dir, self.dir, self.max_side, self.log = final_dir, final_dir + ".partial", max_side, log
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self._bin = open(os.path.join(self.dir, "images.bin"), "wb")
        self._rows = {s: open(os.path.join(self.dir, s + ".jsonl"), "w", encoding="utf-8") for s in ("train", "val")}
        self.index, self.pos = {}, 0
        self.counts = {"train": 0, "val": 0, "images": 0, "image_bytes": 0, "skipped_images": 0}

    def image(self, key, raw):
        """Store an image once under `key`. False when it cannot be decoded (the caller drops the question)."""
        if key in self.index:
            return True
        try:
            data = prepare_image_bytes(raw, self.max_side)
        except Exception as e:
            self.counts["skipped_images"] += 1
            if self.counts["skipped_images"] <= 5:
                self.log(f"[data]   skipped image {key}: {type(e).__name__}: {str(e)[:100]}")
            return False
        self._bin.write(data)
        self.index[key] = [self.pos, len(data)]
        self.pos += len(data)
        self.counts["images"] += 1
        self.counts["image_bytes"] += len(data)
        return True

    def row(self, split, row):
        if row.get("image_key") is not None and row["image_key"] not in self.index:
            raise AssertionError(f"question row refers to image {row['image_key']!r} that was not stored (builder bug)")
        self._rows[split].write(json.dumps(row, ensure_ascii=False) + "\n")
        self.counts[split] += 1

    def close(self, record, extra=None):
        self._bin.close()
        for f in self._rows.values():
            f.close()
        with open(os.path.join(self.dir, "images.idx.json"), "w") as f:
            json.dump(self.index, f)
        done = {"record": record, "counts": self.counts, "built": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
        with open(os.path.join(self.dir, "DONE.json"), "w") as f:
            json.dump(done, f, indent=2)
        shutil.rmtree(self.final_dir, ignore_errors=True)
        os.replace(self.dir, self.final_dir)
        return done


class ImageRef:
    """A question's image: where to find it, not the pixels. Resolved (and decoded by the caller's .convert) only when the row is used."""
    __slots__ = ("store", "key")

    def __init__(self, store, key):
        self.store, self.key = store, key

    def pil(self):
        return self.store.pil(self.key)


class ImageStore:
    """Read access to the images.bin files of a built dataset. Descriptors are opened lazily and per process (a forked rank opens its own)."""

    def __init__(self, source_dirs):
        self.entries, self._fds, self._pid = {}, {}, os.getpid()
        for d in source_dirs:
            path = os.path.join(d, "images.bin")
            with open(os.path.join(d, "images.idx.json")) as f:
                for key, (off, n) in json.load(f).items():
                    if key in self.entries:
                        raise RuntimeError(f"image key {key!r} is in two sources' stores")
                    self.entries[key] = (path, off, n)

    def raw(self, key):
        path, off, n = self.entries[key]
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        fd = self._fds.get(path)
        if fd is None:
            fd = self._fds[path] = os.open(path, os.O_RDONLY)
        data = os.pread(fd, n, off)
        if len(data) != n:
            raise IOError(f"{path}: image {key!r} is truncated ({len(data)} of {n} bytes at offset {off})")
        return data

    def pil(self, key):
        from PIL import Image
        return Image.open(io.BytesIO(self.raw(key)))


_STORES = {}


def get_store(ext_dir, sources):
    ident = (os.path.abspath(ext_dir), tuple(sources))
    if ident not in _STORES:
        _STORES[ident] = ImageStore([os.path.join(ext_dir, s) for s in sources])
    return _STORES[ident]


def load_rows(ext_dir, mode, split, tiers=("base",)):
    """The `split` ('train' or 'val') rows of every source, interleaved (seeded shuffle), each with `image` = ImageRef. Needs a finished build. `tiers`: which
    rows to read: the base rows only by default (what the image stage trains on); ("base", "extra") adds the IMG2T_EXTRA slice. A row without a tier is base."""
    if not ext_done(ext_dir, mode):
        raise RuntimeError(f"{ext_dir} holds no finished extended dataset for {mode}; run ensure_dataset_ready (--prepare_data_only) first")
    store = get_store(ext_dir, mode["sources"])
    rows = []
    for name in mode["sources"]:
        with open(os.path.join(ext_dir, name, split + ".jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("tier", "base") not in tiers:
                    continue
                key = r.pop("image_key")
                if key not in store.entries:
                    raise RuntimeError(f"{name}/{split}.jsonl refers to image {key!r}, which images.bin does not hold")
                r["image"] = ImageRef(store, key)
                rows.append(r)
    random.Random("%s|%s|load" % (mode["seed"], split)).shuffle(rows)
    return rows


# =========================================================================== #
# Selection by image group
# =========================================================================== #
def select_by_group(rows, limit, key="image_key", rng=None):
    """`limit` rows of `rows`, taken as whole image groups (rows with the same `key`) in a random order, the last group cut to fit. limit None, or at
    least len(rows): every row, in the original order. Deterministic for a given rng seed and input order."""
    if limit is None or limit >= len(rows):
        return list(rows)
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    order = list(groups)
    (rng or random.Random(0)).shuffle(order)
    out = []
    for k in order:
        room = limit - len(out)
        if room <= 0:
            break
        out.extend(groups[k][:room])
    return out


# =========================================================================== #
# Downloads (the Hub and plain HTTPS), with the Round 6-8 lessons of ocr_to_text.py
# =========================================================================== #
def _retry(fn, what, tries=3, wait=15.0, log=print):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == tries:
                raise
            log(f"[data] {what} failed ({type(e).__name__}: {str(e)[:120]}); retrying ({attempt}/{tries - 1})")
            time.sleep(wait * attempt)


def use_plain_http_downloads(min_timeout=60):
    """See ocr_to_text.use_plain_http_downloads: hf_xet stalled behind the cluster proxy; the plain path resumes and honours the read timeout."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import constants
        if os.environ["HF_HUB_DISABLE_XET"].strip().lower() in ("1", "true", "yes", "on"):
            constants.HF_HUB_DISABLE_XET = True
        constants.HF_HUB_DOWNLOAD_TIMEOUT = max(int(getattr(constants, "HF_HUB_DOWNLOAD_TIMEOUT", 10) or 10), min_timeout)
    except Exception as e:
        print(f"[data] plain HTTP downloads not forced ({type(e).__name__}: {str(e)[:80]})")


def list_repo_shards(repo, folder, split):
    """The `<split>-*.parquet` files of a dataset repository under `folder`, sorted."""
    from huggingface_hub import HfApi
    names = _retry(lambda: HfApi().list_repo_files(repo, repo_type="dataset"), f"listing {repo}")
    shards = sorted(n for n in names if n.startswith(folder) and os.path.basename(n).startswith(split + "-") and n.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"{repo}: no '{split}-*.parquet' files under '{folder}'")
    return shards


def make_hub_fetch(cache_dir):
    def fetch(repo, filename):
        from huggingface_hub import hf_hub_download
        use_plain_http_downloads()
        return _retry(lambda: hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", cache_dir=cache_dir), f"downloading {repo}/{filename}")
    return fetch


def download_file(url, dest, what="", tries=4, log=print):
    """Stream `url` to `dest` through `dest + '.part'` (renamed only when complete, so a stopped download is never mistaken for a finished one), resuming
    from the part with a Range request after an error or a restart. A size that does not match the server's is an error."""
    import requests
    if os.path.isfile(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    last = None
    for attempt in range(1, tries + 1):
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, stream=True, headers=headers, timeout=(30, 120)) as r:
                if r.status_code == 416:                  # the part already holds the whole file
                    total = have
                else:
                    r.raise_for_status()
                    resumed = have > 0 and r.status_code == 206
                    if have and not resumed:
                        have = 0                          # the server ignored the Range header: start again
                    total = have + int(r.headers.get("content-length", 0) or 0)
                    next_report = have + (1 << 30)
                    with open(part, "ab" if resumed else "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                            have += len(chunk)
                            if have >= next_report:
                                log(f"[data] {what or os.path.basename(dest)}: {have / 1e9:.1f} of {total / 1e9:.1f} GB")
                                next_report += 1 << 30
            if total and os.path.getsize(part) != total:
                raise IOError(f"{what or url}: got {os.path.getsize(part)} bytes of {total}")
            os.replace(part, dest)
            return dest
        except Exception as e:
            last = e
            if attempt < tries:
                log(f"[data] {what or url} failed ({type(e).__name__}: {str(e)[:120]}); retrying ({attempt}/{tries - 1}), the download resumes")
                time.sleep(15.0 * attempt)
    raise last


def textvqa_files(raw_dir, log=print):
    """The annotation files and the image archive of TextVQA 0.5.1 (the dataset's own release, CC BY 4.0) in raw_dir, downloaded once. A manual copy of
    the three files into raw_dir is used as it is."""
    paths = {k: os.path.join(raw_dir, os.path.basename(url)) for k, url in TEXTVQA_URLS.items()}
    for k, url in TEXTVQA_URLS.items():
        download_file(url, paths[k], what=os.path.basename(url), log=log)
    return paths


def iter_parquet_rows(path, columns, batch_size=16):
    """The rows of a parquet file as dicts, a small batch at a time (an image column is {"bytes": ..., "path": ...})."""
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        for r in batch.to_pylist():
            yield r


# =========================================================================== #
# Context: what a builder needs from outside (the real Hub and downloads, or the fakes of the tests)
# =========================================================================== #
class Context:
    def __init__(self, mode, ext_dir, max_words=96, fetch=None, list_shards=list_repo_shards, clevr_dir=None, geometry_dir=None, textvqa=None,
                 format_mcq=None, mcq_letter=None, log=None):
        self.mode, self.ext_dir, self.max_words = mode, ext_dir, max_words
        self.fetch, self.list_shards = fetch, list_shards
        self.clevr_dir, self.geometry_dir, self.textvqa = clevr_dir, geometry_dir, textvqa
        self.format_mcq, self.mcq_letter = format_mcq, mcq_letter
        self.log = log or (lambda msg: print(msg, flush=True))

    def rng(self, *parts):
        return random.Random("|".join([str(self.mode["seed"])] + [str(p) for p in parts]))


def _report_selection(ctx, name, available, limit, kept_train, kept_val, val_available=None):
    cap = ctx.mode["cap"]
    ctx.log(f"[data] {name}: training questions available {available}; cap {cap if cap else 'none'} -> keep {limit}"
            f" ({100.0 * limit / max(1, available):.1f} % of the split, ceiling {int(100 * ctx.mode['cap_max_fraction'])} %); kept {kept_train} train"
            f" / {kept_val} val" + (f" (of {val_available} available)" if val_available is not None else ""))


def finalize_local(ctx, out, name, cand, fetch_image):
    """Selection and storage for a source whose questions are all known before any image is read. cand = {"train": [rows], "val": [rows]} (rows have
    image_key); fetch_image(key) returns the file bytes of an image. A question whose image cannot be read is dropped."""
    base, limit = limits(len(cand["train"]), ctx.mode)
    train = select_by_group(cand["train"], limit, rng=ctx.rng(name, "train"))
    for i, r in enumerate(train):
        r["tier"] = "base" if i < base else "extra"
    val = select_by_group(cand["val"], ctx.mode["val_cap"], rng=ctx.rng(name, "val"))
    for split, rows in (("train", train), ("val", val)):
        for r in rows:
            try:
                raw = fetch_image(r["image_key"])
            except Exception as e:
                out.counts["skipped_images"] += 1
                if out.counts["skipped_images"] <= 5:
                    ctx.log(f"[data]   {name}: image {r['image_key']} unreadable ({type(e).__name__}: {str(e)[:80]}); question dropped")
                continue
            if out.image(r["image_key"], raw):
                out.row(split, r)
    _report_selection(ctx, name, len(cand["train"]), limit, out.counts["train"], out.counts["val"], len(cand["val"]))


def collect_streaming(ctx, out, name, repo, split, shard_names, columns, row_fn, limit, base_limit=None):
    """Questions and images from parquet shards in which every row carries its image. row_fn(raw) -> (image_key, row) or None. With a limit the shards
    are visited in a seeded random order (a random sample of the shards, so only about limit/rows-per-shard of them are downloaded) and the walk stops at
    `limit` rows; without one every shard is read in order. Returns the number of rows kept."""
    names = list(shard_names)
    if limit is not None:
        ctx.rng(name, split, "shards").shuffle(names)
    kept = 0
    for i, shard in enumerate(names):
        if limit is not None and kept >= limit:
            break
        ctx.log(f"[data] {repo}: {shard} ({i + 1}/{len(names)}; {kept} {split} rows so far)")
        for raw in iter_parquet_rows(ctx.fetch(repo, shard), columns):
            if limit is not None and kept >= limit:
                break
            item = row_fn(raw)
            if item is None:
                continue
            key, row = item
            img = raw.get("image") or {}
            if img.get("bytes") and out.image(key, img["bytes"]):
                row["tier"] = "base" if (base_limit is None or kept < base_limit) else "extra"
                out.row(split, row)
                kept += 1
    return kept


# =========================================================================== #
# Sources
# =========================================================================== #
def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _clevr_image_path(root, filename):
    return os.path.join(root, "images", filename.split("_")[1], filename)        # CLEVR_<split>_<number>.png -> images/<split>/


def build_clevr(ctx, out):
    """CLEVR v1.0 (Johnson et al., CVPR 2017; CC BY 4.0): the official train / val questions (test has no answers) and the images of the extracted release."""
    root = ctx.clevr_dir()
    cand = {}
    for split in ("train", "val"):
        path = os.path.join(root, "questions", f"CLEVR_{split}_questions.json")
        if not os.path.isfile(path):
            raise RuntimeError(f"clevr: {path} not found")
        with open(path) as f:
            questions = json.load(f)["questions"]
        rows = (make_row(ctx, q.get("question"), q.get("answer"), [q.get("answer")], "clevr", "clevr/" + q["image_filename"])
                for q in questions if q.get("image_filename") and q.get("answer") is not None)
        cand[split] = [r for r in rows if r]
        del questions
    finalize_local(ctx, out, "clevr", cand, lambda key: _read_bytes(_clevr_image_path(root, key.split("/", 1)[1])))


def build_clevr_math(ctx, out):
    """CLEVR-Math (Lindstrom and Abraham 2022; CC BY 4.0): arithmetic questions over the CLEVR images ("Subtract all blue balls. ... How many balls are
    left?"). Its train split uses CLEVR's train images and its val split CLEVR's val images (checked on the release), so train and validation stay
    image-disjoint; the test split (other images) is not used. The images are read from the same CLEVR release."""
    root = ctx.clevr_dir()
    zip_path = ctx.fetch(CLEVR_MATH_REPO, CLEVR_MATH_ZIP)
    cand = {}
    with zipfile.ZipFile(zip_path) as z:
        for split in ("train", "val"):
            questions = json.loads(z.read(f"clevr-math-{split}.json"))["questions"]
            rows = (make_row(ctx, q.get("question"), q.get("answer"), [q.get("answer")], "clevr_math", "clevr_math/" + q["image_filename"])
                    for q in questions if q.get("image_filename") and q.get("answer") is not None)
            cand[split] = [r for r in rows if r]
            del questions
    finalize_local(ctx, out, "clevr_math", cand, lambda key: _read_bytes(_clevr_image_path(root, key.split("/", 1)[1])))


def build_textvqa(ctx, out):
    """TextVQA 0.5.1 (Singh et al., CVPR 2019; CC BY 4.0), from the dataset's own release. 10 human answers per question: the target is the most frequent
    one, `aux` keeps all ten with their repeats (VQA accuracy)."""
    files = ctx.textvqa()
    cand = {}
    for split in ("train", "val"):
        with open(files[split + "_json"]) as f:
            data = json.load(f)["data"]
        rows = []
        for it in data:
            answers = [a for a in it.get("answers", []) if a]
            r = make_row(ctx, it.get("question"), majority_answer(answers), answers, "textvqa", "textvqa/" + it["image_id"], keep_counts=True)
            if r:
                rows.append(r)
        cand[split] = rows
    with zipfile.ZipFile(files["images_zip"]) as z:
        finalize_local(ctx, out, "textvqa", cand, lambda key: z.read("train_images/%s.jpg" % key.split("/", 1)[1]))


def build_geoqa(ctx, out):
    """Geometry3K (Lu et al., ACL 2021; MIT): four-choice MCQ over a diagram, answered with the option's letter. Official train and val splits; the
    test split is left unused (it stays available for a final evaluation)."""
    root = ctx.geometry_dir()
    cand, paths = {}, {}
    for split in ("train", "val"):
        split_dir, rows = os.path.join(root, split), []
        if not os.path.isdir(split_dir):
            raise RuntimeError(f"geoqa: {split_dir} not found")
        for pid in sorted(os.listdir(split_dir)):
            pdir = os.path.join(split_dir, pid)
            data_path = os.path.join(pdir, "data.json")
            if not (os.path.isdir(pdir) and os.path.isfile(data_path)):
                continue
            with open(data_path) as f:
                d = json.load(f)
            question, choices, answer = d.get("problem_text"), d.get("choices"), d.get("answer")
            img = next((p for p in (os.path.join(pdir, n) for n in ("img_problem.png", "img_diagram.png")) if os.path.isfile(p)), None)
            if not (question and choices and answer and img):
                continue
            letter = ctx.mcq_letter(answer, choices)
            if letter is None:
                continue
            key = f"geoqa/{split}_{pid}"
            r = make_row(ctx, ctx.format_mcq(question, choices), letter, [letter], "geoqa", key)
            if r:
                rows.append(r)
                paths[key] = img
        cand[split] = rows
    finalize_local(ctx, out, "geoqa", cand, lambda key: _read_bytes(paths[key]))


def _gqa_questions(ctx, split):
    """The balanced questions of a GQA split, grouped by image id: {imageId: [row, ...]}."""
    names = ctx.list_shards(GQA_REPO, f"{split}_balanced_instructions/", split)
    by_image, n = collections.OrderedDict(), 0
    for name in names:
        for r in iter_parquet_rows(ctx.fetch(GQA_REPO, name), ["id", "imageId", "question", "answer"], batch_size=4096):
            row = make_row(ctx, r.get("question"), r.get("answer"), [r.get("answer")], "gqa", "gqa/" + str(r.get("imageId")))
            if row and r.get("imageId") is not None:
                by_image.setdefault(row["image_key"], []).append(row)
                n += 1
    return by_image, n


def build_gqa(ctx, out):
    """GQA balanced (Hudson and Manning, CVPR 2019): short answers to compositional questions about Visual Genome photos. Questions and images are in
    separate tables of the Hub repository (`<split>_balanced_instructions`, `<split>_balanced_images`, joined on imageId). With a cap the image shards are
    visited in a seeded random order and every image found brings ALL its questions, until the cap is reached."""
    for split in ("train", "val"):
        by_image, n = _gqa_questions(ctx, split)
        base, limit = limits(n, ctx.mode) if split == "train" else (None, ctx.mode["val_cap"])
        if limit is not None and limit >= n:
            limit = None
        shards = list(ctx.list_shards(GQA_REPO, f"{split}_balanced_images/", split))
        if limit is not None:
            ctx.rng("gqa", split, "shards").shuffle(shards)
        kept, seen = 0, set()
        for i, shard in enumerate(shards):
            if limit is not None and kept >= limit:
                break
            ctx.log(f"[data] {GQA_REPO}: {shard} ({i + 1}/{len(shards)}; {kept} {split} questions so far)")
            for raw in iter_parquet_rows(ctx.fetch(GQA_REPO, shard), ["id", "image"]):
                key = "gqa/" + str(raw["id"])
                if key not in by_image or key in seen:
                    continue
                if limit is not None and kept >= limit:
                    break
                img = (raw.get("image") or {}).get("bytes")
                if not img or not out.image(key, img):
                    continue
                seen.add(key)
                for row in by_image[key][: (limit - kept) if limit is not None else None]:
                    row["tier"] = "base" if (base is None or kept < base) else "extra"
                    out.row(split, row)
                    kept += 1
        if split == "train":
            _report_selection(ctx, "gqa", n, limit if limit is not None else n, out.counts["train"], 0)
        else:
            ctx.log(f"[data] gqa: kept {out.counts['val']} val questions of {n} (val cap {ctx.mode['val_cap'] or 'none'})")
        del by_image


def build_vqav2(ctx, out):
    """VQAv2 (Goyal et al., CVPR 2017; annotations CC BY 4.0, COCO images): open questions about photos, 10 human answers each. Train from the official
    train shards, validation from the official validation shards (COCO train2014 / val2014: image-disjoint). The target is the dataset's majority answer
    (`multiple_choice_answer`); `aux` keeps the ten human answers with their repeats (VQA accuracy)."""
    def row_fn(raw):
        answers = [a.get("answer") if isinstance(a, dict) else a for a in (raw.get("answers") or [])]
        row = make_row(ctx, raw.get("question"), raw.get("multiple_choice_answer"), answers, "vqav2", "vqav2/%s" % raw.get("image_id"), keep_counts=True)
        return (row["image_key"], row) if row else None

    columns = ["question", "multiple_choice_answer", "answers", "image_id", "image"]
    for split, shard_split in (("train", "train"), ("val", "validation")):
        shards = ctx.list_shards(VQAV2_REPO, "data/", shard_split)
        base = None
        if split == "train":
            base, limit = limits(KNOWN_TRAIN_QUESTIONS["vqav2"], ctx.mode)
            limit = None if limit >= KNOWN_TRAIN_QUESTIONS["vqav2"] else limit
        else:
            limit = ctx.mode["val_cap"]
        kept = collect_streaming(ctx, out, "vqav2", VQAV2_REPO, split, shards, columns, row_fn, limit, base_limit=base)
        ctx.log(f"[data] vqav2: kept {kept} {split} questions (limit {limit if limit is not None else 'none: every shard read'}"
                f"{'; the training split has about %d questions' % KNOWN_TRAIN_QUESTIONS['vqav2'] if split == 'train' else ''})")


def build_chartqa(ctx, out):
    """ChartQA (Masry et al., ACL Findings 2022; GPL-3.0, accepted for the paper by the user on 2026-11-10): questions about chart images, answered with a
    word or a number (relaxed accuracy). One image row per question in the parquet: an image is stored once under the hash of its bytes."""
    def row_fn(raw):
        img = (raw.get("image") or {}).get("bytes")
        labels = raw.get("label") or []
        labels = labels if isinstance(labels, list) else [labels]
        if not img or not labels:
            return None
        key = "chartqa/" + hashlib.sha1(img).hexdigest()[:16]
        row = make_row(ctx, raw.get("query"), labels[0], labels, "chartqa", key)
        return (key, row) if row else None

    columns = ["image", "query", "label"]
    for split in ("train", "val"):
        shards = ctx.list_shards(CHARTQA_REPO, "data/", split)
        limit = None
        if split == "train":
            # the split is small (28,299 questions, three shards): its size is known after reading it, so the cap needs one pass without a limit
            kept_all = _count_parquet_rows(ctx, CHARTQA_REPO, shards)
            base, limit = limits(kept_all, ctx.mode)
            limit = None if limit >= kept_all else limit
        else:
            limit = ctx.mode["val_cap"]
        kept = collect_streaming(ctx, out, "chartqa", CHARTQA_REPO, split, shards, columns, row_fn, limit, base_limit=base if split == "train" else None)
        ctx.log(f"[data] chartqa: kept {kept} {split} questions (limit {limit if limit is not None else 'none'})")


def _count_parquet_rows(ctx, repo, shards):
    import pyarrow.parquet as pq
    return sum(pq.ParquetFile(ctx.fetch(repo, s)).metadata.num_rows for s in shards)


BUILDERS = {"clevr": build_clevr, "clevr_math": build_clevr_math, "gqa": build_gqa, "vqav2": build_vqav2, "textvqa": build_textvqa,
            "chartqa": build_chartqa, "geoqa": build_geoqa}
assert set(BUILDERS) == set(SOURCES)


# =========================================================================== #
# The build
# =========================================================================== #
def source_done(src_dir, record):
    marker = os.path.join(src_dir, "DONE.json")
    if not (os.path.isfile(marker) and os.path.isfile(os.path.join(src_dir, "images.idx.json"))):
        return False
    try:
        with open(marker) as f:
            return json.load(f).get("record") == record
    except ValueError:
        return False


def ext_done(ext_dir, mode):
    marker = os.path.join(ext_dir, "DONE.json")
    if not os.path.isfile(marker):
        return False
    try:
        with open(marker) as f:
            if json.load(f).get("mode") != mode:
                return False
    except ValueError:
        return False
    return all(source_done(os.path.join(ext_dir, n), source_record(mode, n)) for n in mode["sources"])


def build_extended_dataset(ctx):
    """Builds every source of ctx.mode that has no finished folder yet, then writes the whole build's DONE.json. Returns the per-source counts."""
    mode, ext_dir = ctx.mode, ctx.ext_dir
    if ext_done(ext_dir, mode):
        ctx.log(f"[data] extended dataset already built at {ext_dir}")
        with open(os.path.join(ext_dir, "DONE.json")) as f:
            return json.load(f)["counts"]
    os.makedirs(ext_dir, exist_ok=True)
    marker = os.path.join(ext_dir, "DONE.json")
    if os.path.isfile(marker):
        os.remove(marker)                      # a build of another record is being redone: the stale marker must not outlive it
    counts = {}
    for name in mode["sources"]:
        src_dir, record = os.path.join(ext_dir, name), source_record(mode, name)
        if source_done(src_dir, record):
            with open(os.path.join(src_dir, "DONE.json")) as f:
                counts[name] = json.load(f)["counts"]
            ctx.log(f"[data] {name}: already built ({counts[name]['train']} train / {counts[name]['val']} val questions, {counts[name]['images']} images)")
            continue
        started = time.time()
        ctx.log(f"[data] ===== building {name} =====")
        out = SourceWriter(src_dir, mode["max_side"], log=ctx.log)
        try:
            BUILDERS[name](ctx, out)
        except BaseException:
            out._bin.close()
            for f in out._rows.values():
                f.close()
            raise
        if out.counts["train"] == 0 or out.counts["val"] == 0:
            raise RuntimeError(f"{name}: the build kept {out.counts['train']} train and {out.counts['val']} val questions; a source with an empty split "
                               f"is a failed build, not a mix (partial files stay in {out.dir})")
        done = out.close(record)
        counts[name] = done["counts"]
        ctx.log(f"[data] {name}: {done['counts']['train']} train / {done['counts']['val']} val questions, {done['counts']['images']} images "
                f"({done['counts']['image_bytes'] / 1e9:.2f} GB), {done['counts']['skipped_images']} skipped, {(time.time() - started) / 60:.1f} min")
    total = sum(c["train"] for c in counts.values())
    ctx.log("[data] training questions per source (share of the mix): " +
            ", ".join(f"{n} {c['train']} ({100.0 * c['train'] / max(1, total):.1f} %)" for n, c in counts.items()))
    with open(marker, "w") as f:
        json.dump({"mode": mode, "counts": counts, "built": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    return counts
