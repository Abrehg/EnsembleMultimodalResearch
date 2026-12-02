"""
Text rows of a text_to_text dataset, for the later stages' replay (CHANGELOG_t2t_replay.md, Round 1).

ocr_to_text.py and reasoning_to_text.py train a decoder that text_to_text.py made fluent on long, input-grounded text (worked solutions,
summaries, explanations). Their own answers are one to a few tokens long, so without text rows in their mix the decoder forgets the long-form
writing the reasoning module is meant to call (measured: the decoder's cross-entropy on real long text rose from 11 to 27 nats over the OCR and
reasoning stages of the fit mock, Logs/RUNS_CATALOG.md section 27a). This module is the part of the replay that both stages share:

  * which sources a dataset tag has and which of them are clean (meta_for / clean_wide_sources / parse_sources). The wide stage-2 sources are
    recorded in `compiled_<tag>.meta.json` with the decision the license gate took; `wide` in a source list means only the sources whose card
    license was allowed without asking (decision "ok"). A source that needed T2T_ALLOW_NONCOMMERCIAL or T2T_ALLOW_UNVERIFIED_LICENSE
    (sciq, esnli_expl, xsum in the first builds) is replayed only when it is named in the list, so the license choice stays visible and explicit.
  * the token cap of each source's target (target_caps): the caps recorded in the meta, plus asqa's 256. A longer cap than the stage's own
    answer cap is what keeps a long target from being cut and teaching a false early stop.
  * the rows themselves, read from `train_<tag>.csv` / `val_<tag>.csv`, with at most `per_source_cap` rows kept per source (a seeded reservoir,
    so a 200,000-row source does not fill the memory of every rank), converted to the character space of the stage (text_escape.convert).
  * the per-epoch windows (pools_for / rows_for_epoch) and the validation rows whose question was not trained on (clean_val_rows).

Standard library plus text_escape only (no torch), so it can be tested and dry-run on the login node.
"""
import csv
import json
import os
import random

import text_escape

OLD_SOURCES = ["logi_glue", "trivia_qa", "nq_open", "asqa", "deepmind_math", "minerva_math"]
BASE_TARGET_CAPS = {"asqa": 256}          # tokens; the one long-answer source of the base dataset (stage 2 trains it up to 256)
DEFAULT_POOL_CAP = 20000                  # rows kept per source in the replay pools


def tag_suffix(tag):
    return f"_{tag}" if tag else ""


def meta_for(data_dir, tag):
    """The dataset tag's compiled_<tag>.meta.json as a dict ({} for the untagged and 'long' datasets, which record none)."""
    path = os.path.join(data_dir, f"compiled{tag_suffix(tag)}.meta.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def clean_wide_sources(meta):
    """The wide sources of a dataset whose card license the build accepted without a switch (decision 'ok'), in the order the meta lists them."""
    licenses = meta.get("licenses", {})
    return [s for s in meta.get("wide_sources", []) if (licenses.get(s) or {}).get("decision") == "ok"]


def flagged_wide_sources(meta):
    """{source: decision} of the wide sources that needed a license switch (noncommercial or unverified)."""
    licenses = meta.get("licenses", {})
    return {s: (licenses.get(s) or {}).get("decision", "not recorded") for s in meta.get("wide_sources", [])
            if (licenses.get(s) or {}).get("decision") != "ok"}


def known_sources(meta):
    return OLD_SOURCES + [s for s in meta.get("wide_sources", []) if s not in OLD_SOURCES]


def parse_sources(name, raw, meta, default):
    """The list of source names. `raw` is a comma-separated list of source names and the words `old` (the six base sources) and `wide` (the
    license-clean wide sources of the tag); empty uses `default` (the same notation). Unknown names, duplicates and a `wide` that expands to
    nothing raise: a typo must not silently shrink the mix."""
    text = (raw or "").strip() or default
    out = []
    for token in (t.strip() for t in text.split(",") if t.strip()):
        if token == "old":
            names = list(OLD_SOURCES)
        elif token == "wide":
            names = clean_wide_sources(meta)
            if not names:
                raise ValueError(f"{name}: 'wide' names no sources, because the dataset's meta lists no license-clean wide sources "
                                 f"(wide_sources {meta.get('wide_sources')}). Name the sources you want, or use a tag built with T2T_EXTEND_FROM.")
        else:
            names = [token]
        for n in names:
            if n in out:
                raise ValueError(f"{name}: source {n!r} is listed twice in {text!r}")
            out.append(n)
    known = known_sources(meta)
    bad = [n for n in out if n not in known]
    if not out or bad:
        raise ValueError(f"{name}: unknown source(s) {bad or text!r}; this dataset has {known}")
    return out


def default_sources_text(meta):
    """'old' plus 'wide' when the dataset has license-clean wide sources (the notation parse_sources reads)."""
    return "old,wide" if clean_wide_sources(meta) else "old"


def target_caps(meta, sources):
    """{source: token cap} for the sources whose targets are longer than a stage's own answers (the base asqa cap and the meta's wide caps)."""
    caps = {**BASE_TARGET_CAPS, **{k: int(v) for k, v in (meta.get("target_caps") or {}).items()}}
    return {s: caps[s] for s in sources if s in caps}


def split_evenly(total, parts):
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def normalize_question(text):
    return " ".join(str(text).lower().split())


def read_rows(data_dir, tag, split, sources, layer, meta=None, per_source_cap=DEFAULT_POOL_CAP, seed=0, prefix=""):
    """The rows of `<split>_<tag>.csv` (split 'train' or 'val') whose source is in `sources`, as {input, target, source, aux, image: None}, written in
    the text-layer setting `layer` (None or a text_escape settings record; the file's own setting is the meta's 'text_escape'). At most
    `per_source_cap` rows are kept per source (None = all): a seeded reservoir sample, order-independent of the file's length. `prefix` is put in
    front of every source name (reasoning_to_text.py uses 't2t_' because it has its own sources named logi_glue and gsm8k)."""
    meta = meta_for(data_dir, tag) if meta is None else meta
    recorded = meta.get("text_escape") or None
    path = os.path.join(data_dir, f"{split}{tag_suffix(tag)}.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"text replay: {path} does not exist (tag {tag!r} of the text_to_text data in {data_dir})")
    rng = random.Random(seed)
    wanted = set(sources)
    kept, seen = {s: [] for s in sources}, {s: 0 for s in sources}
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            src = r["source"]
            if src not in wanted:
                continue
            seen[src] += 1
            if per_source_cap is None or len(kept[src]) < per_source_cap:
                kept[src].append(r)
            else:
                j = rng.randrange(seen[src])
                if j < per_source_cap:
                    kept[src][j] = r
    rows = []
    for src in sources:
        for r in kept[src]:
            rows.append({"input": text_escape.convert(r["input"], recorded, layer), "target": text_escape.convert(r["target"], recorded, layer),
                         "source": prefix + src, "aux": text_escape.convert_aliases(r.get("aux", ""), recorded, layer), "image": None})
    return rows


def pools_for(rows, sources, seed, prefix=""):
    """{source: its rows, shuffled once}. A source without rows raises (the mix would silently shrink)."""
    pools = {}
    for src in sources:
        own = [r for r in rows if r["source"] == prefix + src]
        if not own:
            raise RuntimeError(f"text replay: no training rows of source {src!r}")
        random.Random(seed).shuffle(own)
        pools[src] = own
    return pools


def rows_for_epoch(pools, total, epoch):
    """Exactly `total` rows: each source gives its share from a window that moves on by that share every epoch (wrapping), so epochs see different
    rows and a resumed run rebuilds the same ones from the epoch number alone."""
    out = []
    for (src, rows), n in zip(pools.items(), split_evenly(total, len(pools))):
        start = (epoch * n) % len(rows)
        out.extend(rows[(start + j) % len(rows)] for j in range(n))
    return out


def clean_val_rows(train_rows, val_rows, sources, total, seed, prefix=""):
    """Up to `total` validation rows of `sources`, split evenly, whose normalized question is not among that source's training questions.
    Returns (rows, {source: how many were available after the filter})."""
    seen = {}
    for r in train_rows:
        seen.setdefault(r["source"], set()).add(normalize_question(r["input"]))
    picked, available = [], {}
    for src, n in zip(sources, split_evenly(total, len(sources))):
        own = [r for r in val_rows if r["source"] == prefix + src and normalize_question(r["input"]) not in seen.get(prefix + src, ())]
        available[src] = len(own)
        random.Random(seed).shuffle(own)
        picked.extend(own[:n])
    return picked, available
