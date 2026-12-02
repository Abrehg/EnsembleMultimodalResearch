"""
A text_to_text dataset tag made from another one by leaving wide sources out (CHANGELOG_derive_wide_dataset.md, Round 1).

Why this is a filter and not a second build. text_to_text.split_extended_dataset splits every new source with ONE random generator that walks the sources in
alphabetical order, so building a tag without a source changes the generator's state for every source after it: the validation rows of those sources would
differ from the first tag's, and rows that the first tag trained on would turn up as validation rows of the second (the leak that made the wide-full / wide-clean
comparison impossible for the small sources, CHANGELOG_text_to_text.md Round 41 and RUNS_CATALOG.md section 30b). Filtering the finished files keeps every other
row, its split and its order exactly as they were, so two decoders trained on the two tags can be compared on the SAME validation rows, and the new tag's
training rows are a subset of the old tag's. No network, no tokenizer, no GPU; it reads the old tag and never modifies it.

    python3 tools/derive_wide_dataset.py <data dir> <source tag> <new tag> --drop cnn_dailymail [--dry-run]
    python3 tools/derive_wide_dataset.py $CLUSTER_SCRATCH/text_to_text_data wide-clean wide-core --drop cnn_dailymail

Reads train_<tag>.csv, val_<tag>.csv, compiled_<tag>.csv and compiled_<tag>.meta.json of the source tag and writes the four files of the new tag: the same rows
minus the dropped sources, and a meta that drops them from `rows`, `per_source`, `wide_sources`, `licenses`, `dropped`, `target_caps` and
`caps.input_len_overrides` and adds `derived_from` (the source tag, the dropped sources, the rows removed). Only WIDE sources can be dropped: the base dataset's
rows (stage 1) are never touched.

--add-from <tag> (Round 2) also APPENDS the wide sources of another finished tag (built on the same base with the same text layer and caps, for example wide-newsrc, which holds
only the sources added to a mix): their rows, with the train / validation split that tag gave them, follow the kept rows in train, val and compiled, and the meta gains their
`wide_sources`, `licenses`, `dropped`, `target_caps` and input caps, `per_source` and `rows`, and `derived_from.added_from`. Every kept row, its split and its order are still the
source tag's, so the validation rows of the old sources are the same rows in the old and the new tag; the added sources bring their own held-out rows. The added tag's base
rows are ignored. It refuses sources that would appear twice and tags that disagree on the base, the text layer or the word cap.
    python3 tools/derive_wide_dataset.py <data dir> wide-clean wide-bal --drop cnn_dailymail --add-from wide-newsrc Files are written under temporary names and renamed at the end, compiled_<tag>.csv last, because that file is what the
launchers look for to decide that a tag exists. It refuses to run when a file of the new tag exists (delete a partial one yourself), when the meta does not
agree with the files (the rows it would remove differ from the record), or when nothing would be left. Exit codes: 0 done (or a dry run that would succeed), 2 refused.
"""
import argparse
import csv
import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project root: t2t_replay.py lives there
from collections import Counter

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))

KINDS = ("train", "val", "compiled")
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Refused(Exception):
    pass


def csv_path(data_dir, kind, tag):
    return os.path.join(data_dir, f"{kind}_{tag}.csv")


def meta_path(data_dir, tag):
    return os.path.join(data_dir, f"compiled_{tag}.meta.json")


def filter_csv(src_path, dst_path, drop, append_path=None, append_sources=()):
    """Copy src_path to dst_path without the rows whose `source` is in `drop` (the other rows are written exactly as text_to_text._write_csv writes them:
    csv.DictWriter defaults, newline=""). With append_path, the rows of that file whose source is in append_sources follow them (the file's other rows are ignored).
    Returns (Counter of rows kept per source, Counter of rows removed per source, Counter of rows appended per source)."""
    kept, removed, added = Counter(), Counter(), Counter()
    with open(src_path, newline="", encoding="utf-8") as fi, open(dst_path, "w", newline="", encoding="utf-8") as fo:
        reader = csv.DictReader(fi)
        if "source" not in (reader.fieldnames or []):
            raise Refused(f"{src_path} has no 'source' column")
        writer = csv.DictWriter(fo, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            source = row["source"]
            if source in drop:
                removed[source] += 1
                continue
            kept[source] += 1
            writer.writerow(row)
        if append_path:
            with open(append_path, newline="", encoding="utf-8") as fa:
                extra = csv.DictReader(fa)
                if extra.fieldnames != reader.fieldnames:
                    raise Refused(f"{append_path} has the columns {extra.fieldnames}, {src_path} has {reader.fieldnames}")
                for row in extra:
                    if row["source"] in append_sources:
                        added[row["source"]] += 1
                        writer.writerow(row)
    return kept, removed, added


def new_meta(meta, src_tag, drop, kept_compiled, removed, add_tag=None, add_meta=None, added=None):
    """The meta of the derived tag. Everything not listed in the module docstring is copied unchanged (extends, stage2_set, full, math_levels, text_escape...)."""
    out = json.loads(json.dumps(meta))                       # a deep copy
    out["rows"] = sum(kept_compiled.values())
    out["per_source"] = {s: n for s, n in meta.get("per_source", {}).items() if s not in drop}
    out["wide_sources"] = [s for s in meta["wide_sources"] if s not in drop]
    for key in ("licenses", "dropped", "target_caps"):
        if key in out:
            out[key] = {s: v for s, v in out[key].items() if s not in drop}
    overrides = out.get("caps", {}).get("input_len_overrides")
    if isinstance(overrides, dict):
        out["caps"]["input_len_overrides"] = {s: v for s, v in overrides.items() if s not in drop}
    out["derived_from"] = {"tag": src_tag, "removed_sources": sorted(drop), "removed_rows": {k: dict(v) for k, v in removed.items()}}
    if add_tag:
        new = [s for s in add_meta["wide_sources"]]
        out["wide_sources"] = out["wide_sources"] + new
        for s in new:
            out["per_source"][s] = int(added["compiled"][s])
        for key in ("licenses", "dropped", "target_caps"):
            if key in add_meta:
                out.setdefault(key, {}).update({s: v for s, v in add_meta[key].items() if s in new})
        add_over = add_meta.get("caps", {}).get("input_len_overrides", {})
        out.setdefault("caps", {}).setdefault("input_len_overrides", {}).update({s: v for s, v in add_over.items() if s in new})
        out["caps"]["input_len_overrides"] = dict(sorted(out["caps"]["input_len_overrides"].items()))
        out["derived_from"]["added_from"] = {"tag": add_tag, "sources": new, "added_rows": {k: dict(v) for k, v in added.items()}}
    return out


def plan(data_dir, src_tag, dst_tag, drop, add_tag=None):
    """Checks everything that can be checked before a row is read; returns the source meta (and, with add_tag, the added tag's meta too). Raises Refused."""
    for tag in (src_tag, dst_tag) + ((add_tag,) if add_tag else ()):
        if not TAG_RE.match(tag):
            raise Refused(f"'{tag}' is not a usable tag (letters, digits, '.', '_' and '-' only)")
    if src_tag == dst_tag:
        raise Refused("the new tag must differ from the source tag")
    if not drop and not add_tag:
        raise Refused("--drop names no source")
    if not os.path.isfile(meta_path(data_dir, src_tag)):
        raise Refused(f"{meta_path(data_dir, src_tag)} is missing: the source tag must be a finished wide dataset")
    for kind in KINDS:
        if not os.path.isfile(csv_path(data_dir, kind, src_tag)):
            raise Refused(f"{csv_path(data_dir, kind, src_tag)} is missing")
    with open(meta_path(data_dir, src_tag)) as f:
        meta = json.load(f)
    wide = list(meta.get("wide_sources", []))
    if not wide:
        raise Refused(f"the meta of '{src_tag}' lists no wide sources")
    not_wide = sorted(set(drop) - set(wide))
    if not_wide:
        raise Refused(f"{not_wide} are not wide sources of '{src_tag}' ({wide}); only wide sources can be dropped, the base dataset is never touched")
    if not [s for s in wide if s not in drop] and not add_tag:
        raise Refused("nothing would be left of the wide sources")
    exists = [p for p in [csv_path(data_dir, k, dst_tag) for k in KINDS] + [meta_path(data_dir, dst_tag)] if os.path.exists(p)]
    if exists:
        raise Refused(f"the new tag already has files: {exists}. Nothing was written; delete a partial tag yourself if you want to derive it again.")
    if not add_tag:
        return meta
    if add_tag in (src_tag, dst_tag):
        raise Refused("--add-from must name a tag other than the source and the new tag")
    if not os.path.isfile(meta_path(data_dir, add_tag)):
        raise Refused(f"{meta_path(data_dir, add_tag)} is missing: --add-from must be a finished wide dataset (tools/build_wide_dataset.sh ARM=bal builds wide-newsrc first)")
    for kind in KINDS:
        if not os.path.isfile(csv_path(data_dir, kind, add_tag)):
            raise Refused(f"{csv_path(data_dir, kind, add_tag)} is missing")
    with open(meta_path(data_dir, add_tag)) as f:
        add_meta = json.load(f)
    new = list(add_meta.get("wide_sources", []))
    if not new:
        raise Refused(f"the meta of '{add_tag}' lists no wide sources")
    twice = sorted(set(new) & {s for s in wide if s not in drop})
    if twice:
        raise Refused(f"{twice} are wide sources of both '{src_tag}' (kept) and '{add_tag}': a source would appear twice")
    for key in ("extends", "stage2_set", "full"):
        if meta.get(key) != add_meta.get(key):
            raise Refused(f"'{src_tag}' and '{add_tag}' disagree on {key!r}: {meta.get(key)!r} against {add_meta.get(key)!r}; they are not built on the same base")
    if (meta.get("text_escape") or None) != (add_meta.get("text_escape") or None):
        raise Refused(f"'{src_tag}' uses the text layer {meta.get('text_escape')} and '{add_tag}' {add_meta.get('text_escape')}: a mix needs one character space")
    if meta.get("caps", {}).get("max_input_len") != add_meta.get("caps", {}).get("max_input_len"):
        raise Refused(f"the word caps differ: max_input_len {meta.get('caps', {}).get('max_input_len')} against {add_meta.get('caps', {}).get('max_input_len')}")
    return meta, add_meta


def derive(data_dir, src_tag, dst_tag, drop, dry_run=False, out=print, add_from=None):
    drop = sorted(set(drop))
    planned = plan(data_dir, src_tag, dst_tag, drop, add_from)
    meta, add_meta = planned if add_from else (planned, None)
    add_sources = add_meta["wide_sources"] if add_meta else []
    tmp = {k: os.path.join(data_dir, f".{k}_{dst_tag}.csv.tmp") for k in KINDS}
    tmp_meta = os.path.join(data_dir, f".compiled_{dst_tag}.meta.json.tmp")
    out(f"[derive] {src_tag!r} -> {dst_tag!r}, leaving out {drop}" + (f", adding {add_sources} from {add_from!r}" if add_from else "")
        + f" (the source tag is not modified){'  [dry run: counting only]' if dry_run else ''}")
    kept, removed, added = {}, {}, {}
    try:
        for kind in KINDS:
            dst = os.devnull if dry_run else tmp[kind]
            kept[kind], removed[kind], added[kind] = filter_csv(csv_path(data_dir, kind, src_tag), dst, set(drop),
                                                                 csv_path(data_dir, kind, add_from) if add_from else None, add_sources)
            out(f"[derive]   {kind:8s} kept {sum(kept[kind].values()):>9,}   removed {sum(removed[kind].values()):>9,} {dict(removed[kind])}"
                + (f"   added {sum(added[kind].values()):>9,}" if add_from else ""))
        per_source = meta.get("per_source", {})
        for source in drop:
            if removed["compiled"][source] != per_source.get(source, removed["compiled"][source]):
                raise Refused(f"the meta records {per_source.get(source)} rows of '{source}' but compiled_{src_tag}.csv holds {removed['compiled'][source]}: "
                              f"the record and the files disagree, nothing was written")
            if removed["train"][source] + removed["val"][source] != removed["compiled"][source]:
                raise Refused(f"'{source}': {removed['train'][source]} train + {removed['val'][source]} val rows are not the {removed['compiled'][source]} of "
                              f"compiled_{src_tag}.csv; the split and the compiled file disagree, nothing was written")
        for source in meta["wide_sources"]:
            if source not in drop:
                have = kept["train"][source] + kept["val"][source]
                if have != kept["compiled"][source]:
                    raise Refused(f"'{source}': {have} train + val rows but {kept['compiled'][source]} in compiled_{src_tag}.csv, nothing was written")
        for source in add_sources:
            if added["train"][source] + added["val"][source] != added["compiled"][source] or added["compiled"][source] != add_meta.get("per_source", {}).get(source, added["compiled"][source]):
                raise Refused(f"'{source}' of '{add_from}': {added['train'][source]} train + {added['val'][source]} val rows, {added['compiled'][source]} compiled, "
                              f"{add_meta.get('per_source', {}).get(source)} recorded: the files and the record disagree, nothing was written")
            if added["compiled"][source] == 0:
                raise Refused(f"'{source}' has no rows in '{add_from}'")
        result = new_meta(meta, src_tag, set(drop), {s: kept["compiled"][s] + added["compiled"][s] for s in set(kept["compiled"]) | set(added["compiled"])},
                          removed, add_from, add_meta, added)
        if dry_run:
            out("[derive] dry run: the files agree with the record; nothing was written")
            return result
        with open(tmp_meta, "w") as f:
            json.dump(result, f, indent=2)
        os.replace(tmp["train"], csv_path(data_dir, "train", dst_tag))
        os.replace(tmp["val"], csv_path(data_dir, "val", dst_tag))
        os.replace(tmp_meta, meta_path(data_dir, dst_tag))
        os.replace(tmp["compiled"], csv_path(data_dir, "compiled", dst_tag))        # last: the launchers treat this file as 'the tag exists'
    except BaseException:
        for p in list(tmp.values()) + [tmp_meta]:
            if os.path.exists(p):
                os.remove(p)
        raise
    out(f"[derive] wrote {dst_tag!r}: {result['rows']:,} new rows from {result['wide_sources']}; "
        f"train {sum(kept['train'].values()):,} / val {sum(kept['val'].values()):,}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_dir")
    p.add_argument("source_tag")
    p.add_argument("new_tag")
    p.add_argument("--drop", default="", help="comma-separated wide sources to leave out (may be empty when --add-from is given)")
    p.add_argument("--add-from", default=None, help="append the wide sources of this finished tag (see the module docstring)")
    p.add_argument("--dry-run", action="store_true", help="read and count, write nothing")
    args = p.parse_args(argv)
    drop = [s.strip() for s in args.drop.split(",") if s.strip()]
    try:
        derive(args.data_dir, args.source_tag, args.new_tag, drop, dry_run=args.dry_run, add_from=args.add_from)
    except Refused as e:
        print(f"[derive] REFUSED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
