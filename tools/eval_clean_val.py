"""
Evaluate text_to_text checkpoints on validation rows whose question never occurs in the training rows
(CHANGELOG_text_to_text.md, Round 21; RUNS_CATALOG.md section 7).

The train/val split is row-level with no deduplication, so most TriviaQA (84.5%) and logi_glue (67%) validation questions also appear
verbatim in training, with the same answer. Validation loss and first-token accuracy on those rows measure memorization. This script splits
the validation rows into
  clean   the normalized question is not in the training rows of that source   (the honest generalization measure)
  seen    the question is in the training rows                                  (memorization territory)
and reports, per checkpoint, subset and source: first-token accuracy against the majority baseline, first-token cross-entropy and the
state-use gap (the same numbers as the [per-source] lines of training). For the 'seen' subset it also prints the accuracy of a pure lookup
rule (predict the first answer token the training rows give for that exact question), which is what a model that only memorizes would reach.

  python tools/eval_clean_val.py --ckpt stage0=t2t_stage0 --ckpt stage1_best=t2t_stage1:best --ckpt stage1_latest=t2t_stage1:latest
A checkpoint spec is LABEL=PREFIX or LABEL=PREFIX:TAG with TAG best or latest; without a tag, best is tried first (as build_model does).
The architecture is taken from stage0_winner.json (the same config stages 1 and 2 train with); --no-winner-config skips that.
No training, no writes except the optional --out JSON.

Free-run measures (CHANGELOG_text_to_text.md, Round 28): --free-run N also generates (greedy) for N clean validation rows per source and reports, per
source, the mean reward, ROUGE-L against the reference, the final-answer accuracy of worked solutions (gsm8k, orca_math, math_l1_3), the loop rate
(a 4-gram repeated three times, or the output ran into the token cap), the share of generations that stop at the cap, distinct-2, the share of
outputs containing the unknown-token glyph and the share with a dangling escape. Everything is scored in the original character space (the text layer
undone), so an escaped and a raw dataset are measured alike. Evaluate a stage-2 variant with the same T2T_RUN_TAG / T2T_DECODER_LAYERS /
T2T_DECODER_TOKEN_MEMORY it was trained with.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "models"))
sys.path.insert(0, os.path.join(HERE, "training_scripts"))        # text_to_text.py lives there since 2026-11-03


# --------------------------------------------------------------------------- #
# Pure helpers (no torch, no model): unit-tested in test_eval_clean_val.py
# --------------------------------------------------------------------------- #
def normalize_input(text):
    """Lower-case with whitespace collapsed: the key used to decide that two questions are the same."""
    return " ".join(str(text).lower().split())


def split_paths(spec):
    """The paths of a --train-csv value: one path, or several separated by commas (empty items dropped)."""
    return [part.strip() for part in str(spec or "").split(",") if part.strip()]


def split_clean_seen(train_rows, val_rows):
    """{source: (clean_rows, seen_rows)}: a validation row is 'seen' when its normalized input occurs in the training rows of the same source."""
    train_inputs = {}
    for r in train_rows:
        train_inputs.setdefault(r["source"], set()).add(normalize_input(r["input"]))
    out = {}
    for r in val_rows:
        seen = normalize_input(r["input"]) in train_inputs.get(r["source"], ())
        out.setdefault(r["source"], ([], []))[1 if seen else 0].append(r)
    return out


def lookup_accuracy(train_rows, rows, first_token):
    """Accuracy, over the rows whose question is in the training rows, of 'predict the first answer token the training rows give for it'
    (the most common one if they disagree). Returns (accuracy, number of rows it applies to); (nan, 0) when none apply.
    first_token(target_text) -> hashable id; only the training rows whose question is needed are tokenized."""
    needed = {(r["source"], normalize_input(r["input"])) for r in rows}
    table = {}
    for r in train_rows:
        key = (r["source"], normalize_input(r["input"]))
        if key in needed:
            table.setdefault(key, Counter())[first_token(r["target"])] += 1
    hits = n = 0
    for r in rows:
        counts = table.get((r["source"], normalize_input(r["input"])))
        if counts is None:
            continue
        n += 1
        hits += int(counts.most_common(1)[0][0] == first_token(r["target"]))
    return (hits / n if n else float("nan")), n


def parse_ckpt_spec(spec):
    """'label=prefix' or 'label=prefix:tag' -> (label, prefix, tag or None)."""
    if "=" not in spec:
        raise ValueError(f"checkpoint spec {spec!r} must look like LABEL=PREFIX or LABEL=PREFIX:best|latest")
    label, rest = spec.split("=", 1)
    prefix, _, tag = rest.partition(":")
    if not label or not prefix:
        raise ValueError(f"checkpoint spec {spec!r} has an empty label or prefix")
    if tag not in ("", "best", "latest"):
        raise ValueError(f"checkpoint tag must be best or latest, got {tag!r}")
    return label, prefix, (tag or None)


UNK_GLYPH = "\u2047"          # what the tokenizer's unknown token decodes to


def has_repeated_ngram(text, n=4, times=3):
    """True when some word n-gram occurs at least `times` times: the looping the free-run text of the first stage 2 showed."""
    words = text.split()
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return any(c >= times for c in counts.values())


def distinct_n(texts, n=2):
    """Unique word n-grams over all texts divided by all word n-grams (0.0 when there are none)."""
    grams = [tuple(w[i:i + n]) for w in (t.split() for t in texts) for i in range(len(w) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def summarize_free_run(source, records, rouge, final_answer, worked_sources, unescape, malformed):
    """One source's free-run numbers from records of {pred, target, reward, capped}; the callables are text_to_text's (passed in so this stays
    testable without torch). Scored on the text with the layer undone."""
    n = len(records)
    if not n:
        return {"n": 0}
    preds = [unescape(r["pred"]) for r in records]
    golds = [unescape(r["target"]) for r in records]
    out = {
        "n": n,
        "reward": sum(r["reward"] for r in records) / n,
        "rouge_l": sum(rouge(p, g) for p, g in zip(preds, golds)) / n,
        "loop_rate": sum(1 for p, r in zip(preds, records) if has_repeated_ngram(p) or r["capped"]) / n,
        "capped_rate": sum(1 for r in records if r["capped"]) / n,
        "distinct2": distinct_n(preds, 2),
        "unk_rate": sum(1 for p in preds if UNK_GLYPH in p) / n,
        "dangling_escape_rate": sum(1 for r in records if malformed(r["pred"]) > 0) / n,
        "mean_words": sum(len(p.split()) for p in preds) / n,
    }
    if source in worked_sources:
        out["final_answer_acc"] = sum(1 for p, g in zip(preds, golds) if final_answer(g) is not None and final_answer(p) == final_answer(g)) / n
    return out


# --------------------------------------------------------------------------- #
# Model side
# --------------------------------------------------------------------------- #
def load_checkpoint(t2t, model, label, prefix, tag, device):
    """Load combine / router / expert_registry (which holds text_output) for prefix into the model. Raises if any is missing, so a
    later checkpoint can never silently keep the weights of an earlier one."""
    tags = (tag,) if tag else ("best", "latest")
    for comp, module in (("combine", model.combine), ("router", model.router), ("expert_registry", model.expert_registry)):
        path = next((p for p in (t2t.find_weights(f"{prefix}_{comp}", tg) for tg in tags) if p), None)
        if not path:
            raise FileNotFoundError(f"{label}: no {prefix}_{comp} weights ({'/'.join(tags)}) in {t2t.WEIGHTS_DIR}")
        t2t._load_weights_tolerant(module, path, device)
        print(f"[eval] {label}: {comp} <- {os.path.basename(path)}", flush=True)


def free_run_report(t2t, model, expert, rows, codec, device, seed, n_per_source):
    """summarize_free_run for up to n_per_source rows of each source: greedy generation up to the source's target cap. Call with the model in
    eval mode."""
    import torch
    out = {}
    for src in sorted({r["source"] for r in rows}):
        pool = [r for r in rows if r["source"] == src]
        src_rows = t2t.sample_rows(pool, min(n_per_source, len(pool)), seed=seed)
        cap = t2t.target_cap_for(src)
        records = []
        with torch.no_grad():
            for r in src_rows:
                state = t2t.encode_to_state(model, r["input"])
                gen, _ = expert.forward(state, max_length=cap, top_k=1)
                pred = gen[0] if gen else ""
                n_tok = len(codec.sp.encode_as_ids(pred))
                records.append({"pred": pred, "target": r["target"], "capped": n_tok >= cap - 3,
                                "reward": t2t.compute_reward_metric(src, pred, r["target"], r.get("aux", ""))})
        out[src] = summarize_free_run(src, records, t2t.rouge_l_f1, t2t.final_answer, t2t.WORKED_SOLUTION_SOURCES,
                                      t2t.text_escape.unescape, t2t.text_escape.malformed_escapes)
        out[src]["example"] = {"pred": t2t.display_text(records[0]["pred"])[:300], "target": t2t.display_text(records[0]["target"])[:300]}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", required=True, metavar="LABEL=PREFIX[:TAG]")
    p.add_argument("--n-per-source", type=int, default=800, help="validation rows per source and subset (all of them if fewer)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--train-csv", default="",
                   help="the training rows that define 'seen' (default: the run tag's). Several files, separated by commas, count together: a validation row is "
                        "then clean only if NO checkpoint trained on its dataset saw it, which is what a comparison across dataset tags needs "
                        "(for example the validation rows of wide-full with train_wide-full.csv,train_wide.csv)")
    p.add_argument("--val-csv", default="")
    p.add_argument("--no-winner-config", action="store_true", help="do not apply stage0_winner.json (use only if the weights were trained without it)")
    p.add_argument("--out", default="", help="write the results as JSON here")
    p.add_argument("--free-run", type=int, default=0, metavar="N", help="also generate for N clean validation rows per source (0 = off) and report the free-run measures")
    args = p.parse_args(argv)
    specs = [parse_ckpt_spec(s) for s in args.ckpt]

    import torch
    import text_to_text as t2t

    if not args.no_winner_config:
        winner = t2t.apply_stage0_winner()
        print(f"[eval] stage-0 winner config applied: {winner['candidate'] if winner else 'none found'}", flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_paths = split_paths(args.train_csv) or [t2t.TRAIN_CSV]
    train_rows = [r for path in train_paths for r in t2t.load_csv_rows(path)]
    val_rows = t2t.load_csv_rows(args.val_csv or t2t.VAL_CSV)
    parts = split_clean_seen(train_rows, val_rows)
    print(f"[eval] device {device}; {len(train_rows)} train rows" + (f" (from {len(train_paths)} files: {train_paths})" if len(train_paths) > 1 else "")
          + f", {len(val_rows)} val rows", flush=True)
    for src, (clean, seen) in sorted(parts.items()):
        print(f"[eval]   {src}: {len(clean)} clean / {len(seen)} seen validation rows "
              f"({100.0 * len(seen) / max(1, len(clean) + len(seen)):.1f}% of the questions are in the training rows)", flush=True)

    gcfg = t2t.HYPERPARAMS["global"]
    codec = t2t.SpmCodec(max_len=gcfg["max_target_len"])
    first_token = lambda text: int(codec.encode_target(text, "cpu")[0, 1])
    lookups = {}
    for src, (clean, seen) in sorted(parts.items()):
        if seen:
            lookups[src] = lookup_accuracy([r for r in train_rows if r["source"] == src], seen, first_token)
            print(f"[eval]   {src}: lookup rule on the {lookups[src][1]} seen rows: accuracy {lookups[src][0]:.3f}", flush=True)

    model = t2t.build_model(device, gcfg["d_model"], gcfg["half_precision_encoder"], checkpoint_prefix="t2t_EVAL_NO_FILE")
    expert = model.expert_registry.get_expert("text_output")
    results = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_per_source": args.n_per_source,
               "subset_sizes": {s: {"clean": len(c), "seen": len(v)} for s, (c, v) in parts.items()},
               "lookup_accuracy_on_seen": {s: {"accuracy": a, "n": n} for s, (a, n) in lookups.items()}, "checkpoints": {}}
    layer = t2t.text_escape_settings()
    print(f"[eval] text layer for this dataset: {layer or 'off'}", flush=True)
    results["text_layer"] = layer
    for label, prefix, tag in specs:
        load_checkpoint(t2t, model, label, prefix, tag, device)
        trained_with = t2t.read_text_escape_marker(prefix)
        if (trained_with or None) != (layer or None):
            print(f"[eval] NOTE {label}: its weights were trained with the text layer {trained_with or 'off (no marker)'}, but the validation rows use "
                  f"{layer or 'off'}; its scores are for the other character space and are not comparable with a checkpoint trained on this one", flush=True)
        model.eval()
        results["checkpoints"][label] = {"trained_with_text_layer": trained_with}
        for subset, idx in (("clean", 0), ("seen", 1)):
            rows = [r for _, pair in sorted(parts.items()) for r in pair[idx]]
            if not rows:
                continue
            rep = t2t.per_source_report(model, expert, rows, codec, device, seed=args.seed, n_per_source=args.n_per_source)
            results["checkpoints"][label][subset] = rep
            for src, v in sorted(rep.items()):
                print(f"[eval] {label:14s} {subset:5s} {src:14s} n={v['n']:4d} acc={v['acc']:.3f} majority={v['majority']:.3f} "
                      f"margin={v['margin']:+.3f} ce={v['ce']:.3f} state-use gap={v['gap']:.2f}", flush=True)
        if args.free_run > 0:
            clean_rows = [r for _, pair in sorted(parts.items()) for r in pair[0]]
            fr = free_run_report(t2t, model, expert, clean_rows, codec, device, args.seed, args.free_run)
            results["checkpoints"][label]["free_run"] = fr
            for src, v in sorted(fr.items()):
                fa = f" final-answer={v['final_answer_acc']:.3f}" if "final_answer_acc" in v else ""
                print(f"[eval] {label:14s} free-run {src:14s} n={v['n']:4d} reward={v['reward']:.3f} rougeL={v['rouge_l']:.3f}{fa} loops={v['loop_rate']:.3f} "
                      f"capped={v['capped_rate']:.3f} distinct2={v['distinct2']:.3f} unk={v['unk_rate']:.3f} dangling-esc={v['dangling_escape_rate']:.3f} "
                      f"words={v['mean_words']:.1f}", flush=True)
                print(f"[eval]   example pred={v['example']['pred']!r}\n[eval]   example gold={v['example']['target']!r}", flush=True)
    if args.out:
        with open(args.out + ".tmp", "w") as f:
            json.dump(results, f, indent=1)
        os.replace(args.out + ".tmp", args.out)
        print(f"[eval] results written to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
