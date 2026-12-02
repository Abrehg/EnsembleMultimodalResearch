"""
Does the OCR stage read pages? A DocVQA evaluation of the weights ocr_to_text.py wrote (CHANGELOG_ocr_to_text.md Round 9).

Why: the OCR train (job 4913808) logged only a mixed validation loss and a free-run exact-match reward of 0.05 to 0.085, with DocVQA at about 5% on 21 printed samples: not enough
to say whether the model reads the page. This script measures it on held-out questions (the validation split of the stage's own extended dataset: DocVQA's official validation
questions, whose pages are not in the training split; CORD receipts and the rendered passages as secondary sources), with controls that separate "reads the page" from "guesses
from the question":

    real      the question's own page
    blank     a white page (the same model, no information in the image)
    shuffled  the page of ANOTHER question (the image is there but unrelated)

Models (the weights are loaded into one model in turn; the frozen encoders are the stage's):
    cb            the decoder the OCR stage started from (t2t_stage2_wide-bal_cb): its combine, router and decoder before any OCR training
    ocr2t_best    the weights the later stages read (best validation loss, epoch 1)
    ocr2t_latest  the last epoch (epoch 2)

Metrics per row, greedy generation of up to 32 tokens, judged on the plain text (the text layer undone): ANLS (the DocVQA metric: 1 - normalised Levenshtein distance to the closest
gold answer, 0 when the distance is 0.5 or more), normalised exact match (the stage's own reward), and the teacher-forced cross-entropy of the gold answer (the most sensitive: it
moves before the exact match does). 95% bootstrap intervals for DocVQA.

One more thing is measured, because the checkpoints do not carry it: the modality embeddings (`EncoderRegistry.modality_embeddings`, a trainable `randn * 0.02` vector added to every
text and OCR token) are trained but NOT saved by save_checkpoint, so every reload (a resume, an evaluation, the next stage) starts them at a fresh random value. `ocr2t_best / real` is
therefore evaluated with several embedding seeds (and with zeros): a large spread would mean the saved weights depend on parameters that are not saved.

Reading, written BEFORE the results (thresholds mine):
  1. The stage READS PAGES if, on DocVQA, ocr2t_best's real-page ANLS exceeds both its blank-page and its shuffled-page ANLS by at least 0.03 and its real-page cross-entropy is at
     least 0.15 nats below the blank-page one, with the bootstrap interval of the ANLS differences excluding 0.
  2. OCR TRAINING HELPED if ocr2t_best real-page ANLS exceeds cb's real-page ANLS by at least 0.03.
  3. Keep `best` (epoch 1) unless ocr2t_latest's real-page ANLS is higher by more than 0.01.
  4. The unsaved embeddings do not matter if the real-page ANLS spread over the embedding seeds is at most 0.01 (else the checkpoints must save them: a code change).
  Absolute level (for orientation, not a pass mark): ANLS below 0.1 is not reading, 0.1 to 0.3 weak, above 0.3 working; strong document models reach 0.8 to 0.9.

Environment: the same as the OCR command that made the weights (OCR2T_INIT_PREFIX=t2t_stage2_wide-bal_cb, OCR2T_REPLAY_TAG=wide-bal, OCR2T_DOCVQA_TRAIN=1, OCR2T_CORD=1,
OCR2T_RENDERED=2000), so that the stage-0 decoder configuration is applied and the validation folder resolves; or --val-dir. Run on one GPU: eval_ocr_docvqa.sh.
"""
import argparse
import json
import os
import random
import re
import string
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

THRESHOLDS = {"anls_margin": 0.03, "ce_margin": 0.15, "best_vs_latest": 0.01, "embedding_spread": 0.01, "anls_threshold": 0.5}


# =========================================================================== #
# Metrics (pure Python; tested in test_eval_ocr_docvqa.py)
# =========================================================================== #
def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(prediction, golds, threshold=THRESHOLDS["anls_threshold"]):
    """The DocVQA score of one answer: the best of 1 - NL over the gold answers, NL = Levenshtein / the longer length (case-insensitive, surrounding blanks stripped),
    counted only when NL < threshold."""
    p, best = str(prediction).strip().lower(), 0.0
    for g in golds:
        g = str(g).strip().lower()
        if not g and not p:
            return 1.0
        longest = max(len(p), len(g))
        if longest == 0:
            continue
        nl = levenshtein(p, g) / longest
        if nl < threshold:
            best = max(best, 1.0 - nl)
    return best


_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text):
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(_ARTICLES.sub(" ", text).split())


def exact_match(prediction, golds):
    p = normalize_answer(prediction)
    return 1.0 if any(p == normalize_answer(g) for g in golds if str(g).strip()) else 0.0


def answer_kind(golds):
    """'numeric' when more than half of the first gold answer's characters are digits (an amount, a number, an id), else 'text' (a date written with a month is text)."""
    g = str(golds[0]) if golds else ""
    digits = sum(c.isdigit() for c in g)
    return "numeric" if g and digits > 0.5 * len([c for c in g if not c.isspace()]) else "text"


def bootstrap_ci(values, n_boot=1000, seed=0, alpha=0.05):
    """(mean, low, high) of the mean of `values` by bootstrap resampling."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(values) / n, means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1]


def paired_difference_ci(a, b, n_boot=1000, seed=0, alpha=0.05):
    """(mean difference a - b, low, high) of two lists scored on the same rows, resampling the rows."""
    assert len(a) == len(b)
    return bootstrap_ci([x - y for x, y in zip(a, b)], n_boot, seed, alpha)


def shuffled_partners(docs, seed=0):
    """For every row the index of another row whose page is different (docs[i] != docs[partner[i]]); None for a row when every row has the same page."""
    rng = random.Random(seed)
    idx = list(range(len(docs)))
    out = []
    for i in idx:
        for _ in range(50):
            j = rng.randrange(len(docs))
            if docs[j] != docs[i]:
                out.append(j)
                break
        else:
            cands = [j for j in idx if docs[j] != docs[i]]
            out.append(rng.choice(cands) if cands else None)
    return out


def select_rows(rows, n_docvqa, n_other, seed):
    """A seeded sample of the validation rows: n_docvqa questions of `docvqa`, n_other of each other source (all of a smaller source)."""
    rng = random.Random(seed)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["source"], []).append(i)
    picked = []
    for source in sorted(by):
        ids = list(by[source])
        n = n_docvqa if source == "docvqa" else n_other
        rng.shuffle(ids)
        picked += ids[:n]
    return sorted(picked)


def summarise(records):
    """{'n', 'em', 'anls', 'ce'} of a list of per-row records (dicts with em, anls, ce)."""
    n = len(records)
    if not n:
        return {"n": 0, "em": float("nan"), "anls": float("nan"), "ce": float("nan")}
    return {"n": n, "em": sum(r["em"] for r in records) / n, "anls": sum(r["anls"] for r in records) / n, "ce": sum(r["ce"] for r in records) / n}


def verdicts(results):
    """The four readings written in the module docstring, from results[(model, condition)] = list of DocVQA records (same rows, same order)."""
    def col(model, cond, key):
        return [r[key] for r in results.get((model, cond), [])]
    out = {}
    best_real = col("ocr2t_best", "real", "anls")
    if best_real and col("ocr2t_best", "blank", "anls") and col("ocr2t_best", "shuffled", "anls"):
        d_blank = paired_difference_ci(best_real, col("ocr2t_best", "blank", "anls"))
        d_shuf = paired_difference_ci(best_real, col("ocr2t_best", "shuffled", "anls"))
        ce_gap = sum(col("ocr2t_best", "blank", "ce")) / len(best_real) - sum(col("ocr2t_best", "real", "ce")) / len(best_real)
        out["reads_pages"] = {"pass": d_blank[1] > 0 and d_shuf[1] > 0 and d_blank[0] >= THRESHOLDS["anls_margin"] and d_shuf[0] >= THRESHOLDS["anls_margin"] and ce_gap >= THRESHOLDS["ce_margin"],
                              "anls_real_minus_blank": d_blank, "anls_real_minus_shuffled": d_shuf, "ce_blank_minus_real": ce_gap}
    if best_real and col("cb", "real", "anls"):
        d = paired_difference_ci(best_real, col("cb", "real", "anls"))
        out["ocr_training_helped"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["anls_margin"], "anls_best_minus_cb": d}
    if best_real and col("ocr2t_latest", "real", "anls"):
        d = sum(col("ocr2t_latest", "real", "anls")) / len(best_real) - sum(best_real) / len(best_real)
        out["keep_best"] = {"pass": d <= THRESHOLDS["best_vs_latest"], "anls_latest_minus_best": d}
    seeds = [v for (m, c), v in results.items() if m == "ocr2t_best" and c.startswith("real_embed")]
    if best_real and seeds:
        means = [sum(r["anls"] for r in v) / len(v) for v in seeds] + [sum(best_real) / len(best_real)]
        out["embeddings_do_not_matter"] = {"pass": max(means) - min(means) <= THRESHOLDS["embedding_spread"], "anls_by_seed": means, "spread": max(means) - min(means)}
    return out


# =========================================================================== #
# The evaluation (needs torch and the stage's modules)
# =========================================================================== #
def load_val_rows(val_dir):
    """The validation rows of the OCR stage's extended dataset with the pages as compressed bytes, in plain text."""
    from datasets import Image, load_from_disk
    ds = load_from_disk(val_dir).cast_column("image", Image(decode=False))
    return [dict(r) for r in ds]


def reinit_modality_embeddings(model, seed):
    """Fresh modality embeddings (seed None: zeros), the way a reload initialises them (the training run's own values were never saved)."""
    import torch
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    for name, p in model.encoder_registry.modality_embeddings.items():
        with torch.no_grad():
            p.copy_(torch.zeros_like(p) if seed is None else (torch.randn(p.shape, generator=gen) * 0.02).to(p.device))


def load_weights_into(ocr, model, prefix, tag, device):
    """combine, router and expert registry (which holds the text_output decoder) of `<prefix>_<component>` (tag best / latest) into the model; returns the file names."""
    names = []
    for module, comp in ((model.combine, "combine"), (model.router, "router"), (model.expert_registry, "expert_registry")):
        path = ocr.find_weights(f"{prefix}_{comp}", tag)
        if not path:
            raise FileNotFoundError(f"no {prefix}_{comp}_{tag}_epoch_*.pt in {ocr.WEIGHTS_DIR}")
        ocr._load_tolerant(module, path, device)
        names.append(os.path.basename(path))
    return names


def write_stage_gate(args, ocr, verdicts_, summary):
    """The acceptance record of the OCR stage: 'ocr_stage' passes only when the model READS PAGES (the first reading) and the OCR training helped over its start. It judges the three
    weight files the later stages load from this run (best combine, router, expert registry). Not written when the run did not include ocr2t_best with all three controls, or
    with --no-gate. Nothing in the project changes except Logs/gates/ocr_stage.json."""
    import stage_gates
    if args.no_gate or "reads_pages" not in verdicts_:
        return None
    files = [ocr.find_weights(f"{args.stage_prefix}_{c}", "best") for c in ("combine", "router", "expert_registry")]
    if not all(files):
        return None
    passed = bool(verdicts_["reads_pages"]["pass"]) and bool(verdicts_.get("ocr_training_helped", {}).get("pass", True))
    metrics = {"verdicts": {k: {a: b for a, b in v.items()} for k, v in verdicts_.items()}, "docvqa": {k: summary[k] for k in ("ocr2t_best/real", "ocr2t_best/blank", "ocr2t_best/shuffled") if k in summary},
               "n_docvqa": args.n_docvqa, "stage_prefix": args.stage_prefix}
    path = stage_gates.write_record("ocr_stage", passed, metrics, THRESHOLDS, files, notes="eval_ocr_docvqa.py: reads_pages and ocr_training_helped")
    print(f"[eval] gate 'ocr_stage' {'PASSED' if passed else 'FAILED'} -> {path}")
    return {"passed": passed, "path": path}


def run(args):
    import torch
    import torch.nn.functional as F
    import text_escape
    import ocr_to_text as ocr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_dir = args.val_dir or (ocr.VAL_DIR if ocr.EXT_MODE else None)
    if not val_dir or not os.path.isdir(val_dir):
        raise SystemExit("no validation folder: set the OCR2T_* variables of the OCR command (OCR2T_DOCVQA_TRAIN=1 ...) or pass --val-dir")
    rows_all = load_val_rows(val_dir)
    picked = select_rows(rows_all, args.n_docvqa, args.n_other, args.seed)
    rows = [rows_all[i] for i in picked]
    del rows_all
    print(f"[eval] {len(rows)} validation rows from {val_dir}: " + ", ".join(f"{s} {sum(r['source'] == s for r in rows)}" for s in sorted({r['source'] for r in rows})), flush=True)
    docs = [(r["source"], r.get("doc") or str(i)) for i, r in enumerate(rows)]
    partners = shuffled_partners(docs, args.seed)

    d_model = args.d_model or ocr.HYPERPARAMS["global"]["d_model"]
    size = ocr.HYPERPARAMS["global"]["image_size"]
    half = ocr.HYPERPARAMS["global"]["half_precision_encoder"]
    model = ocr.build_model(device, d_model, half)
    model.eval()
    expert = model.expert_registry.get_expert("text_output")
    codec = ocr.SpmCodec(max_len=ocr.HYPERPARAMS["global"]["max_target_len"])
    max_len = ocr.HYPERPARAMS["global"]["max_target_len"]

    blank = torch.ones(1, 3, size, size)

    def page(i, condition):
        if condition == "blank":
            return blank.to(device)
        j = partners[i] if condition == "shuffled" else i
        return ocr._load_doc_image_tensor(rows[i if j is None else j]["image"], size).to(device)

    loaded = {}                                       # (prefix, tag) of the weights in the model now: consecutive passes of one model do not reload them (about 1.2 GB each)

    def evaluate(prefix, tag, condition, embed_seed, label):
        if loaded.get("key") != (prefix, tag):
            loaded["names"] = load_weights_into(ocr, model, prefix, tag, device)
            loaded["key"] = (prefix, tag)
        names = loaded["names"]
        reinit_modality_embeddings(model, embed_seed)
        layer = text_escape.read_marker(ocr.WEIGHTS_DIR, prefix)
        records, started = [], time.time()
        for i, r in enumerate(rows):
            question = text_escape.convert(r["input"], None, layer)
            golds_plain = [a for a in [r["target"]] + (r.get("aux") or "").split("|") if a]
            with torch.no_grad():
                state = ocr.encode_to_state(model, page(i, condition), question)
                gen, _ = expert.forward(state, max_length=max_len, top_k=1)
                pred = text_escape.unescape(gen[0] if gen else "") if layer else (gen[0] if gen else "")
                tgt = codec.encode_target(text_escape.convert(r["target"], None, layer), device)
                logits, _ = ocr.teacher_forced_forward(expert, state, tgt[:, :-1])
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=ocr.PAD_ID).item()
            records.append({"i": i, "source": r["source"], "pred": pred, "target": r["target"], "em": exact_match(pred, golds_plain), "anls": anls(pred, golds_plain),
                            "ce": ce, "kind": answer_kind(golds_plain)})
        s = summarise([x for x in records if x["source"] == "docvqa"])
        print(f"[eval] {label:34s} ({', '.join(names[:1])}...) DocVQA n={s['n']} ANLS={s['anls']:.3f} EM={s['em']:.3f} CE={s['ce']:.3f}  ({(time.time() - started) / 60:.1f} min)", flush=True)
        return records

    plan = [("cb", "t2t_stage2_wide-bal_cb", "best", "real", args.embed_seed), ("cb", "t2t_stage2_wide-bal_cb", "best", "blank", args.embed_seed),
            ("ocr2t_best", args.stage_prefix, "best", "real", args.embed_seed), ("ocr2t_best", args.stage_prefix, "best", "blank", args.embed_seed),
            ("ocr2t_best", args.stage_prefix, "best", "shuffled", args.embed_seed)]
    for seed in args.extra_embed_seeds:
        plan.append(("ocr2t_best", args.stage_prefix, "best", f"real_embed{'zero' if seed is None else seed}", seed))
    plan.append(("ocr2t_latest", args.stage_prefix, "latest", "real", args.embed_seed))        # last, so that the weights of each model are loaded once (3 loads in all)
    all_records = {}
    for model_name, prefix, tag, cond, seed in plan:
        if model_name not in args.models:
            continue
        run_cond = "real" if cond.startswith("real_embed") else cond
        all_records[(model_name, cond)] = evaluate(prefix, tag, run_cond, seed, f"{model_name} / {cond}")

    results_docvqa = {k: [x for x in v if x["source"] == "docvqa"] for k, v in all_records.items()}
    out = {"args": vars(args), "thresholds": THRESHOLDS, "n_rows": len(rows), "summary": {}, "docvqa_ci": {}, "by_source": {}, "by_kind": {}, "samples": {}}
    for (m, c), recs in all_records.items():
        key = f"{m}/{c}"
        out["summary"][key] = summarise([x for x in recs if x["source"] == "docvqa"])
        out["docvqa_ci"][key] = {"anls": bootstrap_ci([x["anls"] for x in recs if x["source"] == "docvqa"]), "em": bootstrap_ci([x["em"] for x in recs if x["source"] == "docvqa"])}
        out["by_source"][key] = {s: summarise([x for x in recs if x["source"] == s]) for s in sorted({x["source"] for x in recs})}
        out["by_kind"][key] = {k: summarise([x for x in recs if x["source"] == "docvqa" and x["kind"] == k]) for k in ("numeric", "text")}
        out["samples"][key] = [{k: x[k] for k in ("source", "pred", "target", "anls")} for x in recs if x["source"] == "docvqa"][:40]
    out["verdicts"] = verdicts(results_docvqa)
    out["gate"] = write_stage_gate(args, ocr, out["verdicts"], out["summary"])

    print("\n=== DocVQA (held-out validation questions) ===")
    print(f"{'model / page':34s} {'n':>5s} {'ANLS':>7s} {'95% CI':>15s} {'EM':>7s} {'CE':>7s}")
    for key, s in out["summary"].items():
        ci = out["docvqa_ci"][key]["anls"]
        print(f"{key:34s} {s['n']:5d} {s['anls']:7.3f} [{ci[1]:5.3f},{ci[2]:5.3f}] {s['em']:7.3f} {s['ce']:7.3f}")
    print("\n=== other sources, ocr2t_best: real / blank page (exact match) ===")
    for s in sorted({x["source"] for recs in all_records.values() for x in recs} - {"docvqa"}):
        r, b = out["by_source"].get("ocr2t_best/real", {}).get(s), out["by_source"].get("ocr2t_best/blank", {}).get(s)
        if r and b:
            print(f"  {s:24s} n={r['n']:4d} real EM={r['em']:.3f} ANLS={r['anls']:.3f} CE={r['ce']:.3f} | blank EM={b['em']:.3f} ANLS={b['anls']:.3f} CE={b['ce']:.3f}")
    print("\n=== DocVQA by answer kind, ocr2t_best / real ===")
    for k, s in out["by_kind"].get("ocr2t_best/real", {}).items():
        print(f"  {k:8s} n={s['n']:4d} ANLS={s['anls']:.3f} EM={s['em']:.3f}")
    print("\n=== readings (thresholds written before the results; see the docstring) ===")
    for k, v in out["verdicts"].items():
        print(f"  {k:28s} {'PASS' if v['pass'] else 'FAIL'}   {json.dumps({a: b for a, b in v.items() if a != 'pass'}, default=lambda x: round(x, 4))}")
    print("\n=== samples, ocr2t_best / real (DocVQA) ===")
    for x in out["samples"].get("ocr2t_best/real", [])[:14]:
        print(f"  ANLS={x['anls']:.2f}  pred={x['pred']!r:40.40}  target={x['target']!r}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2, default=lambda x: float(x) if isinstance(x, (int, float)) else str(x))
        print(f"\n[eval] results -> {args.out}")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DocVQA evaluation of the OCR stage's weights (see the module docstring).")
    p.add_argument("--n-docvqa", type=int, default=1000, help="DocVQA validation questions to evaluate (a seeded sample)")
    p.add_argument("--n-other", type=int, default=100, help="questions of each other source (cord, the rendered passages)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-dir", default=None, help="the validation folder of the OCR stage's extended dataset (default: from the OCR2T_* variables)")
    p.add_argument("--models", default="cb,ocr2t_best,ocr2t_latest", help="comma list of cb, ocr2t_best, ocr2t_latest")
    p.add_argument("--embed-seed", type=int, default=0, help="seed of the modality embeddings of the main runs")
    p.add_argument("--stage-prefix", default=os.environ.get("OCR2T_STAGE_PREFIX") or "ocr2t", help="the weight prefix of the OCR run to judge (ocr2t = the first run; the new one uses OCR2T_STAGE_PREFIX)")
    p.add_argument("--no-gate", action="store_true", help="do not write the 'ocr_stage' gate record")
    p.add_argument("--extra-embed-seeds", default="1,2,zero", help="further embedding seeds for ocr2t_best / real ('zero' = zeros); '' for none")
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    p.add_argument("--out", default=os.path.join(ROOT, "Logs", "results", "eval_ocr_docvqa.json"))
    args = p.parse_args(argv)
    args.models = [m for m in args.models.split(",") if m]
    bad = [m for m in args.models if m not in ("cb", "ocr2t_best", "ocr2t_latest")]
    if bad:
        p.error(f"unknown model(s) {bad}")
    args.extra_embed_seeds = [None if s.strip() == "zero" else int(s) for s in args.extra_embed_seeds.split(",") if s.strip()]
    return args


def main(argv=None):
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
