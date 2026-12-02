"""
Is the looping of the text decoder caused by a state that does not carry the question, or by the decoder? (CHANGELOG_diagnose_decoder.md, Round 1;
plan of 2026-10-27.) Read-only: no training, no weights written, no change of the decoder module.

The clean evaluation of the wide stage 2 showed decoders that write input-related, target-length text which loops ("years years years old old
old"). Three explanations compete: the state (frozen text encoder -> combine -> pool -> router) is too coarse for the decoder to know what to write
beyond the first tokens (H1/H5); the state is informative but greedy free-run decoding drifts into repetition (H2); the decoder cannot use a good
state beyond the start (H3). The tests below make different predictions under the three (the decision table is in the plan):

  T1  state trace         within / across-source cosine and effective rank of the pooled vectors at four points of encode_to_state
  T2  position use        teacher-forced CE per target position with the true state, a state of another row of the same source, and a state of
                          another source; the gap that remains after the first tokens says how long the decoder keeps using the state; also the
                          gap on target tokens that copy a number of the question
  T3  retrieval           rank of a row's own target among the other targets of its source by CE given its state (chance 1/n)
  T4  continuation        greedy continuation from BOS, from the gold prefix of 8 and of 24 tokens, with the true and a shuffled state, with and
                          without a no-repeat-4-gram constraint (kept in this script, not in the decoder): loop rate, distinct-2, how much of the
                          text comes from the question
  T6  information         ridge readout from each stage's pooled output (mean and max over positions) to the digit pieces of the question and to the
                          frequent tokens of the target; R-precision against the frequency prior, by input length. A positive result proves the
                          information is there at that stage; a negative one only bounds a linear readout (the decoder attends the whole set)

  T2T_RUN_TAG=wide T2T_DECODER_LAYERS=1 python tools/diagnose_decoder.py --ckpt w1=t2t_stage2_wide_w1:best --out diagnose_decoder_w1.json
Use the same T2T_RUN_TAG / T2T_DECODER_LAYERS / T2T_DECODER_TOKEN_MEMORY the checkpoint was trained with. --ckpt LABEL=init uses random weights.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "models"))
sys.path.insert(0, os.path.join(HERE, "training_scripts"))        # text_to_text.py lives there since 2026-11-03

BUCKETS = [(0, 1), (1, 4), (4, 16), (16, 64), (64, 10 ** 9)]
BUCKET_NAMES = ["0", "1-3", "4-15", "16-63", "64+"]
LONG_SOURCES = {"gsm8k", "orca_math", "math_l1_3", "dolly_ctx", "xsum", "ecqa", "asqa", "cnn_dailymail",
                "dolly_open", "oasst1", "ultrachat"}                    # Round 44: the long-target sources of the balanced mix (wide-bal)
# The default list names every source of any wide dataset; the ones the dataset of the run does not have are left out (the license-clean tag wide-clean has
# qasc and cnn_dailymail in place of sciq and xsum, Round 39). An explicit --sources is used exactly as given.
DEFAULT_SOURCES = ["gsm8k", "orca_math", "math_l1_3", "dolly_ctx", "xsum", "cnn_dailymail", "ecqa", "arc", "sciq", "qasc", "asqa", "nq_open", "logi_glue",
                   "deepmind_math",
                   "dolly_open", "oasst1", "ultrachat", "quartz", "squad_v2", "hotpot_qa", "ruletaker", "strategyqa"]        # Round 44 (wide-bal)
LENGTH_BUCKETS = [("<64", 0, 64), ("64-128", 64, 128), (">128", 128, 10 ** 9)]
STAGES = ["frozen_encoder", "combine_encoder", "combine_pool", "router_state"]


# --------------------------------------------------------------------------- #
# Pure helpers (no model): unit-tested in test_diagnose_decoder.py
# --------------------------------------------------------------------------- #
def bucket_of(t):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= t < hi:
            return i
    raise ValueError(t)


def effective_rank(x):
    """Participation ratio of the covariance spectrum of the rows of x [N, D]: 1 for a rank-one cloud, close to min(N-1, D) for an isotropic one."""
    x = x.float() - x.float().mean(0, keepdim=True)
    s2 = torch.linalg.svdvals(x) ** 2
    total = s2.sum()
    return float(total ** 2 / (s2 ** 2).sum()) if total > 0 else 0.0


def mean_pairwise_cosine(x):
    n = x.size(0)
    if n < 2:
        return float("nan")
    z = F.normalize(x.float(), dim=-1)
    sim = z @ z.t()
    return float((sim.sum() - sim.diagonal().sum()) / (n * (n - 1)))


def blocked_tokens(ids, n):
    """Tokens that would complete an n-gram already present in ids (n >= 2): the standard no-repeat-ngram rule."""
    if n < 2 or len(ids) < n - 1:
        return set()
    tail = tuple(ids[-(n - 1):])
    return {ids[i + n - 1] for i in range(len(ids) - n + 1) if tuple(ids[i:i + n - 1]) == tail}


def greedy_continue(step_fn, start_ids, max_new, eos_id, no_repeat_ngram=0):
    """Greedy decoding from start_ids (BOS plus an optional gold prefix). step_fn(ids) -> a 1-D tensor of next-token logits. Stops after EOS.
    Returns the new ids (EOS included when produced)."""
    ids, new = list(start_ids), []
    for _ in range(max_new):
        logits = step_fn(ids).float().clone()
        for t in blocked_tokens(ids, no_repeat_ngram):
            logits[t] = float("-inf")
        nxt = int(logits.argmax())
        ids.append(nxt)
        new.append(nxt)
        if nxt == eos_id:
            break
    return new


def words(text, min_len=1):
    return [w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split() if len(w) >= min_len]


def question_word_overlap(text, question, min_len=4):
    """Share of the distinct words (at least min_len letters) of `text` that occur in `question`; nan when the text has none."""
    gen = set(words(text, min_len))
    if not gen:
        return float("nan")
    return len(gen & set(words(question))) / len(gen)


def nanmean(values):
    vals = [v for v in values if v == v]
    return sum(vals) / len(vals) if vals else float("nan")


def r_precision(scores, labels):
    """Per row: of the P positive labels, the share found among the top-P scores; rows without a positive are skipped. scores, labels [N, V]."""
    out = []
    for s, y in zip(scores, labels):
        p = int(y.sum())
        if p == 0:
            continue
        top = s.topk(p).indices
        out.append(float(y[top].float().sum() / p))
    return out


def ridge_predict(xtr, ytr, xte, lam_rel=0.1):
    """Dual ridge regression of ytr [N, V] on standardized xtr [N, D]; predictions for xte. lam = lam_rel x the mean diagonal of the Gram matrix."""
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    a, b = (xtr - mu) / sd, (xte - mu) / sd
    gram = a @ a.t()
    lam = lam_rel * gram.diagonal().mean()
    y_mean = ytr.mean(0, keepdim=True)
    alpha = torch.linalg.solve(gram + lam * torch.eye(gram.size(0), dtype=gram.dtype), ytr - y_mean)
    return (b @ a.t()) @ alpha + y_mean


def top_tokens(token_lists, k, skip_top=0, allowed=None):
    """The k most frequent token ids over the lists (each list counted once per row), after dropping the skip_top most frequent."""
    counts = {}
    for ids in token_lists:
        for t in set(ids):
            if allowed is None or t in allowed:
                counts[t] = counts.get(t, 0) + 1
    ranked = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ranked[skip_top:skip_top + k]


def presence_matrix(token_lists, vocab):
    index = {t: i for i, t in enumerate(vocab)}
    y = torch.zeros(len(token_lists), len(vocab))
    for r, ids in enumerate(token_lists):
        for t in set(ids):
            if t in index:
                y[r, index[t]] = 1.0
    return y


def length_bucket(n_tokens):
    for name, lo, hi in LENGTH_BUCKETS:
        if lo <= n_tokens < hi:
            return name
    return LENGTH_BUCKETS[-1][0]


def reservoir_rows(path, sources, n_per_source, seed):
    """n_per_source rows of each source from a (large) CSV, streamed, chosen with a seeded reservoir."""
    csv.field_size_limit(10 ** 9)
    rng = random.Random(seed)
    kept = {s: [] for s in sources}
    seen = {s: 0 for s in sources}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["source"]
            if s not in kept:
                continue
            seen[s] += 1
            if len(kept[s]) < n_per_source:
                kept[s].append(row)
            else:
                j = rng.randrange(seen[s])
                if j < n_per_source:
                    kept[s][j] = row
    return kept


# --------------------------------------------------------------------------- #
# Model-facing helpers
# --------------------------------------------------------------------------- #
def expand_state(state, n):
    """The state repeated n times along the batch axis, keeping the token memory attribute (T2T_DECODER_TOKEN_MEMORY)."""
    out = state.expand(n, -1, -1)
    memory = getattr(state, "token_memory", None)
    if memory is not None:
        out.token_memory = memory.expand(n, -1, -1)
    return out


def pad_batch(id_lists, pad_id):
    width = max(len(i) for i in id_lists)
    return torch.tensor([i + [pad_id] * (width - len(i)) for i in id_lists], dtype=torch.long)


def per_position(t2t, expert, state, ids):
    """ids [1, T] (BOS ... EOS). Returns (nll [T-1], top1 correct [T-1]) of every target position under teacher forcing."""
    tgt_in, tgt_out = ids[:, :-1], ids[:, 1:]
    logits, _ = t2t.teacher_forced_forward(expert, state, tgt_in)
    logp = F.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(2, tgt_out.unsqueeze(-1)).squeeze(-1)[0]
    return nll, (logits.argmax(-1) == tgt_out)[0]


def candidate_scores(t2t, expert, state, cand_ids, pad_id, chunk=8):
    """Mean teacher-forced NLL per target token of every candidate (a list of id lists, BOS ... EOS) given one state."""
    scores = []
    device = next(expert.parameters()).device
    for i in range(0, len(cand_ids), chunk):
        part = cand_ids[i:i + chunk]
        batch = pad_batch(part, pad_id).to(device)
        tgt_in, tgt_out = batch[:, :-1], batch[:, 1:]
        logits, _ = t2t.teacher_forced_forward(expert, expand_state(state, len(part)), tgt_in)
        nll = -F.log_softmax(logits.float(), dim=-1).gather(2, tgt_out.unsqueeze(-1)).squeeze(-1)
        mask = (tgt_out != pad_id).float()
        scores.extend(((nll * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist())
    return scores


def encode_all(t2t, model, text):
    """One pass of the encoder side: the state for the decoder (with .token_memory when that variant is on) and the pooled vectors of the four
    stages (mean and max over positions, concatenated)."""
    with torch.no_grad():
        encodings = model.encode(text, "text")
        frozen = torch.cat(encodings, dim=1)
        combined, _, _, memory = model.combine(encodings, return_memory=True)
        _, state = model.router(combined)
        if t2t.TOKEN_MEMORY:
            state.token_memory = memory
    pool = lambda x: torch.cat([x.float().mean(1), x.float().amax(1)], dim=-1)[0].cpu()
    return state, dict(zip(STAGES, [pool(frozen), pool(memory), pool(combined), pool(state)]))


def make_step_fn(t2t, expert, state):
    device = next(expert.parameters()).device

    def step(ids):
        logits, _ = t2t.teacher_forced_forward(expert, state, torch.tensor([ids], device=device))
        return logits[0, -1]
    return step


# --------------------------------------------------------------------------- #
# The tests
# --------------------------------------------------------------------------- #
def run_state_trace(rows, features):
    """T1: per stage, within / across-source cosine (the stage-1 collapse diagnostic), mean cosine over all pairs and the effective rank."""
    import text_to_text as t2t

    sources = [r["source"] for r in rows]
    out = {}
    for stage in STAGES:
        x = torch.stack([f[stage] for f in features])
        d = x.size(1) // 2
        mean_part = x[:, :d]                                   # the mean-pooled half, the quantity of the original diagnostic
        sim = t2t._pairwise_state_similarity(list(mean_part), sources)
        out[stage] = {"within_source": sim["within_source"], "across_source": sim["across_source"], "all_pairs": mean_pairwise_cosine(mean_part),
                      "effective_rank": effective_rank(mean_part)}
    return out


def summarize_position_use(acc):
    """{source: {bucket: {...means, gaps}}} and the pooled 'long' / 'short' groups."""
    def means(cell):
        n = max(cell["n"], 1)
        return {"n": cell["n"], "ce_true": cell["true"] / n, "ce_same": cell["same"] / n, "ce_other": cell["other"] / n,
                "gap_same": (cell["same"] - cell["true"]) / n, "gap_other": (cell["other"] - cell["true"]) / n, "top1": cell["top1"] / n}

    out, groups = {}, {"long": {}, "short": {}}
    for key, cell in acc.items():
        if key == "_digit_pieces":
            continue
        s, b = key
        label = BUCKET_NAMES[b] if isinstance(b, int) else b
        out.setdefault(s, {})[label] = means(cell)
        g = groups["long" if s in LONG_SOURCES else "short"].setdefault(label, {"n": 0, "true": 0.0, "same": 0.0, "other": 0.0, "top1": 0.0})
        for k in g:
            g[k] += cell[k]
    out["_groups"] = {name: {label: means(c) for label, c in cells.items()} for name, cells in groups.items()}
    return out


def run_retrieval(t2t, expert, rows, states, id_lists, pad_id):
    """T3: rank of the row's own target among the targets of the other rows of its source, by CE given the row's state."""
    by_source = {}
    for i, r in enumerate(rows):
        by_source.setdefault(r["source"], []).append(i)
    out = {}
    for s, idx in by_source.items():
        ranks = []
        cands = [id_lists[i] for i in idx]
        for pos, i in enumerate(idx):
            with torch.no_grad():
                scores = candidate_scores(t2t, expert, states[i], cands, pad_id)
            own = scores[pos]
            ranks.append(1 + sum(1 for k, v in enumerate(scores) if k != pos and v < own))
        n = len(idx)
        out[s] = {"n": n, "candidates": n, "top1": sum(r == 1 for r in ranks) / n, "top5": sum(r <= 5 for r in ranks) / n,
                  "mrr": sum(1.0 / r for r in ranks) / n, "chance_top1": 1.0 / n, "chance_top5": min(1.0, 5.0 / n)}
    return out


def decode_text(t2t, codec, ids):
    body = [t for t in ids if t not in (0, 2, 3)]           # PAD, BOS, EOS; an unknown token (1) stays so it shows as the glyph
    return t2t.display_text(codec.sp.decode_ids(body))


def run_continuation(t2t, expert, codec, rows, states, id_lists, max_new, eos_id, bos_id, gen_idx, prefix_lengths=(0, 8, 24)):
    """T4: greedy continuations under the combinations of prefix, state and constraint."""
    import eval_clean_val as E

    by_source = {}
    for i, r in enumerate(rows):
        by_source.setdefault(r["source"], []).append(i)
    conditions = [(pl, st, nr) for pl in prefix_lengths for st in ("true", "shuffled") for nr in (0, 4)]
    records = {c: [] for c in conditions}
    examples = {}
    for i in gen_idx:
        s = rows[i]["source"]
        idx = by_source[s]
        same = idx[(idx.index(i) + 1) % len(idx)] if len(idx) > 1 else i
        gold = id_lists[i][1:-1]
        for (pl, st, nr) in conditions:
            state = states[i] if st == "true" else states[same]
            step = make_step_fn(t2t, expert, state)
            prefix = gold[:pl]
            with torch.no_grad():
                new = greedy_continue(step, [bos_id] + prefix, max_new, eos_id, no_repeat_ngram=nr)
            text = decode_text(t2t, codec, prefix + new)
            records[(pl, st, nr)].append({"source": s, "text": text, "cont": decode_text(t2t, codec, new), "question": rows[i]["input"],
                                          "eos": bool(new and new[-1] == eos_id), "n_new": len(new)})
            if len(examples.setdefault(s, {})) < 6 * 2 and i == [j for j in gen_idx if rows[j]["source"] == s][0]:
                examples[s][f"prefix{pl}|{st}|norepeat{nr}"] = text[:300]
    summary = {}
    for cond, recs in records.items():
        for group, members in (("long", [r for r in recs if r["source"] in LONG_SOURCES]), ("short", [r for r in recs if r["source"] not in LONG_SOURCES])):
            if not members:
                continue
            texts = [m["cont"] for m in members]               # the continuation only: a gold prefix must not hide or fake a loop
            summary[f"prefix{cond[0]}|{cond[1]}|norepeat{cond[2]}|{group}"] = {
                "n": len(members),
                "loop_rate": sum(1 for t in texts if E.has_repeated_ngram(t)) / len(members),
                "distinct2": E.distinct_n(texts, 2),
                "eos_rate": sum(m["eos"] for m in members) / len(members),
                "mean_new_tokens": sum(m["n_new"] for m in members) / len(members),
                "question_overlap": nanmean([question_word_overlap(m["cont"], m["question"]) for m in members])}
    return {"summary": summary, "examples": examples}


def check_manual_decoding(t2t, expert, codec, states, bos_id, eos_id, n_rows=2, n_tokens=12):
    """The manual greedy loop must produce what expert.forward(top_k=1) produces (the free-run of the evaluations)."""
    ok = True
    for state in states[:n_rows]:
        with torch.no_grad():
            text, _ = expert.forward(state, max_length=n_tokens, top_k=1)
            new = greedy_continue(make_step_fn(t2t, expert, state), [bos_id], n_tokens, eos_id)
        mine = expert.tokenizer.detokenize(torch.tensor([[bos_id] + new]), strip_special=False)
        ok = ok and (mine[0] == text[0])
    return ok


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def token_memory_gate(expert):
    """The learned ReZero gate of the decoder's token-memory block (it starts at 0, so the block does nothing until the gate has moved), or None when
    the decoder has no such block. A gate that is still near 0 after training means the exact input tokens were never used."""
    attn = getattr(expert, "token_memory_attn", None)
    gate = getattr(attn, "gate", None)
    return None if gate is None else float(gate.detach().float().reshape(-1)[0].item())


def print_report(res):
    print("\n===== T1 state trace (mean-pooled; within / across-source cosine, all-pairs cosine, effective rank) =====")
    for stage, v in res["t1"].items():
        print(f"  {stage:16s} within {v['within_source']:+.3f} across {v['across_source']:+.3f} all pairs {v['all_pairs']:+.3f} rank {v['effective_rank']:.1f}")
    if "t2" in res:
        print("\n===== T2 CE gap when the state is replaced (positive = the true state helps), per position bucket =====")
        for group in ("long", "short"):
            print(f"  [{group}-target sources]  bucket: n | CE true | gap same-source | gap other-source | top-1")
            for b in BUCKET_NAMES + ["copy"]:
                c = res["t2"]["_groups"][group].get(b)
                if c:
                    print(f"    {b:6s} {c['n']:6d} | {c['ce_true']:6.2f} | {c['gap_same']:+6.2f} | {c['gap_other']:+6.2f} | {c['top1']:.3f}")
    if "t3" in res:
        print("\n===== T3 retrieval of the own target among the other targets of the source (top-1 / top-5 / chance) =====")
        for s, v in sorted(res["t3"].items()):
            print(f"  {s:14s} n={v['n']:3d} top-1 {v['top1']:.3f} top-5 {v['top5']:.3f}   chance {v['chance_top1']:.3f} / {v['chance_top5']:.3f}")
    if "t4" in res:
        print(f"\n===== T4 continuation (manual loop equals expert.forward: {res['t4'].get('manual_loop_matches_forward')}) =====")
        for key, v in sorted(res["t4"]["summary"].items()):
            if key.endswith("|long"):
                print(f"  {key:38s} n={v['n']:3d} loops {v['loop_rate']:.2f} distinct2 {v['distinct2']:.2f} eos {v['eos_rate']:.2f} question-overlap {v['question_overlap']:.2f}")
        for s in ("gsm8k", "xsum", "cnn_dailymail"):
            for k, text in sorted(res["t4"]["examples"].get(s, {}).items()):
                print(f"    [{s}] {k}: {text[:200]!r}")
    if "t6" in res:
        print("\n===== T6 information in each stage (R-precision of a ridge readout; prior = global frequency) =====")
        for lname, stages in res["t6"].items():
            for stage, v in stages.items():
                bl = " ".join(f"{b}: {x['readout']:.2f}/{x['prior']:.2f}" for b, x in v["by_input_length"].items())
                print(f"  {lname:13s} {stage:16s} readout {v['readout']:.3f} prior {v['prior']:.3f} (n={v['n_rows']}) | by input length {bl}")


def parse_ckpt(spec):
    if "=" not in spec:
        raise ValueError(f"--ckpt must look like LABEL=PREFIX[:best|latest] or LABEL=init, got {spec!r}")
    label, rest = spec.split("=", 1)
    prefix, _, tag = rest.partition(":")
    if not label or not prefix or tag not in ("", "best", "latest"):
        raise ValueError(f"--ckpt {spec!r}: bad label, prefix or tag")
    return label, prefix, (tag or None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, metavar="LABEL=PREFIX[:TAG]")
    p.add_argument("--sources", default="", help="comma-separated source names (default: every source of DEFAULT_SOURCES that the validation file has)")
    p.add_argument("--rows-per-source", type=int, default=24)
    p.add_argument("--gen-rows-per-source", type=int, default=6)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--readout-train", type=int, default=1500, help="training rows for T6 (spread over the sources)")
    p.add_argument("--readout-test", type=int, default=400, help="held-out rows for T6")
    p.add_argument("--tests", default="t1,t2,t3,t4,t6")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--train-csv", default="")
    p.add_argument("--val-csv", default="")
    p.add_argument("--no-winner-config", action="store_true")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    label, prefix, tag = parse_ckpt(args.ckpt)
    tests = {t.strip() for t in args.tests.split(",") if t.strip()}
    bad = tests - {"t1", "t2", "t3", "t4", "t6"}
    if bad:
        raise ValueError(f"unknown test(s) {sorted(bad)}")
    sources = [s.strip() for s in (args.sources or ",".join(DEFAULT_SOURCES)).split(",") if s.strip()]

    import text_to_text as t2t
    import eval_clean_val as E

    val_rows = t2t.load_csv_rows(args.val_csv or t2t.VAL_CSV)
    if not args.sources:
        present = {r["source"] for r in val_rows}
        left_out = [s for s in sources if s not in present]
        sources = [s for s in sources if s in present]
        if left_out:
            print(f"[diag] default sources this dataset does not have, left out: {left_out}", flush=True)

    if not args.no_winner_config:
        winner = t2t.apply_stage0_winner()
        print(f"[diag] stage-0 winner config applied: {winner['candidate'] if winner else 'none found'}", flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gcfg = t2t.HYPERPARAMS["global"]
    model = t2t.build_model(device, gcfg["d_model"], bool(gcfg["half_precision_encoder"]) and device == "cuda", checkpoint_prefix="t2t_EVAL_NO_FILE")
    if prefix != "init":
        E.load_checkpoint(t2t, model, label, prefix, tag, device)
    model.eval()
    expert = model.expert_registry.get_expert("text_output")
    codec = t2t.SpmCodec(max_len=gcfg["max_target_len"])
    print(f"[diag] {label}: device {device}, decoder layers {getattr(expert, 'num_layers', '?')}, token memory {t2t.TOKEN_MEMORY}, "
          f"text layer {t2t.text_escape_settings()}, sources {sources}", flush=True)

    rows = []
    for s in sources:
        pool = [r for r in val_rows if r["source"] == s]
        rows.extend(t2t.sample_rows(pool, min(args.rows_per_source, len(pool)), seed=args.seed))
    print(f"[diag] {len(rows)} validation rows over {len({r['source'] for r in rows})} sources", flush=True)

    t0 = time.time()
    states, features, id_lists, question_ids = [], [], [], []
    for r in rows:
        state, feats = encode_all(t2t, model, r["input"])
        states.append(state)
        features.append(feats)
        cap = t2t.target_cap_for(r["source"])
        id_lists.append(codec.encode_target(r["target"], "cpu", max_len=cap)[0].tolist())
        question_ids.append(codec.sp.encode_as_ids(r["input"]))
    print(f"[diag] encoded {len(rows)} rows in {time.time() - t0:.0f} s", flush=True)

    res = {"label": label, "checkpoint": args.ckpt, "device": device, "n_rows": len(rows), "text_layer": t2t.text_escape_settings(),
           "decoder_layers": getattr(expert, "num_layers", None), "token_memory": bool(t2t.TOKEN_MEMORY),
           "token_memory_gate": token_memory_gate(expert)}
    if res["token_memory_gate"] is not None:
        print(f"[diag] {label}: token-memory gate = {res['token_memory_gate']:+.4f} (0 = the exact-input-token path is unused)", flush=True)
    if "t1" in tests:
        res["t1"] = run_state_trace(rows, features)
    digit_pieces = {i for i in range(codec.sp.get_piece_size()) if codec.sp.id_to_piece(i).lstrip("\u2581").isdigit()}
    if "t2" in tests:
        res["t2"] = summarize_position_use(run_position_use(t2t, expert, rows, states, id_lists, question_ids, digit_pieces))
    if "t3" in tests:
        res["t3"] = run_retrieval(t2t, expert, rows, states, id_lists, t2t.PAD_ID)
    if "t4" in tests:
        gen_idx = []
        for s in sources:
            gen_idx.extend([i for i, r in enumerate(rows) if r["source"] == s][:args.gen_rows_per_source])
        t4 = run_continuation(t2t, expert, codec, rows, states, id_lists, args.max_new, t2t.EOS_ID, t2t.BOS_ID, gen_idx)
        t4["manual_loop_matches_forward"] = check_manual_decoding(t2t, expert, codec, states, t2t.BOS_ID, t2t.EOS_ID)
        res["t4"] = t4
    if "t6" in tests:
        stage2 = list(sources)
        train_n = max(1, args.readout_train // max(1, len(stage2)))
        test_n = max(1, args.readout_test // max(1, len(stage2)))
        train_by = reservoir_rows(args.train_csv or t2t.TRAIN_CSV, stage2, train_n, args.seed)
        train_rows = [r for s in stage2 for r in train_by[s]]
        test_rows = []
        for s in stage2:
            pool = [r for r in val_rows if r["source"] == s]
            test_rows.extend(t2t.sample_rows(pool, min(test_n, len(pool)), seed=args.seed + 7))
        t0 = time.time()
        train_feats = [encode_all(t2t, model, r["input"])[1] for r in train_rows]
        test_feats = [encode_all(t2t, model, r["input"])[1] for r in test_rows]
        print(f"[diag] T6: encoded {len(train_rows)} + {len(test_rows)} rows in {time.time() - t0:.0f} s", flush=True)
        tok_in = lambda rs: [codec.sp.encode_as_ids(r["input"]) for r in rs]
        tok_tg = lambda rs: [codec.sp.encode_as_ids(r["target"]) for r in rs]
        digit_pieces = {i for i in range(codec.sp.get_piece_size()) if codec.sp.id_to_piece(i).lstrip("▁").isdigit()}
        res["t6"] = run_readout(train_feats, tok_in(train_rows), tok_tg(train_rows), test_feats, tok_in(test_rows), tok_tg(test_rows), digit_pieces)
    print_report(res)
    if args.out:
        with open(args.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
        os.replace(args.out + ".tmp", args.out)
        print(f"[diag] results written to {args.out}", flush=True)
    return 0


def run_position_use(t2t, expert, rows, states, id_lists, question_ids, digit_pieces):
    """T2: per source and position bucket the CE with the true state, with the state of the next row of the same source and with a state of another
    source; digit pieces of the question that the target copies are counted again under the bucket 'copy'."""
    by_source = {}
    for i, r in enumerate(rows):
        by_source.setdefault(r["source"], []).append(i)
    names = sorted(by_source)
    acc = {"_digit_pieces": set(digit_pieces)}
    device = next(expert.parameters()).device
    for s, idx in by_source.items():
        for pos, i in enumerate(idx):
            same = idx[(pos + 1) % len(idx)] if len(idx) > 1 else i
            other_source = names[(names.index(s) + 1) % len(names)]
            other = by_source[other_source][pos % len(by_source[other_source])]
            ids = id_lists[i]
            ids_t = torch.tensor([ids], device=device)
            with torch.no_grad():
                n_true, top_true = per_position(t2t, expert, states[i], ids_t)
                n_same, _ = per_position(t2t, expert, states[same], ids_t)
                n_other, _ = per_position(t2t, expert, states[other], ids_t)
            q = set(question_ids[i])
            for t, tok in enumerate(ids[1:]):
                cells = [(s, bucket_of(t))]
                if tok in q and tok in digit_pieces:
                    cells.append((s, "copy"))
                for key in cells:
                    cell = acc.setdefault(key, {"n": 0, "true": 0.0, "same": 0.0, "other": 0.0, "top1": 0.0})
                    cell["n"] += 1
                    cell["true"] += float(n_true[t])
                    cell["same"] += float(n_same[t])
                    cell["other"] += float(n_other[t])
                    cell["top1"] += float(top_true[t])
    return acc


def run_readout(train_feats, train_inputs, train_targets, test_feats, test_inputs, test_targets, digit_pieces, n_digit=300, n_target=500, skip_top=30):
    """T6: ridge readout of two label sets (digit pieces of the question; frequent tokens of the target) from the pooled output of each stage."""
    test_buckets = [length_bucket(len(ids)) for ids in test_inputs]
    digit_vocab = top_tokens(train_inputs, n_digit, 0, allowed=digit_pieces)
    target_vocab = top_tokens(train_targets, n_target, skip_top)
    label_sets = {"input_digits": (presence_matrix(train_inputs, digit_vocab), presence_matrix(test_inputs, digit_vocab)),
                  "target_tokens": (presence_matrix(train_targets, target_vocab), presence_matrix(test_targets, target_vocab))}
    results = {}
    for lname, (ytr, yte) in label_sets.items():
        prior_scores = ytr.mean(0, keepdim=True).expand(yte.size(0), -1)
        prior = r_precision(prior_scores, yte)
        rows_with_pos = [i for i in range(yte.size(0)) if yte[i].sum() > 0]
        for stage in STAGES:
            xtr = torch.stack([f[stage] for f in train_feats])
            xte = torch.stack([f[stage] for f in test_feats])
            got = r_precision(ridge_predict(xtr, ytr, xte), yte)
            by_bucket = {}
            for pos, i in enumerate(rows_with_pos):
                by_bucket.setdefault(test_buckets[i], []).append((got[pos], prior[pos]))
            results.setdefault(lname, {})[stage] = {
                "readout": nanmean(got), "prior": nanmean(prior), "n_rows": len(got),
                "by_input_length": {b: {"readout": nanmean([g for g, _ in v]), "prior": nanmean([q for _, q in v]), "n": len(v)} for b, v in sorted(by_bucket.items())}}
    return results


if __name__ == "__main__":
    sys.exit(main())
