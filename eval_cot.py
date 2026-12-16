"""
Evaluation of the readable, steerable chain of thought (arm `cot`; the readings and their thresholds were written in Logs/REASONING_COT_DESIGN.md before any result):

  C1  the readout is about this problem: ROUGE-L of each decoded thought with its own headline minus with another row's headline (same source, same step) >= 0.05, 95% interval above 0
  C2  the steps say different things: among consecutive thought steps whose targets differ, the decoded texts differ in at least half
  C3  accuracy is not given up: macro reward >= the decoder-only control `dec` minus 0.02, same rows
  C4  the trace can be steered: step 1 guided with another row's headline reads closer (ROUGE-L) to the injected text than to its own headline in at least half the rows
  C5  steering reaches the answer (reported, not in the gate): the share of rows whose answer changes under another row's guide minus the share under the row's own guide >= 0.10
  and, as the untrained baseline, C4 / C5 again with a gradient nudge instead of a guide.

The gate `cot_readout` (Logs/gates/cot_readout.json) passes on C1 to C4 and names the weights it judged; text-only RL on this arm requires it.
--after-rl takes the same readings on the weights the RL stage wrote (reasoning_rl_text_*), to see that RL kept the trace. It writes no gate record (the record names the weights RL starts
from, and a resumed RL job checks it) and its default output is Logs/results/eval_cot_after_rl.json.

    R2T_MIX=v3 R2T_PHASE=cot_text python eval_cot.py --out Logs/results/eval_cot.json      (eval_cot.sh sets the variables; sbatch eval_cot.sh)
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

THRESHOLDS = {"c1_margin": 0.05, "c2_distinct": 0.5, "c3_accuracy": -0.02, "c4_followed": 0.5, "c5_causal": 0.10}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-per-source", type=int, default=300, help="validation rows per source for the accuracy comparison (C3)")
    p.add_argument("--readout-per-source", type=int, default=40, help="rows with a worked solution per source for the readout and steering readings")
    p.add_argument("--tag", default="best", choices=["best", "latest"])
    p.add_argument("--after-rl", action="store_true", help="judge the weights after the text-only RL stage; never writes the gate record")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-nudge", action="store_true", help="skip the untrained nudge baseline")
    p.add_argument("--no-gate", action="store_true", help="do not write the gate record")
    p.add_argument("--out", default=None, help="default: Logs/results/eval_cot.json (eval_cot_after_rl.json with --after-rl)")
    p.add_argument("--device", default=None)
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    args = p.parse_args(argv)
    if args.out is None:
        args.out = "Logs/results/eval_cot_after_rl.json" if args.after_rl else "Logs/results/eval_cot.json"
    if args.after_rl:
        args.no_gate = True
    return args


def readings(rows, accuracy, bootstrap_ci):
    """rows: per readout row {"targets": [...], "other": [...], "plain": trace, "own_guided": trace, "other_guided": trace, "nudged": trace or None}; accuracy: {"cot": macro, "dec": macro}.
    Returns the metrics and the verdicts."""
    from reasoning_to_text import rouge_l_f1
    margins, differ, pairs = [], 0, 0
    followed, changed_other, changed_own, n_followed, n_followed_nudge, changed_nudge = 0, 0, 0, 0, 0, 0
    eligible = [r for r in rows if r["targets"][0] != r["other"][0]]
    for r in rows:
        texts = r["plain"]["thoughts"]
        margins.append(sum(rouge_l_f1(t, r["targets"][k]) - rouge_l_f1(t, r["other"][k]) for k, t in enumerate(texts)) / len(texts))
        for k in range(len(texts) - 1):
            if r["targets"][k] != r["targets"][k + 1]:
                pairs += 1
                differ += texts[k] != texts[k + 1]
    for r in eligible:
        first = r["other_guided"]["thoughts"][0]
        followed += rouge_l_f1(first, r["other"][0]) > rouge_l_f1(first, r["targets"][0])
        changed_other += r["other_guided"]["answer"] != r["plain"]["answer"]
        changed_own += r["own_guided"]["answer"] != r["plain"]["answer"]
        if r.get("nudged"):
            first = r["nudged"]["thoughts"][0]
            n_followed_nudge += 1
            n_followed += rouge_l_f1(first, r["other"][0]) > rouge_l_f1(first, r["targets"][0])
            changed_nudge += r["nudged"]["answer"] != r["plain"]["answer"]
    margin, lo, hi = bootstrap_ci(margins)
    n = max(1, len(eligible))
    m = {"rows": len(rows), "steering_rows": len(eligible), "c1_margin": margin, "c1_ci": [lo, hi], "c2_distinct": (differ / pairs) if pairs else None, "c2_pairs": pairs,
         "c3_cot": accuracy.get("cot"), "c3_dec": accuracy.get("dec"), "c3_difference": (accuracy["cot"] - accuracy["dec"]) if "dec" in accuracy else None,
         "c4_followed": followed / n, "c5_changed_other_guide": changed_other / n, "c5_changed_own_guide": changed_own / n, "c5_causal": (changed_other - changed_own) / n,
         "nudge_followed": (n_followed / n_followed_nudge) if n_followed_nudge else None, "nudge_changed": (changed_nudge / n_followed_nudge) if n_followed_nudge else None}
    v = {"C1_about_this_problem": bool(margin >= THRESHOLDS["c1_margin"] and lo > 0),
         "C2_steps_differ": bool(m["c2_distinct"] is not None and m["c2_distinct"] >= THRESHOLDS["c2_distinct"]),
         "C3_accuracy_kept": bool(m["c3_difference"] is not None and m["c3_difference"] >= THRESHOLDS["c3_accuracy"]),
         "C4_can_be_steered": bool(len(eligible) > 0 and m["c4_followed"] >= THRESHOLDS["c4_followed"]),
         "C5_steering_reaches_the_answer": bool(len(eligible) > 0 and m["c5_causal"] >= THRESHOLDS["c5_causal"])}
    return m, v


def run(args):
    import torch
    import cot_trace
    import eval_reasoning_text as E
    import reasoning_to_text as rt
    import stage_gates

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if rt.PHASE != "cot_text":
        raise SystemExit("set R2T_MIX=v3 R2T_PHASE=cot_text (eval_cot.sh does)")
    d_model = args.d_model or rt.HYPERPARAMS["global"]["d_model"]
    val = [r for r in rt.load_rows(rt.VAL_DIR) if r.get("image") is None and not r.get("text_replay")]
    rows = E.select_rows(val, args.n_per_source, args.seed)
    readout_rows = E.select_rows([r for r in val if r.get("trajectory")], args.readout_per_source, args.seed)
    print(f"[eval_cot] {len(rows)} rows for accuracy, {len(readout_rows)} rows with a worked solution for the readout | depth {rt.COT_STEPS} | device {device}", flush=True)
    model = rt.build_model(device, d_model, rt.HYPERPARAMS["global"]["half_precision_encoder"])
    expert = model.expert_registry.get_expert("text_output")
    max_len = rt.HYPERPARAMS["global"]["max_target_len"]
    accuracy, by_source, registry = {}, {}, None
    judged = "cot_rl" if args.after_rl else "cot"
    for arm in ("dec", judged):                                          # the judged arm last, so that it stays loaded for the readout
        reg, reason = E.load_arm(rt, model, arm, "latest" if arm == "cot_rl" else args.tag, device, d_model)         # RL writes 'latest' only
        registry = reg if arm == judged else registry
        model.eval()
        scores, started = {}, time.time()
        with torch.no_grad():
            for r in rows:
                _, state = rt._reasoned_state(model, r["input"], None, reason and rt.row_needs_reasoning(r))
                gen, _ = expert.forward(state, max_length=max_len, top_k=1)
                scores.setdefault(r["source"], []).append(float(rt.compute_reward_metric(r["source"], gen[0] if gen else "", r["target"], r.get("aux", ""))))
        key = "dec" if arm == "dec" else "cot"
        accuracy[key], by_source[arm] = E.macro(scores), {s: sum(v) / len(v) for s, v in scores.items()}
        print(f"[eval_cot] {arm:6s} macro reward {accuracy[key]:.4f} ({len(rows) / max(1e-9, time.time() - started):.1f} rows/s)", flush=True)

    sp = rt.SpmCodec(max_len=max_len).sp
    items = [(r, [t[2] for t in rt.thought_targets(r, rt.COT_STEPS - 1, sp)]) for r in readout_rows]
    items = [(r, t) for r, t in items if t]
    by_src = {}
    for i, (r, _) in enumerate(items):
        by_src.setdefault(r["source"], []).append(i)
    results, started = [], time.time()
    for i, (r, targets) in enumerate(items):
        group = by_src[r["source"]]
        other = items[group[(group.index(i) + 1) % len(group)]][1] if len(group) > 1 else items[(i + 1) % len(items)][1]
        one = {"source": r["source"], "input": r["input"], "target": r["target"], "targets": targets, "other": other,
               "plain": cot_trace.trace(model, r["input"], raw=True),
               "own_guided": cot_trace.trace(model, r["input"], guides={1: targets[0]}, raw=True),
               "other_guided": cot_trace.trace(model, r["input"], guides={1: other[0]}, raw=True),
               "nudged": None if args.no_nudge else cot_trace.trace(model, r["input"], nudges={1: other[0]}, raw=True)}
        results.append(one)
        if (i + 1) % 50 == 0:
            print(f"[eval_cot] readout {i + 1}/{len(items)} ({(i + 1) / max(1e-9, time.time() - started):.2f} rows/s)", flush=True)

    metrics, verdicts = readings(results, accuracy, E.bootstrap_ci)
    d = rt.display_text
    samples = [{"source": r["source"], "question": d(r["input"])[:300], "answer_wanted": d(r["target"])[:80], "headlines": [d(t) for t in r["targets"]],
                "thoughts": [d(t) for t in r["plain"]["thoughts"]], "answer": d(r["plain"]["answer"])[:80], "injected": d(r["other"][0]),
                "thought_1_under_guide": d(r["other_guided"]["thoughts"][0]), "answer_under_guide": d(r["other_guided"]["answer"])[:80]} for r in results[:30]]
    out = {"args": vars(args), "arm": judged, "steps": rt.COT_STEPS, "thresholds": THRESHOLDS, "weights": os.path.basename(registry) if registry else None, "metrics": metrics, "verdicts": verdicts,
           "macro_by_source": by_source, "samples": samples}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    print("\n=== sample traces ===")
    for s in samples[:5]:
        print(f"[{s['source']}] {s['question'][:140]}\n    wanted answer {s['answer_wanted']!r}")
        for k, t in enumerate(s["thoughts"], 1):
            print(f"    thought {k}: {t[:140]}")
        print(f"    answer: {s['answer']}\n    guided with {s['injected'][:80]!r} -> thought 1: {s['thought_1_under_guide'][:100]!r}, answer {s['answer_under_guide']!r}")
    print("\n=== readings (thresholds written before the results; Logs/REASONING_COT_DESIGN.md) ===")
    f = lambda x: "n/a" if x is None else f"{x:+.3f}"
    print(f"  C1 about this problem    margin {f(metrics['c1_margin'])} [{metrics['c1_ci'][0]:+.3f}, {metrics['c1_ci'][1]:+.3f}] (need >= +0.050)   {'PASS' if verdicts['C1_about_this_problem'] else 'FAIL'}")
    print(f"  C2 steps differ          {f(metrics['c2_distinct'])} of {metrics['c2_pairs']} pairs (need >= 0.50)   {'PASS' if verdicts['C2_steps_differ'] else 'FAIL'}")
    print(f"  C3 accuracy kept         cot {f(metrics['c3_cot'])} vs dec {f(metrics['c3_dec'])}: {f(metrics['c3_difference'])} (need >= -0.020)   {'PASS' if verdicts['C3_accuracy_kept'] else 'FAIL'}")
    print(f"  C4 can be steered        {f(metrics['c4_followed'])} of {metrics['steering_rows']} rows follow the guide (need >= 0.50)   {'PASS' if verdicts['C4_can_be_steered'] else 'FAIL'}")
    print(f"  C5 reaches the answer    answer changes: other guide {metrics['c5_changed_other_guide']:.3f} vs own guide {metrics['c5_changed_own_guide']:.3f} = {f(metrics['c5_causal'])} "
          f"(need >= +0.100; reported)   {'PASS' if verdicts['C5_steering_reaches_the_answer'] else 'FAIL'}")
    if metrics["nudge_followed"] is not None:
        print(f"  baseline, gradient nudge: the thought follows in {metrics['nudge_followed']:.3f} of rows, the answer changes in {metrics['nudge_changed']:.3f}")
    passed = all(verdicts[k] for k in ("C1_about_this_problem", "C2_steps_differ", "C3_accuracy_kept", "C4_can_be_steered"))
    if not args.no_gate:
        stage_gates.write_record("cot_readout", passed, metrics, THRESHOLDS, [registry] if registry else [],
                                 notes=f"arm cot, tag {args.tag}, {rt.COT_STEPS} steps; verdicts {verdicts}; results {os.path.basename(args.out)}")
        print(f"\n[gate] cot_readout {'PASSED' if passed else 'FAILED'}")
    else:
        print(f"\n[eval_cot] --no-gate: no record written (C1 to C4 {'all pass' if passed else 'do not all pass'})")
    print(f"[eval_cot] wrote {args.out}")
    return 0


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
