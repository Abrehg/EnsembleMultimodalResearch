"""
The matched evaluation of the two text arms (CHANGELOG_reasoning_to_text.md Round 10): which architecture goes forward, TRM or TRM + the guided VAE, and does the reasoning module help at all.

Same rows for every model (a seeded sample of N held-out validation problems per source of the text mix, split by problem text so no row was trained on), the same greedy generation
and the same reward function the stage trains and validates with (compute_reward_metric: numeric equality for math, exact match for the rest):

    cb        the text decoder alone: the weights both arms started from, no reasoning step (the baseline of "decoder against decoder + reasoning module")
    dec       the decoder-only CONTROL, `reasoning_dec_text` (Round 11): the same stage run on the same rows with the same start weights, hyper-parameters and loss terms, but no row ever
              through the reasoning expert; it is evaluated without the reasoning step too (optional; `--arms cb,dec,trm,trmvae`)
    trm       arm A, `reasoning_trm_text`  (best checkpoint), every row through the reasoning expert (the fixed selector)
    trmvae    arm B, `reasoning_trmvae_text` (best checkpoint), the same with the guided VAE (no guide at inference: the posterior mean)
    trm3      trm2 plus the question's token-level features as context of the block (Round 15): `reasoning_trm3_text`; trm3p the same with ONE step (the ablation)
    trm2      the DEPTH-TRAINED arm, `reasoning_trm2_text` (Round 12): the TRM block runs a fixed number of recursive steps (R2T_TRM_EVAL_DEPTH, default 4; trained on depths R2T_TRM_DEPTH,
              default 2-6) with deep supervision, instead of ACT, which halted after the first step in arm A (RUNS_CATALOG.md section 48); evaluated with its own recursion switched on

Readings, written BEFORE any result (the thresholds are mine):
  1. REASONING HELPS if the better arm beats cb on the macro mean of the per-source rewards by at least 0.01 and the paired bootstrap interval of the difference excludes 0.
  2. The VAE GOES FORWARD only if trmvae beats trm on the same measure by at least 0.01 with the interval excluding 0. Anything else (a tie, a smaller gain, a loss) keeps TRM: the
     simpler architecture, no extra module, no extra data requirement (the VAE needs the worked solution of each training row).
  3. A source on which the chosen arm is worse than cb by more than 0.03 is listed as a regression (forgetting); it does not change the choice, it changes what is reported.
  4. (needs `dec`; written before the control's result) THE REASONING MODULE HELPS BEYOND THE DECODER if the chosen arm beats `dec` on the macro mean by at least 0.01 with the paired interval
     excluding 0. `dec` against `cb` is reported as the training effect: what the stage's training gives the decoder alone (answer formats, worked-solution writing). Neither changes the
     chosen architecture or the gate; run with `--no-gate` when `dec` is among the arms so the gate record of the matched evaluation is left as it is.
  5. (needs `trm2` and `dec`; written before the depth-trained arm's result) RECURSION HELPS BEYOND THE DECODER if trm2 beats `dec` on the macro mean by at least 0.01 with the paired interval
     excluding 0, the criterion of reading 4 unchanged. trm2 against trm (arm A, one pass of the same block in effect) is printed as information. Neither changes the chosen architecture
     or the gate (use `--no-gate`).
  6. (needs `trm3` and `dec`; written before the context arms' result) THE BLOCK WITH THE QUESTION'S TOKENS AS CONTEXT HELPS BEYOND THE DECODER if trm3 beats `dec` on the macro mean by at least 0.01
     with the paired interval excluding 0 (the criterion of readings 4 and 5, unchanged).
  7. (needs `trm3p` and `dec`) the same for trm3p, the one-step version (the tokens without recursion). trm3 against trm2 and trm3 against trm3p are printed as information.
  8. (DECLARED SECONDARY, written before the context arms' result) the criterion of 4 to 7 on the macro over the four math sources alone (gsm8k, metamath, numinamath, openmath2), reported for
     every arm that has results: the macro over twelve sources dilutes a block that can matter on some sources only. It decides nothing alone.
The macro mean weighs the 12 sources equally (the micro mean is dominated by the 70% math rows and is printed too). Validation problems only: the GSM8K and MATH test sets are not
used here (they are for the final report).

The gate 'reasoning_text' is written when reasoning helps (reading 1); its record names the chosen architecture and the weights file the later phases load (OCR stage, ocr_reason).

    R2T_MIX=v3 R2T_PHASE=trm_text R2T_INIT_PREFIX=t2t_stage2_wide-bal_cb R2T_TEXT_REPLAY_TAG=wide-bal python eval_reasoning_text.py [--n-per-source 150]
(the variables are those of the arms; the script builds the model of the phase and loads each arm's weights over it). Writes Logs/results/eval_reasoning_text.json.
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

THRESHOLDS = {"reasoning_margin": 0.01, "vae_margin": 0.01, "regression": 0.03, "control_margin": 0.01}
ARMS = {"cb": None, "dec": "reasoning_dec_text", "trm": "reasoning_trm_text", "trmvae": "reasoning_trmvae_text", "trm2": "reasoning_trm2_text",
        "trm3": "reasoning_trm3_text", "trm3p": "reasoning_trm3p_text", "cot": "reasoning_cot_text", "cot_rl": "reasoning_rl_text"}
MATH_SOURCES = ("gsm8k", "metamath", "numinamath", "openmath2")          # the secondary reading's sources (declared before the context arms' results, Round 15)


def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05):
    """(mean, low, high) of a list, resampling the rows."""
    rng = random.Random(seed)
    n = len(values)
    mean = sum(values) / max(1, n)
    if n == 0:
        return 0.0, 0.0, 0.0
    boots = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean, boots[int(alpha / 2 * n_boot)], boots[int((1 - alpha / 2) * n_boot) - 1]


def macro(rewards_by_source):
    return sum(sum(v) / len(v) for v in rewards_by_source.values()) / max(1, len(rewards_by_source))


def paired_macro_ci(a, b, n_boot=1000, seed=0, alpha=0.05):
    """(difference of the macro means a - b, low, high): rows are resampled WITHIN each source (the same row indices in a and b)."""
    rng = random.Random(seed)
    sources = sorted(set(a) & set(b))
    diffs = []
    for _ in range(n_boot):
        total = 0.0
        for s in sources:
            n = len(a[s])
            idx = [rng.randrange(n) for _ in range(n)]
            total += sum(a[s][i] - b[s][i] for i in idx) / n
        diffs.append(total / len(sources))
    diffs.sort()
    point = sum(sum(x - y for x, y in zip(a[s], b[s])) / len(a[s]) for s in sources) / len(sources)
    return point, diffs[int(alpha / 2 * n_boot)], diffs[int((1 - alpha / 2) * n_boot) - 1]


def select_rows(rows, n_per_source, seed):
    """A seeded sample of at most n_per_source rows of each source, in a fixed order; rows already in the text replay (no 'source' of the mix) are not expected here."""
    by = {}
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    rng = random.Random(seed)
    out = []
    for s in sorted(by):
        pool = by[s]
        out += rng.sample(pool, min(n_per_source, len(pool)))
    return out


def verdicts(results):
    """results[arm][source] = list of rewards over the same rows in the same order. The three readings of the module docstring."""
    out = {}
    arms = [a for a in ("trm", "trmvae") if a in results]
    if "cb" in results and arms:
        best = max(arms, key=lambda a: macro(results[a]))
        d = paired_macro_ci(results[best], results["cb"])
        out["reasoning_helps"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["reasoning_margin"], "arm": best, "macro_diff_vs_cb": d}
    if "trm" in results and "trmvae" in results:
        d = paired_macro_ci(results["trmvae"], results["trm"])
        out["vae_goes_forward"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["vae_margin"], "macro_diff_vae_minus_trm": d}
    chosen = "trmvae" if out.get("vae_goes_forward", {}).get("pass") else ("trm" if "trm" in results else (arms[0] if arms else None))
    out["chosen"] = chosen
    if "dec" in results:
        # Reading 4 (written before the control's result; Round 11): THE REASONING MODULE HELPS BEYOND THE DECODER if the chosen arm beats the decoder-only control on the macro mean by at
        # least 0.01 with the paired interval excluding 0. dec against cb is the part of the gain that the stage's training gives to the decoder alone (answer formats, worked-solution writing).
        if "cb" in results:
            out["training_effect"] = {"macro_diff_dec_vs_cb": paired_macro_ci(results["dec"], results["cb"])}
        if chosen in results:
            d = paired_macro_ci(results[chosen], results["dec"])
            out["reasoning_beyond_decoder"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["control_margin"], "arm": chosen, "macro_diff_vs_dec": d}
        for a in arms:
            out.setdefault("macro_diff_vs_dec", {})[a] = paired_macro_ci(results[a], results["dec"])
    if "trm2" in results:
        # Reading 5 (Round 12, written before the depth-trained arm's result): RECURSION HELPS BEYOND THE DECODER if trm2 beats the control `dec` on the macro mean by at least 0.01 with the
        # paired interval excluding 0 (the same criterion as reading 4). trm2 against arm A (one pass of the same block, in effect) is reported. Neither changes `chosen` or the gate.
        if "dec" in results:
            d = paired_macro_ci(results["trm2"], results["dec"])
            out["recursion_beyond_decoder"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["control_margin"], "macro_diff_vs_dec": d}
        if "trm" in results:
            out["recursion_vs_one_pass"] = {"macro_diff_trm2_minus_trm": paired_macro_ci(results["trm2"], results["trm"])}
    if "dec" in results:
        # Readings 6 to 9 (Round 15, written before the context arms' results). The block with the question's TOKENS as context: 6. trm3 beats `dec` by at least 0.01 with the paired interval
        # above 0 (the criterion of readings 4 and 5); 7. trm3p, the same block with one step (the tokens without recursion), against `dec` on the same criterion; trm3 against trm2 (what the
        # tokens add to the recursion) and trm3 against trm3p (what the recursion adds to the tokens) are printed as information. None changes `chosen` or the gate.
        if "trm3" in results:
            d = paired_macro_ci(results["trm3"], results["dec"])
            out["context_beyond_decoder"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["control_margin"], "macro_diff_vs_dec": d}
        if "trm3p" in results:
            d = paired_macro_ci(results["trm3p"], results["dec"])
            out["one_pass_context_beyond_decoder"] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["control_margin"], "macro_diff_vs_dec": d}
    if "trm3" in results and "trm2" in results:
        out["context_vs_trm2"] = {"macro_diff_trm3_minus_trm2": paired_macro_ci(results["trm3"], results["trm2"])}
    if "trm3" in results and "trm3p" in results:
        out["recursion_given_context"] = {"macro_diff_trm3_minus_trm3p": paired_macro_ci(results["trm3"], results["trm3p"])}
    if "dec" in results:
        # DECLARED SECONDARY (8, 9): the same criterion on the macro over the four math sources alone (gsm8k, metamath, numinamath, openmath2), because the macro over twelve sources dilutes a
        # block that can matter on some of them only. Secondary means: it never decides anything alone, and it is reported for every arm so that it cannot be picked after the fact.
        math = lambda r: {s: v for s, v in r.items() if s in MATH_SOURCES}
        for a in ("trm", "trmvae", "trm2", "trm3", "trm3p"):
            if a in results and math(results[a]):
                d = paired_macro_ci(math(results[a]), math(results["dec"]))
                out.setdefault("math_secondary", {})[a] = {"pass": d[1] > 0 and d[0] >= THRESHOLDS["control_margin"], "macro_diff_vs_dec": d}
    if chosen and "cb" in results:
        out["regressions"] = {s: sum(results[chosen][s]) / len(results[chosen][s]) - sum(results["cb"][s]) / len(results["cb"][s]) for s in results[chosen]
                              if sum(results["cb"][s]) / len(results["cb"][s]) - sum(results[chosen][s]) / len(results[chosen][s]) > THRESHOLDS["regression"]}
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-per-source", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", default="cb,trm,trmvae", help="comma list of cb, dec, trm, trmvae (dec = the decoder-only control; see the docstring)")
    p.add_argument("--tag", default="best", choices=["best", "latest"], help="which checkpoint of each arm")
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    p.add_argument("--out", default=os.path.join(ROOT, "Logs", "results", "eval_reasoning_text.json"))
    p.add_argument("--no-gate", action="store_true")
    a = p.parse_args(argv)
    bad = [x for x in a.arms.split(",") if x not in ARMS]
    if bad:
        p.error(f"unknown arm(s) {bad}")
    a.arms = a.arms.split(",")
    return a


def load_arm(rt, model, arm, tag, device, d_model):
    """Loads the weights of `arm` over the phase's model; returns (the registry file loaded or None, reasoning on?)."""
    reasoning = model.expert_registry.get_expert("reasoning")
    rt.apply_arm(reasoning, arm)                                          # the depth-trained arms run their fixed-depth recursion (trm3, trm3p also read the question's tokens); every other arm the ACT loop
    if arm == "cb":
        if not rt.INIT_PREFIX:
            raise SystemExit("cb needs R2T_INIT_PREFIX (the text_to_text weights the arms started from)")
        reasoning.vae = None
        for module, comp in ((model.expert_registry.get_expert("text_output"), "text_output"), (model.combine, "combine"), (model.router, "router")):
            path = rt._find_best_or_latest(f"{rt.INIT_PREFIX}_{comp}")
            if path is None:
                raise SystemExit(f"no {rt.INIT_PREFIX}_{comp} weights in {rt.WEIGHTS_DIR}")
            rt._load_tolerant(module, path, device)
        return None, False
    prefix = ARMS[arm]
    reg = rt.find_weights(f"{prefix}_expert_registry", tag)
    if reg is None:
        raise SystemExit(f"no {prefix}_expert_registry_{tag}_epoch_*.pt in {rt.WEIGHTS_DIR}: the arm has not trained")
    if rt.ARM_SETTINGS.get(arm, {}).get("guide") and rt._checkpoint_has_guidance(reg) is False:          # loading tolerates missing weights: the guide path would stay random
        raise SystemExit(f"{os.path.basename(reg)} holds no steering weights: it was not trained from the chain-of-thought arm")
    reasoning.vae = None
    if rt._checkpoint_has_vae(reg):
        reasoning.set_vae(rt.ReasoningVAEForStage(d_model, guided=rt._checkpoint_has_guided_vae(reg)).to(device))
    rt._load_tolerant(model.expert_registry, reg, device)
    for module, comp in ((model.combine, "combine"), (model.router, "router")):
        path = rt.find_weights(f"{prefix}_{comp}", tag)
        if path is None:
            raise SystemExit(f"no {prefix}_{comp}_{tag}_epoch_*.pt in {rt.WEIGHTS_DIR}")
        rt._load_tolerant(module, path, device)
    return reg, arm != "dec"                                             # the control is the same model with the reasoning expert never called


def run(args):
    import torch
    import stage_gates
    import reasoning_to_text as rt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if rt.MIX is None:
        raise SystemExit("set R2T_MIX=v3 (the arms' variables; see the docstring)")
    d_model = args.d_model or rt.HYPERPARAMS["global"]["d_model"]
    val = rt.load_rows(rt.VAL_DIR)
    rows = select_rows([r for r in val if r.get("image") is None and not r.get("text_replay")], args.n_per_source, args.seed)
    print(f"[eval] {len(rows)} validation rows over {len({r['source'] for r in rows})} sources, {args.n_per_source} per source at most", flush=True)
    model = rt.build_model(device, d_model, rt.HYPERPARAMS["global"]["half_precision_encoder"])
    if any(a in args.arms for a in ("trm2", "trm3", "trm3p")):            # the depth comes from the environment (R2T_TRM_EVAL_DEPTH): say which one ran, so that no result has to be inferred from its speed (job 4938175)
        print(f"[eval] the depth-trained arms run their fixed-depth recursion at {rt.TRM_EVAL_DEPTH} steps (R2T_TRM_EVAL_DEPTH; trained on depths {rt.TRM_DEPTH[0]}-{rt.TRM_DEPTH[1]}); trm3p always at 1", flush=True)
    model.eval()
    expert = model.expert_registry.get_expert("text_output")
    max_len = rt.HYPERPARAMS["global"]["max_target_len"]
    results, details, files, speeds = {}, {}, {}, {}
    for arm in args.arms:
        reg, reason = load_arm(rt, model, arm, args.tag, device, d_model)
        files[arm] = reg
        started, by_source, recs = time.time(), {}, []
        with torch.no_grad():
            for r in rows:
                _, state = rt._reasoned_state(model, r["input"], None, reason and rt.row_needs_reasoning(r))
                gen, _ = expert.forward(state, max_length=max_len, top_k=1)
                pred = gen[0] if gen else ""
                reward = float(rt.compute_reward_metric(r["source"], pred, r["target"], r.get("aux", "")))
                by_source.setdefault(r["source"], []).append(reward)
                recs.append({"source": r["source"], "pred": rt.display_text(pred), "target": rt.display_text(r["target"]), "reward": reward})
        results[arm] = by_source
        details[arm] = recs
        speeds[arm] = len(rows) / max(1e-9, time.time() - started)
        print(f"[eval] {arm:7s} macro {macro(by_source):.4f} | micro {sum(x['reward'] for x in recs) / len(recs):.4f} | {speeds[arm]:.2f} rows/s", flush=True)

    out = {"args": vars(args), "trm2_eval_depth": rt.TRM_EVAL_DEPTH if any(a in args.arms for a in ("trm2", "trm3", "trm3p")) else None,
           "trm2_train_depths": list(rt.TRM_DEPTH) if any(a in args.arms for a in ("trm2", "trm3", "trm3p")) else None,
           "thresholds": THRESHOLDS, "n_rows": len(rows), "files": {k: (os.path.basename(v) if v else None) for k, v in files.items()},
           "macro": {a: macro(r) for a, r in results.items()}, "micro": {a: sum(x["reward"] for x in details[a]) / len(details[a]) for a in details},
           "by_source": {a: {s: sum(v) / len(v) for s, v in r.items()} for a, r in results.items()},
           "n_by_source": {s: len(v) for s, v in next(iter(results.values())).items()},
           "macro_ci": {a: bootstrap_ci([sum(r[s][i] for s in r) / len(r) for i in range(min(len(v) for v in r.values()))]) for a, r in results.items()},
           "verdicts": verdicts(results), "samples": {a: details[a][:40] for a in details}}
    v = out["verdicts"]
    print("\n=== macro mean reward by source ===")
    srcs = sorted(out["n_by_source"])
    print(f"{'source':16s} {'n':>4s} " + " ".join(f"{a:>8s}" for a in args.arms))
    for s in srcs:
        print(f"{s:16s} {out['n_by_source'][s]:4d} " + " ".join(f"{out['by_source'][a][s]:8.3f}" for a in args.arms))
    print(f"{'MACRO':16s} {'':4s} " + " ".join(f"{out['macro'][a]:8.4f}" for a in args.arms))
    print(f"{'micro':16s} {'':4s} " + " ".join(f"{out['micro'][a]:8.4f}" for a in args.arms))
    print("\n=== readings (thresholds written before the results; see the docstring) ===")
    for k in ("reasoning_helps", "vae_goes_forward", "reasoning_beyond_decoder", "recursion_beyond_decoder", "recursion_vs_one_pass", "context_beyond_decoder",
              "one_pass_context_beyond_decoder", "context_vs_trm2", "recursion_given_context"):
        if k in v:
            mark = "INFO" if "pass" not in v[k] else ("PASS" if v[k]["pass"] else "FAIL")
            print(f"  {k:24s} {mark}   {json.dumps({a: b for a, b in v[k].items() if a != 'pass'}, default=lambda x: round(x, 4))}")
    for a, r in v.get("math_secondary", {}).items():
        print(f"  math_secondary[{a}] ({'PASS' if r['pass'] else 'FAIL'}, declared secondary; gsm8k + metamath + numinamath + openmath2 only) {json.dumps(r['macro_diff_vs_dec'], default=lambda x: round(x, 4))}")
    print(f"  chosen architecture: {v['chosen']}   regressions against cb (> {THRESHOLDS['regression']}): {json.dumps({s: round(x, 3) for s, x in v.get('regressions', {}).items()})}")
    if not args.no_gate and "reasoning_helps" in v and v["chosen"] in files and files[v["chosen"]]:
        path = stage_gates.write_record("reasoning_text", bool(v["reasoning_helps"]["pass"]), {"chosen": v["chosen"], "verdicts": v, "macro": out["macro"]}, THRESHOLDS,
                                        [files[v["chosen"]]], notes=f"eval_reasoning_text.py; chosen {v['chosen']}")
        print(f"[eval] gate 'reasoning_text' {'PASSED' if v['reasoning_helps']['pass'] else 'FAILED'} -> {path}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2, default=lambda x: float(x) if isinstance(x, (int, float)) else str(x))
        print(f"[eval] results -> {args.out}")
    return out


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
