"""
What does the reasoning module (the TRM block) actually do in the trained arm, and where could it do more?  (Logs/CHANGELOG_analyze_reasoning_module.md, Round 1)

Why. The matched evaluation with the decoder-only control (RUNS_CATALOG.md section 46) found no reward gain from the module: TRM minus control +0.001 [-0.014, +0.016] macro, although
the validation cross-entropy of the TRM arm is 0.014 to 0.032 nats below the control's at every evaluation after step 2000. Nothing in the logs says how the module behaves: how many of its
4 recursive steps it runs, whether the decoder reads what it computes, whether more steps change anything. This script measures that on the trained weights. It is READ-ONLY (weights, scratch
and the gate records are not touched) and replaces no part of the training or the evaluation; it replays the module's forward loop step by step to expose what the module's own forward() does
not return, and checks the replay against the real forward before it measures anything (a mismatch stops the run).

What it measures (held-out validation rows, a seeded sample per source, the same rows for every measurement; arms `dec` = decoder reads the router's state, `trm` = decoder reads the module's output):
  A. STEPS USED. The module halts with ACT (Graves) from a halting head that starts near 0.5, which stops after about two steps whatever the budget (4). How many steps each row used, the
     weight each step gets in the output (the output is the weighted average of the steps' states, with no skip from the input), and whether the ponder-cost term of the loss has a gradient at
     all (it is built from boolean masks).
  B. CONTRIBUTION. Relative size of what the module changes: |output - input| / |input| (Frobenius), the cosine of the mean-pooled input and output, the norms of both, and the relative change
     from step to step (does the state still move at step 3 and 4, or has it settled).
  C. DEPTH. The decoder's answer cross-entropy (the validation loss's own quantity) when it reads the state after exactly K steps, K = 1, 2, 3, 4, 6, 8, with halting off, against what it reads in
     the trained arm (the ACT-weighted output). Read with care: the decoder was trained on the weighted output, so the states of the steps the weights hardly used are off its training
     distribution; this shows how THIS trained model behaves, not what a model trained for more depth could do.
  D. IS IT READ. The decoder's answer cross-entropy when it is given the output of ANOTHER question of the same source (the previous row), against its own. The gap is how much the decoder's
     answer depends on which question's state it reads. Measured for the control (the raw router state) and for the TRM arm (the module's output): if the module's output carries less
     question-specific information than the raw state, the gap is smaller.
  E. REWARD BY DEPTH (generation, the stage's greedy decode and reward): the trained arm against the same weights run for K = 1, 2, 4, 8 fixed steps, same rows. A reward gain from running
     more steps at inference with the weights as they are would be a free gain.

Readings, written BEFORE any result (the thresholds are mine; THRESHOLDS below):
  1. HALTING. The module is effectively shallow if the mean number of steps used is below 2.5 of 4; it uses its depth if at least 3.0; in between it is partial.
  2. CONTRIBUTION. The module is near-identity if the mean relative change |output - input| / |input| is below 0.05 and substantial if at least 0.30.
  3. DEPTH (cross-entropy). Recursion contributes within its trained depth if the decoder's answer CE after 4 steps is at least 0.02 nats below the CE after 1 step; it keeps improving beyond if
     the CE after 6 or 8 steps is at least 0.01 below the CE after 4; it degrades beyond if the CE after 8 steps is at least 0.02 above the CE after 4.
  4. READ. The decoder reads the module's output if the gap of D for the TRM arm is at least half the control's gap; below that the module's output carries much less about the question than
     the raw state does.
  5. FREE GAIN. Running a different number of steps at inference is a free gain if its reward beats the trained arm's on the macro mean by at least 0.01 with the paired interval above 0.
What the readings decide is in the changelog (Round 1): which change to the module is built and tested first.

    R2T_MIX=v3 R2T_PHASE=trm_text R2T_INIT_PREFIX=t2t_stage2_wide-bal_cb R2T_TEXT_REPLAY_TAG=wide-bal python analyze_reasoning_module.py [--n-per-source 100]
(the variables are those of the arms and of eval_reasoning_text.py). Writes Logs/results/analyze_reasoning_module.json.
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import eval_reasoning_text as E  # noqa: E402  (std-lib only at import time)

V2_ARMS = ("trm2", "trm3", "trm3p")                 # fixed-depth recursion (trm3 and trm3p also read the question's tokens as context)
MODULE_ARMS = ("trm",) + V2_ARMS
THRESHOLDS = {"collapsed_steps": 2.5, "uses_depth_steps": 3.0, "near_identity": 0.05, "substantial": 0.30, "ce_gain": 0.02, "ce_gain_beyond": 0.01, "ce_loss_beyond": 0.02,
              "read_fraction": 0.5, "reward_margin": 0.01}


# =========================================================================== #
# The module's forward loop, replayed step by step
# =========================================================================== #
def unroll(expert, state, steps=None, act="trained"):
    """Replays ReasoningExpert.forward (no VAE, no external memory: the arms use neither) and returns what forward() does not:
         out      the state the decoder reads ('trained': the ACT-weighted average, exactly forward()'s; 'fixed': the state after the last step, halting off)
         hs       the state after every step that ran
         halt     the halting probability of every step that ran
         weights  the weight every step got in 'out' ('trained' only; they sum to 1)
         used     number of steps run, per row
    `steps` is the budget (default the expert's own). A test checks the 'trained' replay against forward() on random weights, and run() checks it on the real ones before measuring."""
    import torch
    if getattr(expert, "vae", None) is not None:
        raise ValueError("unroll replays the plain TRM module; the VAE variants are not replayed")
    steps = int(steps or expert.max_steps)
    B = state.size(0)
    ctx = expert.context_memory(state) if getattr(expert, "context_enabled", False) else None       # the question's tokens, when the block reads them (trm3, trm3p)
    h = state
    buffer, residual_stack, hs, halt, weights = [], [], [], [], []
    accumulated, remainder = state.new_zeros(B), state.new_ones(B)
    weighted = torch.zeros_like(state)
    halted = torch.zeros(B, dtype=torch.bool, device=state.device)
    used = state.new_zeros(B)
    for step in range(steps):
        h_prev = h
        memory = torch.cat([state] + ([ctx] if ctx is not None else []) + ([torch.cat(buffer, dim=1)] if buffer else []), dim=1)
        h = expert.trm(h, memory)
        residual = h - h_prev
        h = expert.bar(h, residual_stack)
        residual_stack.append(residual)
        buffer.append(h.mean(dim=1, keepdim=True))
        hs.append(h)
        p = expert.act(h)
        halt.append(p)
        if act == "fixed":
            used = used + 1
            continue
        active = (~halted).float()
        new_accum = accumulated + p * active
        halts_here = (new_accum >= 1.0 - expert.act.epsilon) & ~halted
        w = torch.where(halts_here | ((step == steps - 1) & ~halted), remainder, p * active)
        weighted = weighted + w.view(B, 1, 1) * h
        weights.append(w)
        used = used + active
        accumulated = torch.where(halts_here, torch.ones_like(accumulated), new_accum)
        remainder = 1.0 - accumulated
        halted = halted | halts_here
        if bool(halted.all()):
            break
    return {"out": hs[-1] if act == "fixed" else weighted, "hs": hs, "halt": halt, "weights": weights, "used": used}


def carry(out, state):
    """The routed state may carry the token memory of the decoder's optional token path; the module's output keeps it (reasoning_to_text._apply_reasoning does the same)."""
    memory = getattr(state, "token_memory", None)
    if memory is not None:
        out.token_memory = memory
    return out


def answer_ce(rt, text_expert, state, tgt):
    """Teacher-forced cross-entropy of the gold answer given `state`: the validation loss's own quantity (no label smoothing)."""
    import torch.nn.functional as F
    logits, _ = rt.teacher_forced_forward(text_expert, state, tgt[:, :-1])
    return float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=rt.PAD_ID))


def rel_change(a, b):
    """|b - a|_F / |a|_F for one [1, K, D] state pair."""
    return float((b - a).norm() / a.norm().clamp(min=1e-8))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def macro_of(rows, key):
    """Mean over sources of the per-source mean of rows[i][key] (rows with the key missing or None are skipped)."""
    by = {}
    for r in rows:
        if r.get(key) is not None:
            by.setdefault(r["source"], []).append(r[key])
    return mean(mean(v) for v in by.values())


def paired(rows, key_a, key_b):
    """(mean, low, high) of a - b over the rows that have both, resampling rows."""
    d = [r[key_a] - r[key_b] for r in rows if r.get(key_a) is not None and r.get(key_b) is not None]
    return E.bootstrap_ci(d) if d else (float("nan"),) * 3


# =========================================================================== #
# Readings
# =========================================================================== #
def verdicts(stats):
    """The five readings of the module docstring on a stats dict (see run() for its keys)."""
    T = THRESHOLDS
    v = {}
    s = stats.get("steps_mean")
    if s is not None:
        v["halting"] = {"mean_steps": s, "reading": "shallow" if s < T["collapsed_steps"] else ("uses_depth" if s >= T["uses_depth_steps"] else "partial")}
    c = stats.get("rel_change_mean")
    if c is not None:
        v["contribution"] = {"rel_change": c, "reading": "near_identity" if c < T["near_identity"] else ("substantial" if c >= T["substantial"] else "moderate")}
    ce = stats.get("ce_by_depth") or {}
    if ce.get(1) is not None and ce.get(4) is not None:
        beyond = [k for k in (6, 8) if ce.get(k) is not None and ce[k] <= ce[4] - T["ce_gain_beyond"]]
        v["depth"] = {"ce": {k: round(x, 4) for k, x in ce.items()}, "contributes_within_trained_depth": ce[1] - ce[4] >= T["ce_gain"],
                      "improves_beyond_trained_depth": bool(beyond), "degrades_beyond_trained_depth": ce.get(8) is not None and ce[8] >= ce[4] + T["ce_loss_beyond"]}
    g_dec, g_trm = stats.get("gap_dec"), stats.get("gap_trm")
    if g_dec is not None and g_trm is not None:
        v["read"] = {"gap_control_state": g_dec, "gap_module_output": g_trm, "module_output_is_read": g_trm >= T["read_fraction"] * g_dec}
    fg = stats.get("reward_vs_trained") or {}
    if fg:
        v["free_gain"] = {str(k): {"macro_diff": d[0], "ci": [d[1], d[2]], "gain": bool(d[0] >= T["reward_margin"] and d[1] > 0)} for k, d in fg.items()}
    return v


# =========================================================================== #
# The run
# =========================================================================== #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-per-source", type=int, default=100, help="rows per source for the cross-entropy measurements")
    p.add_argument("--n-reward-per-source", type=int, default=60, help="rows per source (the first of the above) for the generation reward by depth; 0 = skip")
    p.add_argument("--depths", default="1,2,3,4,6,8", help="steps for the cross-entropy by depth (must include 1 and 4 for the readings)")
    p.add_argument("--reward-depths", default="1,2,4,8")
    p.add_argument("--arms", default="dec,trm", help="dec = the control (the decoder reads the router's state), trm = the TRM arm (ACT), trm2 = the depth-trained arm (fixed-depth recursion, Round 12), trm3 / trm3p = trm2 with the question's tokens as context / the same with one step (Round 15)")
    p.add_argument("--tag", default="best", choices=["best", "latest"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    p.add_argument("--out", default=os.path.join(ROOT, "Logs", "results", "analyze_reasoning_module.json"))
    a = p.parse_args(argv)
    a.arms = a.arms.split(",")
    bad = [x for x in a.arms if x not in ("dec",) + MODULE_ARMS]
    if bad:
        p.error(f"unknown arm(s) {bad} (dec, {', '.join(MODULE_ARMS)})")
    a.depths = sorted({int(x) for x in a.depths.split(",") if x})
    a.reward_depths = sorted({int(x) for x in a.reward_depths.split(",") if x})
    return a


def run(args):
    import torch
    import reasoning_to_text as rt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if rt.MIX is None:
        raise SystemExit("set R2T_MIX=v3 (the arms' variables; see the docstring)")
    d_model = args.d_model or rt.HYPERPARAMS["global"]["d_model"]
    val = rt.load_rows(rt.VAL_DIR)
    rows = E.select_rows([r for r in val if r.get("image") is None and not r.get("text_replay")], args.n_per_source, args.seed)
    print(f"[analyze] {len(rows)} validation rows over {len({r['source'] for r in rows})} sources, {args.n_per_source} per source at most", flush=True)
    model = rt.build_model(device, d_model, rt.HYPERPARAMS["global"]["half_precision_encoder"])
    model.eval()
    text_expert = model.expert_registry.get_expert("text_output")
    module = model.expert_registry.get_expert("reasoning")
    codec = rt.SpmCodec(max_len=rt.HYPERPARAMS["global"]["max_target_len"])
    max_len = rt.HYPERPARAMS["global"]["max_target_len"]
    results = {"args": vars(args), "thresholds": THRESHOLDS, "n_rows": len(rows), "arms": {}}
    kmax = max(args.depths)

    for arm in args.arms:
        reg, uses_module = E.load_arm(rt, model, arm, args.tag, device, d_model)
        is_v2 = arm in V2_ARMS
        print(f"[analyze] arm {arm}: {os.path.basename(reg) if reg else 'no registry file'}" + (f" | fixed-depth recursion, evaluation depth {module.eval_depth}" if is_v2 else ""), flush=True)
        out_rows, started, prev_out = [], time.time(), {}
        with torch.no_grad():
            for i, r in enumerate(rows):
                _, state0 = rt.encode_to_state(model, r["input"], None)
                tgt = codec.encode_target(r["target"], device)
                rec = {"source": r["source"]}
                if uses_module:
                    tr = unroll(module, state0, steps=module.eval_depth, act="fixed") if is_v2 else unroll(module, state0)
                    if i < 3:                                                      # the replay must be the module's own forward, or nothing below means anything
                        real = rt._apply_reasoning(module, state0)
                        if not torch.allclose(tr["out"], real, atol=1e-4, rtol=1e-4):
                            raise SystemExit(f"the replay of the module's forward differs from the module's forward (max abs {float((tr['out'] - real).abs().max()):.2e}) on row {i}: "
                                             f"the module changed since this script was written; fix unroll() before trusting any number below")
                    out = carry(tr["out"], state0)
                    fx = unroll(module, state0, steps=kmax, act="fixed")
                    rec.update({"steps": float(tr["used"].mean()), "weights": [] if is_v2 else [float(w.mean()) for w in tr["weights"]], "halt": [] if is_v2 else [float(p.mean()) for p in tr["halt"]],
                                "rel_change": rel_change(state0, tr["out"]), "cos_pooled": float(torch.nn.functional.cosine_similarity(state0.mean(1), tr["out"].mean(1), dim=-1).mean()),
                                "norm_in": float(state0.norm(dim=-1).mean()), "norm_out": float(tr["out"].norm(dim=-1).mean()),
                                "step_change": [rel_change(a, b) for a, b in zip([state0] + fx["hs"][:-1], fx["hs"])]})
                    rec["ce"] = answer_ce(rt, text_expert, out, tgt)
                    rec["ce_skip"] = answer_ce(rt, text_expert, state0, tgt)         # the decoder reading the raw state, which it was not trained on in this arm
                    for k in args.depths:
                        rec[f"ce_k{k}"] = answer_ce(rt, text_expert, carry(fx["hs"][k - 1], state0), tgt)
                else:
                    out = state0
                    rec["ce"] = answer_ce(rt, text_expert, state0, tgt)
                partner = prev_out.get(r["source"])
                if partner is not None:
                    rec["ce_other"] = answer_ce(rt, text_expert, partner, tgt)
                prev_out[r["source"]] = out
                out_rows.append(rec)
                if (i + 1) % 200 == 0:
                    print(f"[analyze] {arm}: {i + 1}/{len(rows)} rows, {(i + 1) / (time.time() - started):.1f} rows/s", flush=True)
        a = {"file": os.path.basename(reg) if reg else None, "ce": macro_of(out_rows, "ce"), "ce_other": macro_of(out_rows, "ce_other")}
        a["gap"] = a["ce_other"] - macro_of([r for r in out_rows if r.get("ce_other") is not None], "ce")
        a["gap_ci"] = paired(out_rows, "ce_other", "ce")
        if uses_module:
            used = [r["steps"] for r in out_rows]
            a["steps_mean"] = mean(used)
            a["steps_hist"] = {str(k): sum(1 for u in used if round(u) == k) / len(used) for k in range(1, module.max_steps + 1)}
            a["steps_by_source"] = {s: mean(r["steps"] for r in out_rows if r["source"] == s) for s in sorted({r["source"] for r in out_rows})}
            width = max((len(r["weights"]) for r in out_rows), default=0)
            a["weights_mean"] = [mean(r["weights"][j] if j < len(r["weights"]) else 0.0 for r in out_rows) for j in range(width)]
            a["halt_mean"] = [mean(r["halt"][j] for r in out_rows if j < len(r["halt"])) for j in range(max((len(r["halt"]) for r in out_rows), default=0))]
            a["rel_change_mean"] = mean(r["rel_change"] for r in out_rows)
            a["cos_pooled_mean"] = mean(r["cos_pooled"] for r in out_rows)
            a["norm_in"], a["norm_out"] = mean(r["norm_in"] for r in out_rows), mean(r["norm_out"] for r in out_rows)
            a["step_change_mean"] = [mean(r["step_change"][j] for r in out_rows) for j in range(kmax)]
            a["ce_skip"] = macro_of(out_rows, "ce_skip")
            a["ce_by_depth"] = {str(k): macro_of(out_rows, f"ce_k{k}") for k in args.depths}
            a["ce_by_depth_vs_trained"] = {str(k): paired(out_rows, f"ce_k{k}", "ce") for k in args.depths}
            src = rt.encode_to_state(model, rows[0]["input"], None)[1]
            probe = src.detach().clone().requires_grad_(True)                                  # is the ponder term of the loss differentiable?
            with torch.enable_grad():
                module(probe, context=getattr(src, "context_tokens", None))                    # a clone drops the attached context tokens: hand them over explicitly
            a["ponder_term_has_gradient"] = bool(module.last_ponder_cost_raw.requires_grad)
        results["arms"][arm] = a
        print(f"[analyze] {arm}: answer CE {a['ce']:.4f} | with another question's state {a['ce_other']:.4f} | gap {a['gap']:.4f}", flush=True)

    module_arms = [a for a in args.arms if a in MODULE_ARMS]
    module_arm = module_arms[-1] if module_arms else "trm"                     # the arm the readings below are about: the last module arm asked for
    results["module_arm"], results["module_arms"] = module_arm, module_arms
    sub, seen = [], {}
    for r in rows:
        seen[r["source"]] = seen.get(r["source"], 0) + 1
        if seen[r["source"]] <= args.n_reward_per_source:
            sub.append(r)
    for arm in module_arms:
        trm_ = results["arms"][arm]
        if args.n_reward_per_source <= 0:
            break
        rec_by_depth = {}
        E.load_arm(rt, model, arm, args.tag, device, d_model)
        started = time.time()
        with torch.no_grad():
            for setting in ["trained"] + list(args.reward_depths):
                by_source = {}
                for r in sub:
                    _, state0 = rt.encode_to_state(model, r["input"], None)
                    state = rt._apply_reasoning(module, state0) if setting == "trained" else carry(unroll(module, state0, steps=setting, act="fixed")["out"], state0)
                    gen, _ = text_expert.forward(state, max_length=max_len, top_k=1)
                    reward = float(rt.compute_reward_metric(r["source"], gen[0] if gen else "", r["target"], r.get("aux", "")))
                    by_source.setdefault(r["source"], []).append(reward)
                rec_by_depth[setting] = by_source
                print(f"[analyze] {arm} reward {str(setting):8s} macro {E.macro(by_source):.4f} ({len(sub)} rows, {time.time() - started:.0f}s)", flush=True)
        trm_["reward_macro"] = {str(k): E.macro(v) for k, v in rec_by_depth.items()}
        trm_["reward_by_source"] = {str(k): {s_: mean(x) for s_, x in v.items()} for k, v in rec_by_depth.items()}
        trm_["reward_vs_trained"] = {k: E.paired_macro_ci(rec_by_depth[k], rec_by_depth["trained"]) for k in args.reward_depths}
    trm = results["arms"].get(module_arm)

    stats = {}
    if trm is not None:
        stats.update({"rel_change_mean": trm["rel_change_mean"], "ce_by_depth": {int(k): x for k, x in trm["ce_by_depth"].items()},
                      "reward_vs_trained": trm.get("reward_vs_trained"), "gap_trm": trm["gap"]})
        if module_arm == "trm":                                              # a fixed-depth arm has no halting to read
            stats["steps_mean"] = trm["steps_mean"]
    if "dec" in results["arms"]:
        stats["gap_dec"] = results["arms"]["dec"]["gap"]
    results["verdicts"] = verdicts(stats)
    report(results)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, (int, float)) else str(x))
        print(f"[analyze] results -> {args.out}")
    return results


def report_module(arm, trm):
    v2 = arm in V2_ARMS
    print(f"\n########## module arm {arm} ##########")
    if v2:
        print(f"=== A. depth: fixed at {trm['steps_mean']:.0f} steps in this evaluation (no halting in the path) ===")
    else:
        print("=== A. steps used (ACT, budget 4) ===")
        print(f"  mean {trm['steps_mean']:.2f} | share of rows by steps {json.dumps({k: round(v, 3) for k, v in trm['steps_hist'].items()})}")
        print(f"  mean weight of each step in the output {[round(w, 3) for w in trm['weights_mean']]} | mean halting probability per step {[round(p, 3) for p in trm['halt_mean']]}")
        print(f"  steps by source {json.dumps({s: round(x, 2) for s, x in trm['steps_by_source'].items()})}")
    print(f"  the ponder term of the loss has a gradient: {trm['ponder_term_has_gradient']}")
    print("\n=== B. contribution ===")
    print(f"  |output - input| / |input| {trm['rel_change_mean']:.3f} | cosine of the mean-pooled input and output {trm['cos_pooled_mean']:.3f} | mean token norm in {trm['norm_in']:.2f}, out {trm['norm_out']:.2f}")
    print(f"  relative change from step to step {[round(x, 3) for x in trm['step_change_mean']]}")
    print("\n=== C. the decoder's answer CE when it reads the state after K steps (halting off) ===")
    print(f"  trained arm ({'the state after ' + str(round(trm['steps_mean'])) + ' steps' if v2 else 'ACT-weighted output'}) {trm['ce']:.4f} | raw router state (module skipped) {trm['ce_skip']:.4f}")
    for k, x in trm["ce_by_depth"].items():
        d = trm["ce_by_depth_vs_trained"][k]
        print(f"  K = {k:>2s}: {x:.4f}   (minus trained {d[0]:+.4f}, 95% [{d[1]:+.4f}, {d[2]:+.4f}])")
    if "reward_macro" in trm:
        print("\n=== E. generation reward by number of steps (macro) ===")
        for k, x in trm["reward_macro"].items():
            d = trm["reward_vs_trained"].get(int(k)) if k != "trained" else None
            print(f"  {k:>8s}: {x:.4f}" + (f"   (minus trained {d[0]:+.4f}, 95% [{d[1]:+.4f}, {d[2]:+.4f}])" if d else ""))


def report(res):
    arms = res["arms"]
    print("\n=== the decoder's answer cross-entropy (macro over sources) ===")
    for arm, a in arms.items():
        print(f"  {arm:5s} reads {'the module output' if arm in MODULE_ARMS else 'the router state'}: CE {a['ce']:.4f} | with another question's state {a['ce_other']:.4f} | gap {a['gap']:.4f} "
              f"(95% [{a['gap_ci'][1]:.4f}, {a['gap_ci'][2]:.4f}])")
    for arm in res.get("module_arms") or ([res["module_arm"]] if res.get("module_arm") in arms else []):
        report_module(arm, arms[arm])
    print("\n=== readings of the arm " + str(res.get("module_arm")) + " (thresholds written before the results; see the docstring) ===")
    for k, x in res["verdicts"].items():
        print(f"  {k:13s} {json.dumps(x, default=lambda y: round(float(y), 4))}")


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
