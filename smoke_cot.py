"""
GPU smoke test and FIT TEST of the chain-of-thought arm, before its long job (Logs/REASONING_COT_DESIGN.md). Writes nothing.

  plumbing  the cot_text model on the device: fixed loop, context, guide path; every parameter on the device and dense; a training row through answer loss, thought loss and a guide;
            gradients reach the block (its guide path too), combine, router and decoder and no frozen encoder
  speed     the time of a training row with and without the thought terms (how much longer than the earlier arms the run will be)
  fit       a handful of real rows with worked solutions, trained on their own for a few hundred steps, then read back: can this model learn a thought per step, say different things at
            different steps, and follow a guide at all? If not, the long job would be wasted.
            Passing: ROUGE-L of the thoughts with their own headlines >= 0.6 and at least 0.3 above another row's; consecutive steps differ in >= half; step 1 guided with another row's
            headline follows it in >= half the rows.
            It trains the way the arm does: the arm's optimizer (tuned rates, the decoder at its own lower rate), warmup, the anti-collapse term on every batch, no gradient clipping,
            guides, counter-guides and the skip of non-finite updates. The schedule is that of a run four times as long, so the rate stays near the tuned one.
            ONE DIFFERENCE: the counter-guide sentences come from the fitted rows themselves (the arm draws them from all training rows). A dozen rows can show that a guide is
            obeyed over the question, not that a sentence never trained on can be copied; that is measured during the arm (guide_followed) and by eval_cot (C4).

    sbatch smoke_cot.sh           (about 20 minutes on one GPU)
The last line says ALL CHECKS OK or FAILED: [...]; the exit status is 1 on any failure.
"""
import argparse
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit-rows", type=int, default=12)
    p.add_argument("--fit-steps", type=int, default=600)
    p.add_argument("--fit-batch", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    return p.parse_args(argv)


def pick_rows(rt, rows, sp, n, seed=0):
    """n rows with a worked solution, spread over sources, whose first headlines all differ."""
    rng = random.Random(seed)
    by_source = {}
    for r in rows:
        if r.get("trajectory") and r.get("image") is None and len(r["input"]) < 500:
            by_source.setdefault(r["source"], []).append(r)
    for v in by_source.values():
        rng.shuffle(v)
    out, seen = [], set()
    while len(out) < n and any(by_source.values()):
        for source in sorted(by_source):
            while by_source[source]:
                r = by_source[source].pop()
                t = rt.thought_targets(r, rt.COT_STEPS - 1, sp)
                if t and t[0][2] not in seen:
                    seen.add(t[0][2])
                    out.append(r)
                    break
            if len(out) >= n:
                break
    return out


def run(args):
    import torch
    import cot_trace
    import reasoning_to_text as rt

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    problems = []

    def check(name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            problems.append(name)

    if rt.PHASE != "cot_text":
        raise SystemExit("set R2T_MIX=v3 R2T_PHASE=cot_text (smoke_cot.sh does)")
    gcfg, coefs = rt.HYPERPARAMS["global"], rt.HYPERPARAMS["reward"]
    d_model = args.d_model or gcfg["d_model"]
    print(f"[smoke_cot] device {device} | {rt.COT_STEPS} steps | thought tokens <= {rt.COT_THOUGHT_TOKENS} | thought weight {rt.COT_THOUGHT_COEF} | guide probability {rt.COT_GUIDE_PROB} | "
          f"counter-guide probability {rt.COT_COUNTER_PROB}", flush=True)
    print("plumbing", flush=True)
    model = rt.build_model(device, d_model, gcfg["half_precision_encoder"])
    block = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")
    check("the block runs a fixed loop of R2T_COT_STEPS steps", block.depth_mode == "fixed" and block.eval_depth == rt.COT_STEPS and tuple(block.train_depth) == (rt.COT_STEPS, rt.COT_STEPS),
          f"{block.depth_mode} {block.train_depth} {block.eval_depth}")
    check("the question's tokens are context and the guide path exists", block.context_enabled and block.guidance_enabled)
    bad = [n for n, p in model.named_parameters() if p.device.type != torch.device(device).type or p.is_sparse]
    check("every parameter is on the device and dense (broadcast_parameters' precondition)", not bad, ", ".join(bad[:5]))
    codec = rt.SpmCodec(max_len=gcfg["max_target_len"])
    train_rows = rt.load_rows(rt.TRAIN_DIR)
    rows = pick_rows(rt, train_rows, codec.sp, args.fit_rows)
    with_solution = sum(bool(r.get("trajectory")) for r in train_rows)
    check("rows with worked solutions exist", len(rows) == args.fit_rows, f"{with_solution} of {len(train_rows)} training rows have one")
    if len(rows) < 2:
        print(f"FAILED: {problems}", flush=True)
        return 1

    def row_loss(r, rng, thoughts_on=True, force_guide=False, counter=None):
        """The arm's supervised loss on one row. `counter`: run the counter-guided pass or not; None draws it with R2T_COT_COUNTER_PROB as the training loop does."""
        thoughts = rt.thought_targets(r, rt.COT_STEPS - 1, codec.sp)
        route_vec, routed = rt.encode_to_state(model, r["input"], None)
        if force_guide:
            block.set_step_guides([rt.guide_features(model, thoughts[0][2])] + [None] * (rt.COT_STEPS - 1))
        else:
            guides = rt.training_guides(model, thoughts, rng)
            if guides:
                block.set_step_guides(guides)
        block.keep_step_states = True
        state = rt._apply_reasoning(block, routed)
        loss, ce = rt.compute_task_loss(model, model.expert_registry, state, route_vec, r["target"], codec, device, coefs, 0.0, True)
        t_ce = None
        if thoughts_on:
            t_loss = rt.thought_loss(expert, block.last_step_states, thoughts, state, device)
            loss, t_ce = loss + rt.COT_THOUGHT_COEF * t_loss, float(t_loss)
            if rng.random() < rt.COT_COUNTER_PROB if counter is None else counter:
                told = rt.counter_guide_loss(model, expert, routed, thoughts, rows, rng, codec.sp, device)       # from the fitted rows: see the docstring
                if told is not None:
                    loss = loss + rt.COT_THOUGHT_COEF * told
        return loss, ce, t_ce

    model.train()
    rng = random.Random(0)
    loss, ce, t_ce = row_loss(rows[0], rng, force_guide=True, counter=False)
    check("the state of every step is kept", block.last_step_states is not None and len(block.last_step_states) == rt.COT_STEPS)
    loss.backward()
    has = lambda mod: any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0 for p in mod.parameters())
    check("losses are finite", ce == ce and t_ce == t_ce, f"answer CE {ce:.3f}, thought CE {t_ce:.3f}")
    for name, mod in (("block", block), ("combine", model.combine), ("router", model.router), ("decoder", expert)):
        check(f"gradients reach the {name}", has(mod))
    check("gradients reach the guide path", block.guide_proj.weight.grad is not None and float(block.guide_proj.weight.grad.abs().sum()) > 0)
    check("no frozen encoder received a gradient", not any(p.grad is not None for p in model.parameters() if not p.requires_grad))
    model.zero_grad(set_to_none=True)

    print("speed", flush=True)
    timed = {}
    for thoughts_on in (False, True):
        t0, n = time.time(), 0
        for i, r in enumerate(rows[:6]):
            row_loss(r, rng, thoughts_on=thoughts_on, counter=int((i + 1) * rt.COT_COUNTER_PROB) > int(i * rt.COT_COUNTER_PROB))[0].backward()
            model.zero_grad(set_to_none=True)
            n += 1
        if device == "cuda":
            torch.cuda.synchronize()
        timed[thoughts_on] = (time.time() - t0) / n
    print(f"  a supervised row: {timed[False]:.2f} s without the thought terms, {timed[True]:.2f} s with them (x{timed[True] / max(1e-9, timed[False]):.2f}); the trm3 arm took about 12.6 h, "
          f"so expect roughly {12.6 * timed[True] / max(1e-9, timed[False]):.0f} h at most on 6 GPUs", flush=True)

    print(f"fit: {len(rows)} rows, {args.fit_steps} steps of {args.fit_batch}", flush=True)
    hp = rt.load_best_hparams()                  # the arm's tuned rates (R2T_OVERRIDES included, as smoke_cot.sh sets them)
    warmup = max(1, args.fit_steps // 24)
    opt = rt._build_optimizer(model, block, hp, False)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rt.make_lr_lambda(warmup, args.fit_steps * 4, hp.get("lr_min_scale", 0.1)))
    print(f"  learning rate {hp['learning_rate']:.3g} (decoder x{rt.HYPERPARAMS['decoder_lr_scale']}), warmup {warmup} steps, anti-collapse weight {coefs['koleo_coef']}", flush=True)
    guard = rt.StepGuard()
    model.train()
    for step in range(1, args.fit_steps + 1):
        opt.zero_grad()
        ces, tces = [], []
        batch = [rows[rng.randrange(len(rows))] for _ in range(args.fit_batch)]
        for r in batch:
            loss, ce, t_ce = row_loss(r, rng)
            (loss / args.fit_batch).backward()
            ces.append(ce)
            tces.append(t_ce)
        pooled = torch.stack([rt.encode_to_state(model, r["input"], None)[1].mean(dim=1).squeeze(0) for r in batch], dim=0)
        (coefs["koleo_coef"] * rt.koleo_loss(pooled)).backward()
        if guard.ok(model.parameters(), f"fit step {step}"):
            opt.step()
        schedule.step()
        if step == 1 or step % max(1, args.fit_steps // 12) == 0:
            print(f"  step {step:4d}: answer CE {sum(ces) / len(ces):.3f} | thought CE {sum(tces) / len(tces):.3f}", flush=True)

    model.eval()
    sp = codec.sp
    got = []
    for i, r in enumerate(rows):
        targets = [t[2] for t in rt.thought_targets(r, rt.COT_STEPS - 1, sp)]
        other = [t[2] for t in rt.thought_targets(rows[(i + 1) % len(rows)], rt.COT_STEPS - 1, sp)]
        got.append((r, targets, other, cot_trace.trace(model, r["input"], raw=True), cot_trace.trace(model, r["input"], guides={1: other[0]}, raw=True),
                    cot_trace.trace(model, r["input"], guides={1: targets[0]}, raw=True)))
    mean = lambda v: sum(v) / max(1, len(v))
    own = mean([rt.rouge_l_f1(t, g[1][k]) for g in got for k, t in enumerate(g[3]["thoughts"])])
    oth = mean([rt.rouge_l_f1(t, g[2][k]) for g in got for k, t in enumerate(g[3]["thoughts"])])
    pairs = [(g[3]["thoughts"][k], g[3]["thoughts"][k + 1]) for g in got for k in range(rt.COT_STEPS - 2) if g[1][k] != g[1][k + 1]]
    distinct = mean([a != b for a, b in pairs]) if pairs else None
    followed = mean([rt.rouge_l_f1(g[4]["thoughts"][0], g[2][0]) > rt.rouge_l_f1(g[4]["thoughts"][0], g[1][0]) for g in got])
    moved = mean([g[4]["answer"] != g[3]["answer"] for g in got]) - mean([g[5]["answer"] != g[3]["answer"] for g in got])
    reward = mean([float(rt.compute_reward_metric(g[0]["source"], g[3]["answer"], g[0]["target"], g[0].get("aux", ""))) for g in got])
    print("examples (rows the model was just fitted on)", flush=True)
    for r, targets, other, plain, guided, _ in got[:3]:
        print(f"  Q: {rt.display_text(r['input'])[:130]}")
        for k, t in enumerate(plain["thoughts"]):
            print(f"     thought {k + 1}: {rt.display_text(t)[:100]!r}   (target {rt.display_text(targets[k])[:60]!r})")
        print(f"     answer: {rt.display_text(plain['answer'])[:60]!r} (target {rt.display_text(r['target'])[:40]!r})")
        print(f"     guided with {rt.display_text(other[0])[:60]!r} -> thought 1: {rt.display_text(guided['thoughts'][0])[:80]!r}, answer {rt.display_text(guided['answer'])[:40]!r}")
    print("fit results", flush=True)
    print(f"  information: {guard.skipped} of {args.fit_steps} optimizer steps were skipped for a non-finite gradient", flush=True)
    check("the thoughts are learned: ROUGE own >= 0.6", own >= 0.6, f"{own:.3f}")
    check("and they are about their own row: own minus another row's >= 0.3", own - oth >= 0.3, f"{own - oth:+.3f} (another row's {oth:.3f})")
    check("consecutive steps say different things in at least half", distinct is None or distinct >= 0.5, "n/a" if distinct is None else f"{distinct:.2f}")
    check("a guide is followed: step 1 reads like the injected text in at least half the rows", followed >= 0.5, f"{followed:.2f}")
    print(f"  information: answer reward on the fitted rows {reward:.3f}; the answer moves more under another row's guide than under its own by {moved:+.2f} (reading C5 of the design)", flush=True)
    if device == "cuda":
        print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    print("ALL CHECKS OK" if not problems else f"FAILED: {problems}", flush=True)
    return 0 if not problems else 1


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
