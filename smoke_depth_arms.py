"""
GPU smoke test of the depth-trained arms (trm2_text, trm3_text, trm3p_text) before their 15-hour training job (Logs/CHANGELOG_reasoning_to_text.md Round 16).

Why it exists: job 4938228 (trm3_text) died on all six ranks one minute after it started ("Tensors must be CUDA and dense" in broadcast_parameters): the block's new context parameters
were created on the CPU after the model had been moved to the GPU. Every CPU test passed. This script runs what such a job does first, on the device the job will use, on a few real rows,
writes nothing (weights/ and the gate records are only read) and takes a few minutes on one GPU:

  device    every parameter is on the target device and dense, in one dtype class; broadcast_parameters' own precondition (CUDA and dense) holds for every one
  data      real validation rows of the phase's sources, through the script's own loaders
  forward   encode_to_state gives the block its context (trm3, trm3p) and a state without it reaches the decoder; the block runs a depth inside the phase's range
  loss      the task loss, the deep-supervision term (where the phase has one) and the whole loss are finite
  gradients reach the block, its context path (trm3, trm3p), combine, router and the decoder, and no frozen encoder
  step      an optimizer step changes the block's weights and the next loss is finite
  eval      validation mode runs the evaluation depth, a greedy generation and the reward work
  report    peak GPU memory and seconds per row (an estimate of the training rate per rank)

    sbatch smoke_depth_arms.sh trm3_text            # or trm2_text, trm3p_text
The last line says ALL CHECKS OK or FAILED: [...]; the exit status is 1 on any failure.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("STAGE_GATES", "off")
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=6, help="validation rows to train on (spread over the sources)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    return p.parse_args(argv)


def run(args):
    import torch
    import reasoning_to_text as rt

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    phase = rt.PHASE
    cfg = rt.PHASES[phase]
    if cfg.get("recursion") != "v2":
        raise SystemExit(f"phase {phase} is not one of the depth-trained arms (trm2_text, trm3_text, trm3p_text): set R2T_PHASE")
    problems, notes = [], []

    def check(name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            problems.append(name)

    print(f"[smoke] phase {phase} | device {device} | selector {rt.SELECTOR} | start weights {rt.INIT_PREFIX}", flush=True)
    d_model = args.d_model or rt.HYPERPARAMS["global"]["d_model"]
    model = rt.build_model(device, d_model, rt.HYPERPARAMS["global"]["half_precision_encoder"])
    expert = model.expert_registry.get_expert("reasoning")
    text_output = model.expert_registry.get_expert("text_output")
    want_context = cfg.get("context") == "tokens"
    (lo, hi), ev = cfg.get("depth") or (rt.TRM_DEPTH, rt.TRM_EVAL_DEPTH)

    print("device", flush=True)
    devs = {p.device.type for p in model.parameters()}
    check("every parameter is on the target device", devs == {torch.device(device).type}, str(devs))
    bad = [n for n, p in model.named_parameters() if p.device.type != torch.device(device).type or p.is_sparse]
    check("broadcast_parameters' precondition (on the device, dense) holds for every parameter", not bad, ", ".join(bad[:5]))
    ctx_names = [n for n, _ in expert.named_parameters() if n.startswith("ctx_")]
    check("the block has its context parameters exactly when the phase gives it context", bool(ctx_names) == want_context, str(ctx_names))
    check("recursion settings of the phase", expert.depth_mode == "fixed" and tuple(expert.train_depth) == (lo, hi) and expert.eval_depth == ev,
          f"{expert.depth_mode} {expert.train_depth} eval {expert.eval_depth}")

    print("data", flush=True)
    val = rt.load_rows(rt.VAL_DIR)
    pool = [r for r in val if r.get("image") is None and not r.get("text_replay")]
    by = {}
    for r in pool:
        by.setdefault(r["source"], []).append(r)
    rows = []
    for k in range(args.rows):                                           # round-robin over the sources, so that a short smoke still touches several
        for s in sorted(by):
            if len(rows) < args.rows and k < len(by[s]):
                rows.append(by[s][k])
    check("validation rows found", len(rows) == args.rows, f"{len(rows)} rows of {len({r['source'] for r in rows})} sources")

    gcfg, coefs = rt.HYPERPARAMS["global"], rt.HYPERPARAMS["reward"]
    codec = rt.RowCodec(gcfg["max_target_len"], caps={})
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    expert.keep_step_states = True
    expert.train()
    text_output.train()
    before = {n: p.detach().clone() for n, p in expert.named_parameters()}
    frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    losses, depths, secs, ds_terms = [], [], [], []
    grads_ok = {"block": True, "context": True, "combine": True, "router": True, "decoder": True}
    frozen_got_grad = False
    ctx_seen, ctx_leak = [], []
    print("forward / loss / gradients", flush=True)
    for i, r in enumerate(rows):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        route_vec, state = rt.encode_to_state(model, r["input"], None)
        ctx_seen.append(hasattr(state, "context_tokens"))
        refined = rt._apply_reasoning(expert, state)
        ctx_leak.append(hasattr(refined, "context_tokens") or hasattr(refined, "token_memory"))
        depths.append(expert.last_depth)
        loss, ce = rt.compute_task_loss(model, model.expert_registry, refined, route_vec, r["target"], codec.for_row(r), device, coefs, 0.0, True)
        ds = rt.deep_supervision_loss(text_output, expert.last_step_states, refined, r["target"], codec.for_row(r), device, 0.0)
        if ds is not None:
            ds_terms.append(float(ds))
            loss = loss + rt.DEEP_SUP_COEF * ds
        loss.backward()
        losses.append(float(loss))
        grad = lambda mod: any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0 for p in mod.parameters())
        grads_ok["block"] &= grad(expert.trm)
        if want_context:
            grads_ok["context"] &= grad(expert.ctx_proj) and expert.ctx_type.grad is not None
        grads_ok["combine"] &= grad(model.combine)
        grads_ok["router"] &= grad(model.router)
        grads_ok["decoder"] &= grad(text_output)
        frozen_got_grad |= any(p.grad is not None for _, p in frozen)
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        secs.append(time.time() - t0)
    check("every row reached the block with the context it needs", all(ctx_seen) == want_context and (any(ctx_seen) == want_context), f"context on {sum(ctx_seen)} of {len(rows)} rows")
    check("the state handed to the decoder carries neither the context nor a token memory", not any(ctx_leak))
    check("the block ran a depth inside the phase's range", all(lo <= d <= hi for d in depths), str(depths))
    check("the losses are finite", all(l == l and abs(l) < 1e6 for l in losses), str([round(l, 3) for l in losses]))
    if hi >= 2:
        check("the deep-supervision term ran and is finite", bool(ds_terms) and all(d == d for d in ds_terms), f"{len(ds_terms)} terms")
    for part, ok in grads_ok.items():
        if part == "context" and not want_context:
            continue
        check(f"gradients reach the {part}", ok)
    check("no frozen encoder received a gradient", not frozen_got_grad)
    moved = any(not torch.equal(before[n], p.detach()) for n, p in expert.named_parameters() if p.requires_grad)
    check("the optimizer steps changed the block's weights", moved)

    print("eval", flush=True)
    model.eval()
    with torch.no_grad():
        r = rows[0]
        _, st = rt._reasoned_state(model, r["input"], None, True)
        check("validation mode runs the evaluation depth", expert.last_depth == ev, f"{expert.last_depth} (expected {ev})")
        gen, _ = text_output.forward(st, max_length=gcfg["max_target_len"], top_k=1)
        reward = float(rt.compute_reward_metric(r["source"], gen[0] if gen else "", r["target"], r.get("aux", "")))
        check("greedy generation and the reward work", 0.0 <= reward <= 1.0, f"reward {reward:.2f}, output {rt.display_text(gen[0] if gen else '')[:60]!r}")
    per_row = sum(secs[1:]) / max(1, len(secs) - 1)
    notes.append(f"seconds per row (forward, backward, step; the first row warms up and is left out): {per_row:.2f} -> about {1.0 / max(per_row, 1e-9):.1f} rows/s per rank, "
                 f"{6.0 / max(per_row, 1e-9):.0f} rows/s on 6 GPUs before the evaluations, replay rows and sampled generations the real stage adds")
    if device == "cuda":
        notes.append(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
    print("report", flush=True)
    for n in notes:
        print("  " + n, flush=True)
    print("ALL CHECKS OK" if not problems else f"FAILED: {problems}", flush=True)
    return 0 if not problems else 1


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
