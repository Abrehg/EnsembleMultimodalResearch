"""
GPU smoke test of the text-only RL phase (rl_text) before its job (Logs/CHANGELOG_reasoning_to_text.md Round 17). The RL stage has never run on a GPU; the last new stage that was
submitted on the strength of CPU tests alone (trm3_text) died one minute in on a CPU/GPU mismatch (job 4938228). This runs, on the device the job will use, what the job's first minutes do,
with the stage gates ENFORCED as in the real run (a missing 'reasoning_text' gate, or 'cot_readout' for R2T_ARCH=cot, stops here, not in the job), reads only, and writes nothing:

  setup     the phase continues from the text arm (R2T_RL_TEXT_FROM=arm, R2T_ARCH), needs no OCR encoder, the block keeps the arm's own form (no VAE for the TRM arm; the fixed loop with
            steering for the chain of thought), every parameter is on the device and dense (broadcast_parameters' precondition), the encoders are frozen
  data      real rows of the RL sets (they must have been built: reasoning_prepare_data.sh), no image among them; for the chain of thought also the rows with worked solutions
  iteration  the loop of reasoning_rl on a few rows: encode, the block, a sampled generation with its log-probability, the reward, the REINFORCE loss and the anti-collapse term, backward
            (for the chain of thought then the supervised answer + thought rows, by the function the stage itself calls), an optimizer step: rewards in [0, 1], finite loss, gradients reach
            the decoder, the block, combine and router and no frozen encoder, the decoder's weights change
  report    seconds per iteration and peak GPU memory

    sbatch smoke_rl_text.sh                         # R2T_ARCH=trm by default
    R2T_ARCH=cot sbatch smoke_rl_text.sh            # on the chain of thought
The last line says ALL CHECKS OK or FAILED: [...]; the exit status is 1 on any failure.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--batch", type=int, default=4, help="rows per iteration")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--d-model", type=int, default=None, help="tests only")
    return p.parse_args(argv)


def run(args):
    import random
    import torch
    import reasoning_to_text as rt

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    problems = []

    def check(name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            problems.append(name)

    if rt.PHASE != "rl_text":
        raise SystemExit(f"this smoke is for the phase rl_text, not {rt.PHASE}: set R2T_PHASE=rl_text")
    print(f"[smoke] phase {rt.PHASE} | device {device} | architecture {rt.ARCH} | continues from {rt.PHASE_CFG['predecessor']} | selector {rt.SELECTOR} | rl_text_from {rt.RL_TEXT_FROM}", flush=True)
    print("setup", flush=True)
    readout = bool(rt.PHASE_CFG.get("readout"))
    check("the phase continues from the text arm, not from the OCR phase", rt.RL_TEXT_FROM == "arm" and rt.PHASE_CFG["predecessor"] in ("trm_text", "trmvae_text", "cot_text"),
          f"predecessor {rt.PHASE_CFG['predecessor']}, R2T_RL_TEXT_FROM={rt.RL_TEXT_FROM}")
    check("no OCR or vision encoder is needed", rt.phase_modalities("rl_text") == {"text"}, str(sorted(rt.phase_modalities("rl_text"))))
    gcfg = rt.HYPERPARAMS["global"]
    d_model = args.d_model or gcfg["d_model"]
    model = rt.build_model(device, d_model, gcfg["half_precision_encoder"])          # real frozen text encoder, the arm's weights; the stage gates are enforced here as in the job
    reasoning = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")
    want_vae = bool(rt.PHASE_CFG.get("vae"))
    check("the block has a VAE exactly when the chosen architecture has one", (reasoning.vae is not None) == want_vae, f"vae {reasoning.vae is not None}, architecture {rt.ARCH}")
    if readout:
        check("the block runs the form of the arm (the fixed loop of the chain of thought, with context and steering)",
              reasoning.depth_mode == "fixed" and reasoning.eval_depth == rt.COT_STEPS and reasoning.context_enabled and reasoning.guidance_enabled,
              f"{reasoning.depth_mode}, {reasoning.eval_depth} steps, context {reasoning.context_enabled}, steering {reasoning.guidance_enabled}")
    else:
        check("the block runs the form of the arm (the ACT loop, no fixed-depth recursion)", reasoning.depth_mode == "act", reasoning.depth_mode)
    bad = [n for n, p in model.named_parameters() if p.device.type != torch.device(device).type or p.is_sparse]
    check("every parameter is on the device and dense (broadcast_parameters' precondition)", not bad, ", ".join(bad[:5]))

    print("data", flush=True)
    try:
        rows = rt.load_rows(rt.TRAIN_DIR)
        why = f"{len(rows)} rows, sources {sorted({r['source'] for r in rows})[:6]}"
    except Exception as e:                                       # the sets are downloaded by their own job, never on this node
        rows, why = [], f"{type(e).__name__}: {str(e)[:160]}; build them: R2T_MIX=v3 R2T_PHASE=rl_text sbatch reasoning_prepare_data.sh"
    check("the RL rows exist (built by reasoning_prepare_data.sh)", len(rows) > 0, why)
    check("no row has an image", not any(r.get("image") is not None for r in rows))
    worked = []
    if readout and rt.COT_RL_COEF > 0:
        try:
            worked = rt.cot_readout_rows()
            why = f"{len(worked)} rows"
        except Exception as e:
            why = f"{type(e).__name__}: {str(e)[:160]}; build them: R2T_MIX=v3 R2T_PHASE=cot_text sbatch reasoning_prepare_data.sh"
        check("rows with worked solutions exist (they keep the readout alive during RL)", len(worked) > 0, why)
        if not worked:
            rows = []
    if not rows:
        print(f"FAILED: {problems}", flush=True)
        return 1

    print("iterations", flush=True)
    rl_cfg = rt.HYPERPARAMS["rl"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=rl_cfg["learning_rate"])
    frozen = [p for p in model.parameters() if not p.requires_grad]
    before = {n: p.detach().clone() for n, p in expert.named_parameters()}
    rng = random.Random(0)
    codec = rt.SpmCodec(max_len=gcfg["max_target_len"])
    baseline, secs, readout_losses = 0.0, [], []
    all_rewards, grads_ok, frozen_grad, losses = [], {"decoder": True, "block": True, "combine": True, "router": True}, False, []
    model.train()
    for it in range(args.iters):
        t0 = time.time()
        opt.zero_grad()
        rewards, logprobs, pooled = [], [], []
        for _ in range(args.batch):
            row = rows[rng.randrange(len(rows))]
            _, raw_state = rt.encode_to_state(model, row["input"], None)
            pooled.append(raw_state.mean(dim=1).squeeze(0))
            state = rt._apply_reasoning(reasoning, raw_state) if rt.row_needs_reasoning(row) else raw_state
            gen, _, logprob = expert.forward(state, max_length=gcfg["max_target_len"], return_logprob=True)
            rewards.append(float(rt.compute_reward_metric(row["source"], gen[0] if gen else "", row["target"], row.get("aux", ""))))
            logprobs.append(logprob)
        r_t = torch.tensor(rewards, device=device, dtype=torch.float32)
        lp = torch.cat(logprobs)
        pg = -((r_t - baseline).detach() * lp).mean()
        koleo = rt.koleo_loss(torch.stack(pooled, dim=0))
        total = pg + rl_cfg["koleo_coef"] * koleo
        total.backward()
        losses.append(float(total))
        grad = lambda mod: any(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in mod.parameters())
        grads_ok["decoder"] &= grad(expert)
        grads_ok["block"] &= grad(reasoning)
        grads_ok["combine"] &= grad(model.combine)
        grads_ok["router"] &= grad(model.router)
        if worked:          # after the checks above, which are about the RL path itself
            readout_losses.append(rt.cot_readout_backward(model, codec, device, worked, rng, args.batch, rt.COT_RL_COEF))
        frozen_grad |= any(p.grad is not None for p in frozen)
        opt.step()
        baseline = rl_cfg["baseline_momentum"] * baseline + (1 - rl_cfg["baseline_momentum"]) * float(r_t.mean())
        all_rewards += rewards
        if device == "cuda":
            torch.cuda.synchronize()
        secs.append(time.time() - t0)
    check("every reward is in [0, 1]", all(0.0 <= x <= 1.0 for x in all_rewards), str([round(x, 2) for x in all_rewards]))
    check("the losses are finite", all(l == l and abs(l) < 1e6 for l in losses), str([round(l, 4) for l in losses]))
    for part, ok in grads_ok.items():
        check(f"gradients reach the {part}", ok)
    check("no frozen encoder received a gradient", not frozen_grad)
    if worked:
        check("the supervised answer + thought rows give a finite loss", all(l is not None and l == l and l < 1e6 for l in readout_losses),
              str([None if l is None else round(l, 3) for l in readout_losses]))
    check("the optimizer steps changed the decoder's weights", any(not torch.equal(before[n], p.detach()) for n, p in expert.named_parameters() if p.requires_grad))

    print("report", flush=True)
    per_it = sum(secs[1:]) / max(1, len(secs) - 1) if len(secs) > 1 else secs[0]
    print(f"  seconds per iteration of {args.batch} rows (the first warms up and is left out when there is more than one): {per_it:.1f}; the stage runs {rl_cfg['iters']} iterations of "
          f"{rl_cfg['batch_size']} rows per rank: about {per_it * rl_cfg['iters'] * rl_cfg['batch_size'] / args.batch / 3600:.1f} h before evaluations and checkpoints", flush=True)
    if device == "cuda":
        print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    print("ALL CHECKS OK" if not problems else f"FAILED: {problems}", flush=True)
    return 0 if not problems else 1


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
