"""
Smoke test of one phase of the reasoning stage (reasoning_to_text.py) on REAL inputs, before the phase is submitted
(CHANGELOG_reasoning_to_text.md, Round 3).

For the chosen phase it builds the data with the script's own loaders (real datasets from the hub, a few rows per source, compiled and split in
a temporary folder), builds the model with the script's own `build_model` (real frozen encoders, real starting weights), and checks the logic
with the script's own functions in a minute or two, writing nothing (weights/ is only read and compared before and after):

  data      every source of the phase produced rows with question, target and an image where the phase needs one; the train/validation split keeps
            rows of one image on one side
  model     combine, router and text_output equal the starting files tensor for tensor (first phase), the encoders are frozen, the reasoning
            expert (and the VAE in the VAE phases) is trainable
  logic     the reasoning expert changes the state of a row that needs it and the loss is finite; the learned selector adds exactly
            selection_coef x selection_loss to the loss and the fixed selector does not (the educational agent's setting); the SRL trajectory
            term runs on a synthetic trajectory; the RL term returns a reward and a log-probability that carries gradient
  learning  gradients reach the reasoning expert, the decoder, combine and router (and the VAE) and no frozen encoder; a few steps on a fixed
            mini-batch lower its loss
  output    validation loss, per-source rewards and greedy generations to read

    sbatch smoke_reasoning_to_text.sh                                   # the first phase (trm_text) from the OCR stage's weights, learned selector
    sbatch smoke_reasoning_to_text.sh --selector fixed                  # the educational agent's selector
    sbatch smoke_reasoning_to_text.sh --phase trm_ocr --cold-start      # a later phase before its predecessor exists: from scratch, code paths only
The last line says ALL CHECKS OK or FAILED: [...]; the exit status is 1 on any failure.
"""
import argparse
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CAPS = ("numinamath", "logi_glue", "gsm8k", "commonsenseqa", "truthfulqa", "docvqa", "rendered", "geoqa", "ai2d", "scienceqa", "chartqa")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", default="trm_text", choices=["trm_text", "trm_ocr", "vae_text", "vae_image", "rl"])
    p.add_argument("--selector", default="learned", choices=["learned", "fixed"])
    p.add_argument("--init-prefix", default="auto", help="R2T_INIT_PREFIX for the first phase: 'auto' = ocr2t when its weights exist, else t2t_stage2_long_p1; "
                                                        "'none' = from scratch")
    p.add_argument("--allow-random-encoders", action="store_true", help="tests only: R2T_ALLOW_RANDOM_ENCODER=1 (the real run needs the trained encoders)")
    p.add_argument("--cold-start", action="store_true", help="R2T_COLD_START=1: a phase whose predecessor has not run yet starts from scratch")
    p.add_argument("--weights-dir", default=None)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--rows-per-source", type=int, default=6, help="rows each loader fetches from the hub (all data caps)")
    p.add_argument("--steps", type=int, default=5, help="optimizer steps on the fixed mini-batch")
    p.add_argument("--lr", type=float, default=1e-4)
    return p.parse_args(argv)


class Report:
    def __init__(self):
        self.failed = []

    def check(self, name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            self.failed.append(name)
        return ok


def listing(path):
    return sorted((f, os.path.getsize(os.path.join(path, f))) for f in os.listdir(path)) if os.path.isdir(path) else []


def main(argv=None, hook=None):
    """hook(R): called right after reasoning_to_text is imported and before anything runs; the tests use it to replace the dataset loaders."""
    args = parse_args(argv)
    tmp = tempfile.mkdtemp(prefix="smoke_r2t_")
    real_weights = args.weights_dir or os.path.join(HERE, "weights")
    prefix = args.init_prefix
    if prefix == "auto":
        has_ocr_stage = bool(listing(real_weights)) and any(f.startswith("ocr2t_expert_registry_") for f, _ in listing(real_weights))
        prefix = "ocr2t" if has_ocr_stage else "t2t_stage2_long_p1"
    os.environ.update({"R2T_SCRATCH_DIR": os.path.join(tmp, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(tmp, "state"),
                       "R2T_WEIGHTS_DIR": real_weights, "R2T_PHASE": args.phase, "R2T_SELECTOR": args.selector,
                       "R2T_COLD_START": "1" if args.cold_start else "0"})
    if args.allow_random_encoders:
        os.environ["R2T_ALLOW_RANDOM_ENCODER"] = "1"
    else:
        os.environ.pop("R2T_ALLOW_RANDOM_ENCODER", None)
    if PHASE_IS_FIRST(args.phase) and prefix != "none":
        os.environ["R2T_INIT_PREFIX"] = prefix
    else:
        os.environ.pop("R2T_INIT_PREFIX", None)
    import json
    caps = {f"data.{n}_cap": args.rows_per_source for n in DATA_CAPS}
    os.environ["R2T_OVERRIDES"] = json.dumps(caps)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, "models"))

    import torch
    import reasoning_to_text as R
    if hook:
        hook(R)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    gcfg, coefs = R.HYPERPARAMS["global"], R.HYPERPARAMS["reward"]
    rep = Report()
    weights_before = listing(R.WEIGHTS_DIR)
    vae_enabled = R.PHASE_CFG["vae"]
    print(f"[smoke] phase {R.PHASE} (vae {vae_enabled}), selector {R.SELECTOR}, device {device}, weights {R.WEIGHTS_DIR}, "
          f"first-phase start {R.INIT_PREFIX}, cold start {R.COLD_START}", flush=True)
    t0 = time.time()

    # ---- data --------------------------------------------------------------------------------------------------------------------------
    print("[smoke] data (real loaders, a few rows per source)", flush=True)
    R.ensure_dataset_ready()
    train_rows, n_own, n_replay = R.phase_train_rows()
    val_rows = R.load_rows(R.VAL_DIR)
    by_source = {}
    for r in train_rows + val_rows:
        by_source.setdefault(r["source"], []).append(r)
    missing = [s for s in R.PHASE_CFG["sources"] if s not in by_source]
    rep.check("every source of the phase produced rows", not missing, f"missing: {missing}" if missing else str({s: len(v) for s, v in sorted(by_source.items())}))
    rep.check("every row has a question and a target", all(r["input"] and r["target"] for rows in by_source.values() for r in rows))
    needs_image = [s for s in by_source if s in R.OCR_IMAGE_SOURCES or s in R.IMAGE_SOURCES]
    rep.check("the image sources carry an image", all(r["image"] is not None for s in needs_image for r in by_source[s]), str(sorted(needs_image)))
    shared = {r["group"] for r in train_rows if r.get("group")} & {r["group"] for r in val_rows if r.get("group")}
    rep.check("no image is in both the training and the validation rows", not shared, f"{len(shared)} shared")
    classified = {r["source"] for r in train_rows + val_rows} <= (R.REASONING_SOURCES | R.NO_REASONING_SOURCES)
    rep.check("every source is classified as needing the reasoning expert or not", classified)

    # ---- model ---------------------------------------------------------------------------------------------------------------------
    print("[smoke] model (real encoders and starting weights)", flush=True)
    model = R.build_model(device, gcfg["d_model"], gcfg["half_precision_encoder"])
    reasoning = model.expert_registry.get_expert("reasoning")
    expert = model.expert_registry.get_expert("text_output")
    if vae_enabled and reasoning.vae is None:
        reasoning.set_vae(R.ReasoningVAEForStage(gcfg["d_model"]).to(device))
    if R.PHASE_CFG["predecessor"] is None and R.INIT_PREFIX:
        for module, name in ((model.combine, "combine"), (model.router, "router"), (expert, "text_output")):
            path = R._find_best_or_latest(f"{R.INIT_PREFIX}_{name}")
            blob = torch.load(path, map_location="cpu")
            sd = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
            mine = module.state_dict()
            same = [torch.equal(mine[k].detach().cpu(), v) for k, v in sd.items() if k in mine]
            rep.check(f"{name} equals {os.path.basename(path)}", bool(same) and all(same), f"{sum(same)}/{len(sd)} tensors identical")
    frozen = {n: all(not p.requires_grad for p in model.encoder_registry.get_encoder(n).parameters()) for n in ("text",)}
    rep.check("the frozen encoders have no trainable parameters", all(frozen.values()), str(frozen))
    n_reasoning = sum(p.numel() for p in reasoning.parameters() if p.requires_grad)
    rep.check("the reasoning expert is trainable", n_reasoning > 0, f"{n_reasoning / 1e6:.2f}M parameters" + (" (VAE attached)" if reasoning.vae is not None else ""))

    # ---- one row per source --------------------------------------------------------------------------------------------------------
    codec = R.SpmCodec(max_len=gcfg["max_target_len"])
    image_size = gcfg["image_size"]
    picks = [rows[0] for _, rows in sorted(by_source.items())]
    print(f"[smoke] logic and learning on {len(picks)} rows, one per source: {[r['source'] for r in picks]}", flush=True)

    def forward(r, grad=True):
        needs = R.row_needs_reasoning(r)
        img = R._row_image_tensor(r, image_size, device)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            route_vec, state0 = R.encode_to_state(model, r["input"], img)
            state = R._apply_reasoning(reasoning, state0) if needs else state0
            loss, ce = R.compute_task_loss(model, model.expert_registry, state, route_vec, r["target"], codec, device, coefs, 0.0, needs)
        return needs, route_vec, state0, state, loss, ce

    model.eval()
    changed, finite = [], []
    for r in picks:
        needs, route_vec, state0, state, loss, ce = forward(r, grad=False)
        finite.append(bool(torch.isfinite(loss)))
        if needs:
            changed.append((state - state0).abs().mean().item() > 1e-6)
    rep.check("the loss is finite for a row of every source", all(finite))
    rep.check("the reasoning expert changes the state of every row that needs it", all(changed) if changed else True, f"{sum(changed)}/{len(changed)} rows")

    # selector: the learned selector adds coefficient x selection loss, the fixed one nothing
    row = next((r for r in picks if R.row_needs_reasoning(r)), picks[0])
    with torch.no_grad():
        needs, route_vec, state0, state, _, _ = forward(row, grad=False)
        saved = R.SELECTOR
        try:
            R.SELECTOR = "learned"
            l_learned, _ = R.compute_task_loss(model, model.expert_registry, state, route_vec, row["target"], codec, device, coefs, 0.0, needs)
            R.SELECTOR = "fixed"
            l_fixed, _ = R.compute_task_loss(model, model.expert_registry, state, route_vec, row["target"], codec, device, coefs, 0.0, needs)
        finally:
            R.SELECTOR = saved
        sel = R.selection_loss(model, route_vec, needs)
    expected = coefs["selection_coef"] * float(sel)
    rep.check("learned minus fixed loss equals selection_coef x selection_loss", abs(float(l_learned - l_fixed) - expected) < 1e-4 + 1e-3 * abs(expected),
              f"{float(l_learned - l_fixed):.5f} against {expected:.5f}")

    # trajectory term on a synthetic trajectory (the Qwen stage is not run here)
    with torch.no_grad():
        _, _, _, st, _, _ = forward(row, grad=False)
        tl = R.trajectory_imitation_loss(model, st, "first compute the value then check it so the answer is " + row["target"], row["target"], row["target"],
                                         coefs, gcfg["max_trajectory_len"])
        none_when_wrong = R.trajectory_imitation_loss(model, st, "some steps", "completely different", row["target"], coefs, gcfg["max_trajectory_len"])
    rep.check("the trajectory term is a finite number for a trusted trajectory and absent for a wrong one",
              tl is not None and bool(torch.isfinite(tl)) and none_when_wrong is None)

    # RL term
    model.eval()
    with torch.no_grad():
        _, _, _, st, _, _ = forward(row, grad=False)
    reward, logprob = R.reasoning_rl_term(expert, st.detach(), row)
    rep.check("the RL term returns a reward in [0, 1] and a finite log-probability", 0.0 <= reward <= 1.0 and bool(torch.isfinite(logprob)))

    # gradients and a few steps
    model.train()
    hp = R.load_best_hparams()
    hp = dict(hp, learning_rate=args.lr)
    opt = R._build_optimizer(model, reasoning, hp, vae_enabled)
    opt.zero_grad()
    needs_row = next((r for r in picks if R.row_needs_reasoning(r)), None)
    if needs_row is not None:
        _, _, _, _, loss, _ = forward(needs_row)
        loss.backward()
        g = lambda params: sum(float(p.grad.norm()) for p in params if p.grad is not None)
        grads = {"reasoning": g(reasoning.parameters()), "decoder": g(expert.parameters()), "combine": g(model.combine.parameters()),
                 "router": g(model.router.parameters())}
        if reasoning.vae is not None:
            grads["vae"] = g(reasoning.vae.parameters())
        rep.check("gradients reach the reasoning expert, the decoder, combine and router" + (" and the VAE" if reasoning.vae is not None else ""),
                  all(v > 0 for v in grads.values()), str({k: round(v, 3) for k, v in grads.items()}))
        leaked = [n for n in ("text",) if any(p.grad is not None for p in model.encoder_registry.get_encoder(n).parameters())]
        rep.check("no gradient reaches a frozen encoder", not leaked, str(leaked))
    opt.zero_grad()
    batch = picks[:4]

    def mean_ce(rows):
        model.eval()
        return sum(forward(r, grad=False)[5] for r in rows) / len(rows)

    before = mean_ce(batch)
    for _ in range(args.steps):
        model.train()
        for r in batch:
            forward(r)[4].div(len(batch)).backward()
        opt.step()
        opt.zero_grad()
    after = mean_ce(batch)
    print(f"  cross-entropy on the fixed mini-batch {before:.3f} -> {after:.3f}", flush=True)
    rep.check("a few steps on the fixed mini-batch lower its loss", after < before)

    # ---- output --------------------------------------------------------------------------------------------------------------------
    print("[smoke] validation and greedy generations (read them)", flush=True)
    val = R.validate(model, codec, device, val_rows, coefs, min(len(val_rows), 24), image_size)
    rep.check("the validation loss is finite", val == val and val < 1e6, f"{val:.3f}")
    rewards = R.evaluate_rewards(model, val_rows, min(len(val_rows), 24), 0, image_size, device)
    print(f"  per-source reward on {min(len(val_rows), 24)} validation rows: { {k: round(v, 3) for k, v in sorted(rewards.items())} }", flush=True)

    rep.check("nothing was written to the weights folder", listing(R.WEIGHTS_DIR) == weights_before)
    print(f"[smoke] {time.time() - t0:.0f} s")
    print("[smoke] " + ("ALL CHECKS OK" if not rep.failed else f"FAILED: {rep.failed}"), flush=True)
    return 1 if rep.failed else 0


def PHASE_IS_FIRST(phase):
    return phase == "trm_text"


if __name__ == "__main__":
    sys.exit(main())
