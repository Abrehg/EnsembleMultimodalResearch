"""
Smoke test of the OCR stage (ocr_to_text.py) on REAL inputs, before the stage is submitted (CHANGELOG_ocr_to_text.md, Round 2).

It takes a handful of real DocVQA rows from the hub, a handful of real text_to_text rows (the replay), the real frozen text and OCR encoders
and the real starting weights (OCR2T_INIT_PREFIX, default the final stage 2 `t2t_stage2_long_p1`), and checks the logic of the stage with the
script's own functions, in a minute or two, writing nothing (the dataset sample and the study go to a temporary folder; weights/ is only read
and compared before and after):

  data      the DocVQA sample has the row schema the stage expects (question, answers, a page, a document id), the answers fit the token cap,
            the replay rows are built from the real CSV, balanced over the sources, and the clean validation rows share no question with training
  model     combine, router and the text_output decoder equal the starting files tensor for tensor (the warm start is exact), the text and OCR
            encoders are frozen, the trainable parts are not
  logic     the page really changes the state (a blank page gives a different state), a text-only row runs without the page encoder, the reward
            metric scores the right answer 1 and a wrong one 0, a long replayed answer keeps its long target while a DocVQA answer is cut at 32
  learning  gradients reach combine, router and the decoder and not the frozen encoders; a few steps on a fixed mini-batch lower its loss; the
            text rows' loss does not blow up while the page rows are learned (the forgetting the replay is there to prevent)
  output    greedy generations for page rows and text rows are printed to read

    sbatch smoke_ocr_to_text.sh                       # on a GPU node, the cluster paths
    python smoke_ocr_to_text.py --device cpu --n-docvqa 6 --n-text 6   # anywhere with the data and weights reachable (slow over a network mount)
The last line says ALL CHECKS OK or FAILED: [...]; the exit status is 1 on any failure.
"""
import argparse
import glob
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--init-prefix", default="t2t_stage2_long_p1", help="the text_to_text weights the stage starts from (OCR2T_INIT_PREFIX); 'none' = from scratch")
    p.add_argument("--replay", default="0.5", help="OCR2T_REPLAY, the share of text rows per DocVQA row")
    p.add_argument("--t2t-data-dir", default=None, help="folder with train_<tag>.csv and val_<tag>.csv (default: scratch/text_to_text_data)")
    p.add_argument("--replay-tag", default="long")
    p.add_argument("--weights-dir", default=None, help="where the text encoder, OCR encoder and starting weights are (default: the project weights/)")
    p.add_argument("--n-docvqa", type=int, default=16, help="real DocVQA rows streamed from the hub")
    p.add_argument("--n-text", type=int, default=12, help="replayed text rows")
    p.add_argument("--steps", type=int, default=6, help="optimizer steps on the fixed mini-batch")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--use-compiled", action="store_true", help="take the DocVQA rows from the compiled dataset when the stage has built it")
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
    """hook(ocr): called right after ocr_to_text is imported and before anything runs; the tests use it to replace the DocVQA loader."""
    args = parse_args(argv)
    tmp = tempfile.mkdtemp(prefix="smoke_ocr_")
    os.environ["OCR2T_SCRATCH_DIR"] = os.path.join(tmp, "scratch") + os.sep
    os.environ["OCR2T_STATE_DIR"] = os.path.join(tmp, "state")
    if args.weights_dir:
        os.environ["OCR2T_WEIGHTS_DIR"] = args.weights_dir
    if args.init_prefix == "none":
        os.environ.pop("OCR2T_INIT_PREFIX", None)
    else:
        os.environ["OCR2T_INIT_PREFIX"] = args.init_prefix
    os.environ["OCR2T_REPLAY"] = str(args.replay)
    os.environ["OCR2T_REPLAY_TAG"] = args.replay_tag
    os.environ.pop("OCR2T_OVERRIDES", None)
    if args.t2t_data_dir:
        os.environ["OCR2T_T2T_DATA_DIR"] = args.t2t_data_dir
    else:
        os.environ.setdefault("OCR2T_T2T_DATA_DIR", os.path.join(os.environ.get("CLUSTER_SCRATCH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "scratch"), "text_to_text_data"))
    sys.path.insert(0, HERE)

    import torch
    import ocr_to_text as ocr
    if hook:
        hook(ocr)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    gcfg, coefs = ocr.HYPERPARAMS["global"], ocr.HYPERPARAMS["reward"]
    image_size = gcfg["image_size"]
    rep = Report()
    weights_before = listing(ocr.WEIGHTS_DIR)
    print(f"[smoke] device {device}; weights {ocr.WEIGHTS_DIR}; starting from {ocr.INIT_PREFIX}; replay {ocr.OCR_REPLAY}", flush=True)
    t0 = time.time()

    # ---- data: real DocVQA rows ------------------------------------------------------------------------------------------------------
    print("[smoke] data", flush=True)
    if args.use_compiled and os.path.isdir(ocr.COMPILED_DIR):
        docs = ocr.load_rows(ocr.TRAIN_DIR)[:args.n_docvqa]
    else:
        docs = ocr.load_docvqa(args.n_docvqa)[:args.n_docvqa]
    rep.check("DocVQA rows came back from the hub", len(docs) >= max(2, int(0.8 * args.n_docvqa)), f"{len(docs)} rows")
    schema_ok = all({"input", "target", "source", "aux", "image", "doc"} <= set(r) and r["input"] and r["target"] and r["image"] is not None for r in docs)
    rep.check("every row has question, answer, aliases, page and document id", schema_ok)
    rep.check("the document ids are filled in (the split by document needs them)", all(r["doc"] for r in docs), f"{len({r['doc'] for r in docs})} documents")
    rep.check("the pages convert to the page tensor", all(ocr._load_doc_image_tensor(r["image"], 64).shape == (1, 3, 64, 64) for r in docs[:4]))
    codec = ocr.RowCodec(gcfg["max_target_len"])
    lens = [codec.short.sp.encode_as_ids(r["target"]).__len__() for r in docs]
    fit = sum(1 for n in lens if n <= gcfg["max_target_len"] - 2) / len(lens)
    rep.check("at least 90% of the answers fit the 30-token target", fit >= 0.9, f"{100 * fit:.0f}% fit, longest {max(lens)} tokens, mean {sum(lens) / len(lens):.1f}")
    rep.check("the reward metric: the right answer scores 1, a wrong one 0",
              ocr.compute_reward_metric(docs[0]["target"], docs[0]["target"], docs[0]["aux"]) == 1.0
              and ocr.compute_reward_metric("zzz not an answer", docs[0]["target"], docs[0]["aux"]) == 0.0)

    # ---- data: the replayed text rows from the real CSVs -----------------------------------------------------------------------------
    suffix = f"_{ocr.REPLAY_TAG}" if ocr.REPLAY_TAG else ""
    train_csv, val_csv = (os.path.join(ocr.T2T_DATA_DIR, f"{k}{suffix}.csv") for k in ("train", "val"))
    sources = ocr.OCR_REPLAY["sources"]
    text_train, text_val = ocr.read_t2t_csv(train_csv, sources), ocr.read_t2t_csv(val_csv, sources)
    pools = ocr.build_replay_pools(text_train, sources, gcfg["seed"] + 2)
    text_rows = ocr.replay_rows_for_epoch(pools, args.n_text, 0)
    extra_val, avail = ocr.replay_val_rows(text_train, text_val, sources, 12, gcfg["seed"] + 3)
    per_source = {s: sum(1 for r in text_rows if r["source"] == s) for s in sources}
    rep.check("the replay rows were built from the real CSV, split evenly over the sources", len(text_rows) == args.n_text
              and max(per_source.values()) - min(per_source.values()) <= 1, str(per_source))
    seen = {s: {ocr.normalize_question(r["input"]) for r in text_train if r["source"] == s} for s in sources}
    rep.check("the clean validation rows share no question with the training rows", bool(extra_val)
              and all(ocr.normalize_question(r["input"]) not in seen[r["source"]] for r in extra_val), f"{len(extra_val)} rows, available {avail}")
    rep.check("replay rows are text-only", all(r["image"] is None for r in text_rows))
    long_rows = [r for r in text_rows if r["source"] == "asqa"]
    if long_rows:
        long_len = codec.for_row(long_rows[0]).encode_target(long_rows[0]["target"], "cpu").size(1)
        short_len = codec.short.encode_target(long_rows[0]["target"], "cpu").size(1)
        rep.check("a replayed asqa answer keeps its long target (a DocVQA answer is cut at 32)", long_len > short_len, f"{long_len} against {short_len} tokens")

    # ---- model -------------------------------------------------------------------------------------------------------------------------
    print("[smoke] model", flush=True)
    model = ocr.build_model(device, gcfg["d_model"], gcfg["half_precision_encoder"])
    expert = model.expert_registry.get_expert("text_output")
    for module, name in (((model.combine, "combine"), (model.router, "router"), (expert, "text_output")) if ocr.INIT_PREFIX else ()):
        path = ocr._find_best_or_latest(f"{ocr.INIT_PREFIX}_{name}")
        blob = torch.load(path, map_location="cpu")
        sd = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
        mine = module.state_dict()
        same = [torch.equal(mine[k].detach().cpu(), v) for k, v in sd.items() if k in mine]
        rep.check(f"{name} equals {os.path.basename(path)}", bool(same) and all(same) and len(same) == len(mine),
                  f"{sum(same)}/{len(mine)} tensors identical")
    frozen = {n: all(not p.requires_grad for p in enc.parameters()) for n, enc in (("text", model.encoder_registry.get_encoder("text")),
                                                                                  ("ocr", model.encoder_registry.get_encoder("ocr")))}
    rep.check("the text and OCR encoders are frozen", all(frozen.values()), str(frozen))
    trainable = {n: sum(p.numel() for p in m.parameters() if p.requires_grad) for n, m in (("combine", model.combine), ("router", model.router), ("decoder", expert))}
    rep.check("combine, router and the decoder are trainable", all(v > 0 for v in trainable.values()), str({k: f"{v / 1e6:.1f}M" for k, v in trainable.items()}))

    # ---- logic: the page matters, text-only runs ------------------------------------------------------------------------------------
    print("[smoke] logic", flush=True)
    model.eval()
    row = docs[0]
    with torch.no_grad():
        page = ocr._row_image_tensor(row, image_size, device)
        blank = torch.ones_like(page)
        s_page = ocr.encode_to_state(model, page, row["input"])
        s_blank = ocr.encode_to_state(model, blank, row["input"])
        s_text = ocr.encode_to_state(model, None, row["input"])
    diff = (s_page - s_blank).abs().mean().item()
    rep.check("the page changes the state (a blank page gives a different one)", diff > 1e-4, f"mean abs difference {diff:.5f}")
    rep.check("a text-only row runs without the page encoder and gives a finite state", bool(torch.isfinite(s_text).all()) and s_text.shape[0] == s_page.shape[0])

    # ---- learning: gradients and a few steps ----------------------------------------------------------------------------------------
    print("[smoke] learning", flush=True)
    batch = docs[:2] + text_rows[:2]

    def row_loss(r, train):
        img = ocr._row_image_tensor(r, image_size, device)
        state = ocr.encode_to_state(model, img, r["input"])
        return ocr.compute_task_loss(expert, state, r["target"], codec.for_row(r), device, coefs, 0.0)

    def mean_ce(rows):
        with torch.no_grad():
            return sum(row_loss(r, False)[1] for r in rows) / len(rows)

    ce_page_before, ce_text_before = mean_ce(batch[:2]), mean_ce(batch[2:])
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.0)
    opt.zero_grad()
    loss, _ = row_loss(docs[0], True)
    loss.backward()
    gnorm = {n: sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None) for n, m in (("combine", model.combine), ("router", model.router), ("decoder", expert))}
    rep.check("gradients reach combine, router and the decoder", all(v > 0 for v in gnorm.values()), str({k: round(v, 3) for k, v in gnorm.items()}))
    leaked = [n for n in ("text", "ocr") if any(p.grad is not None for p in model.encoder_registry.get_encoder(n).parameters())]
    rep.check("no gradient reaches a frozen encoder", not leaked, str(leaked))
    opt.zero_grad()
    for step in range(args.steps):
        for r in batch:
            row_loss(r, True)[0].div(len(batch)).backward()
        opt.step()
        opt.zero_grad()
    model.eval()
    ce_page_after, ce_text_after = mean_ce(batch[:2]), mean_ce(batch[2:])
    print(f"  page rows: cross-entropy {ce_page_before:.3f} -> {ce_page_after:.3f};   text rows: {ce_text_before:.3f} -> {ce_text_after:.3f}", flush=True)
    rep.check("a few steps on the fixed mini-batch lower the page rows' loss", ce_page_after < ce_page_before)
    rep.check("the text rows' loss does not blow up while the page rows are learned", ce_text_after <= ce_text_before * 1.5 + 0.5,
              f"{ce_text_before:.3f} -> {ce_text_after:.3f}")

    # ---- output ------------------------------------------------------------------------------------------------------------------------
    print("[smoke] greedy generations (after the few steps; read them)", flush=True)
    with torch.no_grad():
        for r in docs[:3] + text_rows[:3]:
            state = ocr.encode_to_state(model, ocr._row_image_tensor(r, image_size, device), r["input"])
            gen, _ = expert.forward(state, max_length=gcfg["max_target_len"], top_k=1)
            print(f"  [{r['source']}] q={r['input'][:70]!r} pred={(gen[0] if gen else '')[:60]!r} target={r['target'][:40]!r}", flush=True)

    rep.check("nothing was written to the weights folder", listing(ocr.WEIGHTS_DIR) == weights_before)
    print(f"[smoke] {time.time() - t0:.0f} s")
    print("[smoke] " + ("ALL CHECKS OK" if not rep.failed else f"FAILED: {rep.failed}"), flush=True)
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
