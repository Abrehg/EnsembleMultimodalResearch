"""
Downstream probe of a vision encoder on CIFAR-10 (see CHANGELOG_enc_pre.md, Round 18).

Instance retrieval (probe_cls_retrieval.py) is an easy test. This one asks whether the features carry class information they were never
trained on: it extracts frozen features from N_train / N_test CIFAR-10 images (resized to 224, training's [0,1] input convention) and reports
  knn      cosine k-nearest-neighbour accuracy (k=20, similarity-weighted vote)
  linear   softmax regression on standardized features, L2-regularized, L-BFGS
for two feature choices: the CLS token and the mean of the patch tokens. 'init' is a random-init encoder (the floor).
Chance is 0.10.

  python tools/probe_linear.py --data ~/local_pools/cifar10 init <encoder.pt> ...
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "models"))
import enc_pre  # noqa: E402
from models.Encoders.VisionEncoder import createVisionEncoder  # noqa: E402


def row_name(path):
    """The label of an encoder in the printed table: the file name, which carries the stage and the batch number that enc_probe_gate.py looks
    for, and for a path under .../<run>/weights/ the run directory in front of it. It used to be the run directory alone, so the 100k,
    Gram-anchoring and high-resolution encoders of one run came out as three rows with the same label (2026-10-22, job 4884325)."""
    if path == "init":
        return "init"
    parts = path.split("/")
    return parts[-3] + "/" + parts[-1] if "/weights/" in path else parts[-1]


def load_split(ds, n, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    imgs = [ds[i]["img"] for i in idx]
    labels = torch.tensor([ds[i]["label"] for i in idx])
    return imgs, labels


@torch.no_grad()
def extract(enc, imgs, device, batch=64):
    cls, patch = [], []
    for i in range(0, len(imgs), batch):
        x = torch.stack([enc_pre._load_image_tensor(im, 224) for im in imgs[i:i + batch]]).to(device)
        tok = enc(x, crop_type="global", return_all_tokens=True)
        cls.append(tok[:, 0].float().cpu())
        patch.append(tok[:, 1 + enc.num_registers:].mean(dim=1).float().cpu())
    return torch.cat(cls), torch.cat(patch)


def knn_acc(xtr, ytr, xte, yte, k=20, n_cls=10):
    xtr, xte = F.normalize(xtr, dim=-1), F.normalize(xte, dim=-1)
    sim = xte @ xtr.t()
    top, idx = sim.topk(k, dim=1)
    votes = torch.zeros(xte.size(0), n_cls)
    votes.scatter_add_(1, ytr[idx], top.clamp(min=0))
    return (votes.argmax(1) == yte).float().mean().item()


def linear_acc(xtr, ytr, xte, yte, n_cls=10, l2=1e-3, steps=300):
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    w = torch.zeros(xtr.size(1), n_cls, requires_grad=True)
    b = torch.zeros(n_cls, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xtr @ w + b, ytr) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return ((xte @ w + b).argmax(1) == yte).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("encoders", nargs="+", help="'init' or a path to an encoder state_dict")
    p.add_argument("--data", required=True, help="CIFAR-10 saved with datasets.save_to_disk")
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from datasets import load_from_disk
    dd = load_from_disk(os.path.expanduser(args.data))
    tr_imgs, ytr = load_split(dd["train"], args.n_train, args.seed)
    te_imgs, yte = load_split(dd["test"], args.n_test, args.seed)
    print(f"CIFAR-10: {len(tr_imgs)} train / {len(te_imgs)} test, chance 0.100", flush=True)
    print(f"{'encoder':34s} {'cls knn':>8s} {'cls lin':>8s} {'patch knn':>10s} {'patch lin':>10s}", flush=True)
    for path in args.encoders:
        torch.manual_seed(args.seed)
        enc = createVisionEncoder(dim=enc_pre.HYPERPARAMS["global"]["d_model"]).to(args.device).eval()
        if path != "init":
            enc.load_weights(path, map_location=args.device)
        ctr, ptr = extract(enc, tr_imgs, args.device)
        cte, pte = extract(enc, te_imgs, args.device)
        name = row_name(path)
        print(f"{name:34s} {knn_acc(ctr, ytr, cte, yte):8.3f} {linear_acc(ctr, ytr, cte, yte):8.3f} "
              f"{knn_acc(ptr, ytr, pte, yte):10.3f} {linear_acc(ptr, ytr, pte, yte):10.3f}", flush=True)


if __name__ == "__main__":
    main()
