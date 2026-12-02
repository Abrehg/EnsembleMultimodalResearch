"""
Domain probe of the vision encoders (CHANGELOG_enc_pre.md, Round 29).

tools/probe_linear.py asks whether an encoder's features carry class information on CIFAR-10 (natural photos, 32 pixels). The images the model has to
read downstream are different: charts, diagrams, geometry figures, synthetic scenes (ChartQA, AI2D, ScienceQA, Geometry3K, CLEVR), and the SSL
pools (ImageNet-1k/21k, PASS, iNaturalist) and the image_train tasks are all natural-image data. This script measures how much the pretraining
helps on that other kind of image, with the same two readouts as tools/probe_linear.py (cosine kNN, k=20; L2-regularized softmax regression on
standardized features; CLS token and mean patch token), against a random-init encoder (the floor):

  charts      6 chart types drawn with PIL (bar, horizontal bar, line, area, scatter, pie), random colours, sizes, grids, point counts
  geometry    6 line-drawn shapes (triangle, square, pentagon, hexagon, circle, trapezoid), random rotation, size, stroke, optional letters
  scienceqa   real diagram / figure images of ScienceQA (derek-thomas/ScienceQA, CC BY-SA 4.0 on the card) with the labels subject, topic and
              category (classes with fewer than --min-support training images are dropped)
  cifar10     the natural-image control of tools/probe_linear.py (same subset and seed, so at --sizes 224 its rows must equal that probe's table)

Reading: the same encoder's gain over 'init' on a domain task, next to its gain on cifar10. A large gain on CIFAR-10 and a small one on charts /
geometry / ScienceQA is a domain gap (the pretraining does not transfer to the images the model has to read). --sizes lists the input
resolutions: image_train fine-tunes at 128 pixels while image_to_text feeds 224, so 128,224 shows what the resolution does to each encoder.

  python tools/probe_domain.py --device cuda --sizes 128,224 init weights/vision_ssl_pretrain_encoder_latest_epoch_0000_batch_0100000.pt ...
  python tools/probe_domain.py --tasks charts,geometry --sizes 64 --n-train 40 --n-test 20 init        (a quick look, CPU)
--max-minutes N stops starting new encoders after N minutes and writes what is done (the JSON is rewritten after every encoder). Every image is
decoded and resized once per resolution and shared by all encoders; features and readouts run on --device (the first version ran the readouts on the
CPU and decoded the images again for every encoder, and was cancelled by its 4-hour limit before finishing the first resolution).
--shots 10,50 adds a few-shot version of every task (that many training images per class, mean of --shot-draws random draws): with thousands of
training images the synthetic tasks are easy for any encoder (even a random one), and the few-shot rows are where the encoders differ.
No training of the encoders and no writes except the optional --out JSON. The hub is read only for scienceqa.
"""
import argparse
import colorsys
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

CHART_KINDS = ["bar", "hbar", "line", "area", "scatter", "pie"]
GEOMETRY_KINDS = ["triangle", "square", "pentagon", "hexagon", "circle", "trapezoid"]
SCIENCEQA_FIELDS = ["subject", "topic", "category"]
SCIENCEQA_HF = "derek-thomas/ScienceQA"
RENDER_SIZE = 256            # the synthetic images are drawn at this size and resized to the probe resolution like every other image


# --------------------------------------------------------------------------- #
# Synthetic images (PIL only: no fonts, no matplotlib, the same pixels on every machine)
# --------------------------------------------------------------------------- #
def _rgb(rng, lo=30, hi=225):
    return tuple(rng.randint(lo, hi) for _ in range(3))


def _vivid(rng):
    r, g, b = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.45, 0.95), rng.uniform(0.55, 0.95))
    return (int(r * 255), int(g * 255), int(b * 255))


def render_chart(kind, rng, size=RENDER_SIZE):
    """One chart of the given kind with random style. Axes and optional grid lines for every kind but the pie."""
    from PIL import Image, ImageDraw

    if kind not in CHART_KINDS:
        raise ValueError(f"chart kind {kind!r} not in {CHART_KINDS}")
    bg = rng.choice([(255, 255, 255), (246, 246, 246), (250, 247, 238), (236, 241, 250)])
    ink = (rng.randint(0, 70),) * 3
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    m = rng.randint(size // 10, size // 6)
    x0, y0, x1, y1 = m, m, size - m, size - m
    if kind != "pie":
        if rng.random() < 0.6:
            for g in range(1, rng.randint(3, 7)):
                y = y0 + (y1 - y0) * g / 7.0
                d.line([(x0, y), (x1, y)], fill=(212, 212, 212), width=1)
        d.line([(x0, y0), (x0, y1)], fill=ink, width=2)
        d.line([(x0, y1), (x1, y1)], fill=ink, width=2)
    base = _vivid(rng)
    if kind == "bar":
        n = rng.randint(4, 9)
        slot, frac = (x1 - x0) / n, rng.uniform(0.5, 0.85)
        per_bar = rng.random() < 0.4
        for i in range(n):
            h = rng.uniform(0.12, 1.0) * (y1 - y0 - 4)
            xs = x0 + slot * (i + (1 - frac) / 2)
            d.rectangle([xs, y1 - h, xs + slot * frac, y1 - 1], fill=_vivid(rng) if per_bar else base, outline=ink)
    elif kind == "hbar":
        n = rng.randint(4, 9)
        slot, frac = (y1 - y0) / n, rng.uniform(0.5, 0.85)
        per_bar = rng.random() < 0.4
        for i in range(n):
            w = rng.uniform(0.12, 1.0) * (x1 - x0 - 4)
            ys = y0 + slot * (i + (1 - frac) / 2)
            d.rectangle([x0 + 1, ys, x0 + w, ys + slot * frac], fill=_vivid(rng) if per_bar else base, outline=ink)
    elif kind in ("line", "area"):
        series = rng.randint(1, 3 if kind == "line" else 2)
        n = rng.randint(6, 14)
        for s in range(series):
            color = base if s == 0 else _vivid(rng)
            level, pts = rng.uniform(0.3, 0.7), []
            for i in range(n):
                level = min(0.95, max(0.05, level + rng.uniform(-0.22, 0.22)))
                pts.append((x0 + (x1 - x0) * i / (n - 1), y1 - level * (y1 - y0)))
            if kind == "area":
                d.polygon([(x0, y1)] + pts + [(x1, y1)], fill=color, outline=ink)
            else:
                d.line(pts, fill=color, width=rng.randint(2, 4))
                if rng.random() < 0.5:
                    for (px, py) in pts:
                        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color, outline=ink)
    elif kind == "scatter":
        clusters = [(rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), _vivid(rng)) for _ in range(rng.randint(1, 3))]
        for _ in range(rng.randint(30, 80)):
            cx, cy, color = rng.choice(clusters)
            px = x0 + (x1 - x0) * min(0.97, max(0.03, rng.gauss(cx, 0.14)))
            py = y1 - (y1 - y0) * min(0.97, max(0.03, rng.gauss(cy, 0.14)))
            r = rng.randint(2, 5)
            d.ellipse([px - r, py - r, px + r, py + r], fill=color, outline=ink)
    else:  # pie
        cx, cy = size / 2 + rng.randint(-6, 6), size / 2 + rng.randint(-6, 6)
        r = rng.randint(size // 4, size // 2 - 14)
        n = rng.randint(3, 7)
        cuts = sorted(rng.uniform(0.05, 1.0) for _ in range(n))
        total, start, angle = cuts[-1], rng.uniform(0, 360), 0.0
        for c in cuts:
            nxt = 360.0 * c / total
            d.pieslice([cx - r, cy - r, cx + r, cy + r], start + angle, start + nxt, fill=_vivid(rng), outline=ink)
            angle = nxt
    return img


def render_geometry(kind, rng, size=RENDER_SIZE):
    """One line-drawn shape of the given kind: random rotation, size, stroke and optional vertex letters; vertex counts and proportions are what
    tells the classes apart."""
    from PIL import Image, ImageDraw, ImageFont

    if kind not in GEOMETRY_KINDS:
        raise ValueError(f"geometry kind {kind!r} not in {GEOMETRY_KINDS}")
    img = Image.new("RGB", (size, size), rng.choice([(255, 255, 255), (248, 248, 248), (252, 250, 242)]))
    d = ImageDraw.Draw(img)
    ink = (rng.randint(0, 80),) * 3
    width = rng.randint(2, 4)
    cx, cy = size / 2 + rng.randint(-14, 14), size / 2 + rng.randint(-14, 14)
    R = rng.uniform(size * 0.22, size * 0.40)
    rot = rng.uniform(0, 2 * math.pi)
    fill = rng.choice([None, None, (225, 235, 250), (250, 236, 220)])

    def place(points):
        c, s = math.cos(rot), math.sin(rot)
        return [(cx + x * c - y * s, cy + x * s + y * c) for (x, y) in points]

    if kind == "circle":
        a, b = R, R * rng.uniform(0.85, 1.0)
        d.ellipse([cx - a, cy - b, cx + a, cy + b], outline=ink, width=width, fill=fill)
        verts = []
    else:
        if kind in ("triangle", "pentagon", "hexagon"):
            n = {"triangle": 3, "pentagon": 5, "hexagon": 6}[kind]
            pts = [(R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n)) for i in range(n)]
        elif kind == "square":
            w = R * rng.uniform(0.75, 1.0)
            h = R * rng.uniform(0.75, 1.0)
            pts = [(-w, -h), (w, -h), (w, h), (-w, h)]
        else:  # trapezoid: parallel top and bottom, different widths
            wb, wt, h = R * rng.uniform(0.9, 1.1), R * rng.uniform(0.35, 0.65), R * rng.uniform(0.6, 0.85)
            pts = [(-wb, h), (wb, h), (wt, -h), (-wt, -h)]
        verts = place(pts)
        d.polygon(verts, outline=ink, fill=fill)
        d.line(verts + [verts[0]], fill=ink, width=width)
    if verts and rng.random() < 0.5:
        font = ImageFont.load_default()
        for i, (vx, vy) in enumerate(verts):
            d.text((vx + (8 if vx >= cx else -14), vy + (4 if vy >= cy else -14)), "ABCDEF"[i], fill=ink, font=font)
    return img


RENDERERS = {"charts": (CHART_KINDS, render_chart), "geometry": (GEOMETRY_KINDS, render_geometry)}


def make_synthetic(task, n_per_class, seed):
    """n_per_class images of each kind, deterministic in (task, seed). Returns (images, integer labels, class names)."""
    kinds, render = RENDERERS[task]
    rng = random.Random(f"{task}:{seed}")
    imgs, labels = [], []
    for label, kind in enumerate(kinds):
        for _ in range(n_per_class):
            imgs.append(render(kind, rng))
            labels.append(label)
    order = list(range(len(imgs)))
    rng.shuffle(order)
    return [imgs[i] for i in order], torch.tensor([labels[i] for i in order]), list(kinds)


# --------------------------------------------------------------------------- #
# Real diagram images with labels: ScienceQA
# --------------------------------------------------------------------------- #
def load_scienceqa_rows(split, n, seed, cache_dir=None, pool_factor=3):
    """Up to n ScienceQA rows of `split` that have an image: {'image', 'subject', 'topic', 'category'}. The first pool_factor x n image rows are
    read (the stream is not shuffled), then n are drawn with the seed."""
    from datasets import load_dataset

    ds = load_dataset(SCIENCEQA_HF, split=split, streaming=True, **({"cache_dir": cache_dir} if cache_dir else {}))
    rows = []
    for r in ds:
        if r["image"] is None:
            continue
        rows.append({"image": r["image"].convert("RGB"), **{f: r[f] for f in SCIENCEQA_FIELDS}})
        if len(rows) >= pool_factor * n:
            break
    random.Random(f"scienceqa:{split}:{seed}").shuffle(rows)
    return rows[:n]


def build_label_set(train_labels, test_labels, min_support):
    """Classes with at least min_support training rows (sorted by name) -> (train indexes, train targets, test indexes, test targets, names).
    Test rows of a dropped class are dropped too."""
    counts = {}
    for lab in train_labels:
        counts[lab] = counts.get(lab, 0) + 1
    names = sorted(c for c, k in counts.items() if k >= min_support)
    index = {c: i for i, c in enumerate(names)}
    itr = [i for i, lab in enumerate(train_labels) if lab in index]
    ite = [i for i, lab in enumerate(test_labels) if lab in index]
    return (itr, torch.tensor([index[train_labels[i]] for i in itr], dtype=torch.long),
            ite, torch.tensor([index[test_labels[i]] for i in ite], dtype=torch.long), names)


class Pool:
    """Images with one or more label sets over them: label_sets[task] = (train idx, train y, test idx, test y, class names)."""

    def __init__(self, name, train_imgs, test_imgs):
        self.name, self.train_imgs, self.test_imgs = name, train_imgs, test_imgs
        self.label_sets = {}


def synthetic_pool(task, n_train, n_test, seed):
    k = len(RENDERERS[task][0])
    tr_i, tr_y, names = make_synthetic(task, max(1, n_train // k), seed)
    te_i, te_y, _ = make_synthetic(task, max(1, n_test // k), seed + 1000)
    pool = Pool(task, tr_i, te_i)
    pool.label_sets[task] = (list(range(len(tr_i))), tr_y, list(range(len(te_i))), te_y, names)
    return pool


def scienceqa_pool(n_train, n_test, seed, min_support, cache_dir=None):
    train = load_scienceqa_rows("train", n_train, seed, cache_dir)
    test = load_scienceqa_rows("test", n_test, seed, cache_dir)
    pool = Pool("scienceqa", [r["image"] for r in train], [r["image"] for r in test])
    for field in SCIENCEQA_FIELDS:
        pool.label_sets[f"scienceqa_{field}"] = build_label_set([r[field] for r in train], [r[field] for r in test], min_support)
    return pool


def cifar_pool(path, n_train, n_test, seed):
    import probe_linear as PL
    from datasets import load_from_disk

    dd = load_from_disk(os.path.expanduser(path))
    tr_imgs, ytr = PL.load_split(dd["train"], n_train, seed)
    te_imgs, yte = PL.load_split(dd["test"], n_test, seed)
    pool = Pool("cifar10", tr_imgs, te_imgs)
    names = [str(i) for i in range(10)]
    pool.label_sets["cifar10"] = (list(range(len(tr_imgs))), ytr, list(range(len(te_imgs))), yte, names)
    return pool


# --------------------------------------------------------------------------- #
# Features and readouts (the same kNN and linear probe as tools/probe_linear.py)
# --------------------------------------------------------------------------- #
def knn_acc(xtr, ytr, xte, yte, k=20, n_cls=10):
    """probe_linear.knn_acc on whatever device the features are on (cosine kNN, similarity-weighted vote)."""
    xtr, xte = F.normalize(xtr, dim=-1), F.normalize(xte, dim=-1)
    top, idx = (xte @ xtr.t()).topk(k, dim=1)
    votes = torch.zeros(xte.size(0), n_cls, device=xtr.device)
    votes.scatter_add_(1, ytr[idx], top.clamp(min=0))
    return (votes.argmax(1) == yte).float().mean().item()


def linear_acc(xtr, ytr, xte, yte, n_cls=10, l2=1e-3, steps=300):
    """probe_linear.linear_acc on whatever device the features are on (standardized features, L2-regularized softmax regression, L-BFGS)."""
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    w = torch.zeros(xtr.size(1), n_cls, device=xtr.device, requires_grad=True)
    b = torch.zeros(n_cls, device=xtr.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xtr @ w + b, ytr) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return ((xte @ w + b).argmax(1) == yte).float().mean().item()


def preprocess(imgs, size):
    """All images as one uint8 tensor [N, 3, size, size]: resized like the training input, stored compactly so that every encoder reuses the
    same decoded pixels (the float tensor of enc_pre._load_image_tensor is exactly uint8 / 255)."""
    import enc_pre

    return torch.stack([(enc_pre._load_image_tensor(im, size) * 255.0).round().to(torch.uint8) for im in imgs])


@torch.no_grad()
def extract(enc, imgs, device, size, batch=64, pixels=None):
    """CLS token and mean patch token of every image, resized to size x size, in [0, 1] (training's input convention). `pixels` is the result of
    preprocess(imgs, size) when the caller keeps it (the images are then decoded once for all encoders). Features stay on `device`."""
    pixels = preprocess(imgs, size) if pixels is None else pixels
    cls, patch = [], []
    for i in range(0, len(pixels), batch):
        x = (pixels[i:i + batch].to(device).float() / 255.0)
        tok = enc(x, crop_type="global", return_all_tokens=True)
        cls.append(tok[:, 0].float())
        patch.append(tok[:, 1 + enc.num_registers:].mean(dim=1).float())
    return torch.cat(cls), torch.cat(patch)


def readouts(ftr, ytr, fte, yte, n_cls):
    return {"knn": knn_acc(ftr, ytr, fte, yte, k=min(20, len(ytr)), n_cls=n_cls), "lin": linear_acc(ftr, ytr, fte, yte, n_cls=n_cls)}


def subsample_per_class(y, k, seed):
    """Sorted positions of up to k training rows of every class (all of a class that has fewer), drawn with the seed."""
    rng = random.Random(f"shots:{seed}")
    by_class = {}
    for i, c in enumerate(y.tolist()):
        by_class.setdefault(c, []).append(i)
    keep = []
    for c in sorted(by_class):
        members = by_class[c]
        keep.extend(rng.sample(members, min(k, len(members))))
    return sorted(keep)


def parse_shots(raw):
    shots = [int(s) for s in raw.split(",") if s.strip()]
    if any(k < 1 for k in shots):
        raise ValueError(f"--shots must be positive integers, got {raw!r}")
    return shots



def majority_accuracy(ytr, yte):
    """Accuracy of always predicting the most common training class."""
    major = torch.bincount(ytr).argmax().item()
    return (yte == major).float().mean().item()


def summarize_gains(results, reference="init"):
    """results[(size, encoder, task)] = {'cls_knn', 'cls_lin', 'patch_knn', 'patch_lin'} -> [(size, encoder, task, column, value, gain over the
    reference encoder at the same size and task)] for the two linear columns."""
    rows = []
    for (size, enc, task), v in sorted(results.items()):
        ref = results.get((size, reference, task))
        if ref is None or enc == reference:
            continue
        for col in ("cls_lin", "patch_lin"):
            rows.append((size, enc, task, col, v[col], v[col] - ref[col]))
    return rows


def parse_sizes(raw):
    sizes = [int(s) for s in raw.split(",") if s.strip()]
    if not sizes or any(s < 16 or s > 1024 for s in sizes):
        raise ValueError(f"--sizes must be a comma-separated list of resolutions between 16 and 1024, got {raw!r}")
    return sizes


def build_pools(args):
    wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
    pools = []
    for t in wanted:
        if t in RENDERERS:
            pools.append(synthetic_pool(t, args.n_train_synth, args.n_test_synth, args.seed))
        elif t == "scienceqa":
            pools.append(scienceqa_pool(args.n_train_sqa, args.n_test_sqa, args.seed, args.min_support, args.cache_dir or None))
        elif t == "cifar10":
            if not args.cifar:
                raise ValueError("--tasks includes cifar10 but --cifar (the folder saved with datasets.save_to_disk) was not given")
            pools.append(cifar_pool(args.cifar, args.n_train_cifar, args.n_test_cifar, args.seed))
        else:
            raise ValueError(f"unknown task {t!r}; choose from charts, geometry, scienceqa, cifar10")
    return pools


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("encoders", nargs="+", help="'init' (random weights, the floor) or paths to vision encoder state_dicts")
    p.add_argument("--tasks", default="charts,geometry,scienceqa", help="comma list of charts, geometry, scienceqa, cifar10")
    p.add_argument("--sizes", default="224", help="input resolutions, for example 128,224")
    p.add_argument("--n-train", type=int, default=0, help="shortcut: images per synthetic task (train); 0 = use the per-task defaults")
    p.add_argument("--n-test", type=int, default=0, help="shortcut: images per synthetic task (test)")
    p.add_argument("--n-train-synth", type=int, default=3000)
    p.add_argument("--n-test-synth", type=int, default=900)
    p.add_argument("--n-train-sqa", type=int, default=4000)
    p.add_argument("--n-test-sqa", type=int, default=1000)
    p.add_argument("--n-train-cifar", type=int, default=10000)
    p.add_argument("--n-test-cifar", type=int, default=2000)
    p.add_argument("--min-support", type=int, default=30, help="ScienceQA: drop label classes with fewer training images")
    p.add_argument("--shots", default="", help="also run few-shot versions with this many training images per class, for example 10,50")
    p.add_argument("--shot-draws", type=int, default=3, help="random draws averaged for each few-shot row")
    p.add_argument("--cifar", default="", help="CIFAR-10 folder (datasets.save_to_disk), needed for the cifar10 task")
    p.add_argument("--cache-dir", default="", help="Hugging Face cache for ScienceQA")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="", help="write the results as JSON here (rewritten after every encoder, so a time-limit kill keeps the rows done)")
    p.add_argument("--max-minutes", type=float, default=0.0, help="stop starting new encoders after this many minutes and write what is done (0 = no limit)")
    args = p.parse_args(argv)
    if args.n_train:
        args.n_train_synth = args.n_train
    if args.n_test:
        args.n_test_synth = args.n_test
    sizes = parse_sizes(args.sizes)
    shots = parse_shots(args.shots)
    if args.shot_draws < 1:
        raise ValueError("--shot-draws must be at least 1")

    import enc_pre
    import probe_linear as PL
    from models.Encoders.VisionEncoder import createVisionEncoder

    t0 = time.time()
    pools = build_pools(args)
    for pool in pools:
        for task, (itr, ytr, ite, yte, names) in pool.label_sets.items():
            print(f"[probe] {task}: {len(itr)} train / {len(ite)} test images, {len(names)} classes, chance {1.0 / len(names):.3f}, "
                  f"majority class {majority_accuracy(ytr, yte):.3f}", flush=True)
    results = {}
    device = args.device

    def write_out(partial):
        if not args.out:
            return
        blob = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "partial": partial, "args": vars(args),
                "results": {f"{s}|{e}|{t}": v for (s, e, t), v in results.items()}}
        with open(args.out + ".tmp", "w") as f:
            json.dump(blob, f, indent=1)
        os.replace(args.out + ".tmp", args.out)

    stopped = False
    for size in sizes:
        print(f"\n===== input resolution {size} =====", flush=True)
        t1 = time.time()
        pixels = {(pool.name, split): preprocess(imgs, size) for pool in pools for split, imgs in (("train", pool.train_imgs), ("test", pool.test_imgs))}
        print(f"[probe] decoded and resized every image to {size} px once: {time.time() - t1:.0f} s", flush=True)
        done = []
        for path in args.encoders:
            if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
                print(f"[probe] --max-minutes {args.max_minutes} reached: skipping {path} and the encoders after it", flush=True)
                stopped = True
                break
            torch.manual_seed(args.seed)
            enc = createVisionEncoder(dim=enc_pre.HYPERPARAMS["global"]["d_model"]).to(device).eval()
            if path != "init":
                enc.load_weights(path, map_location=device)
            name = PL.row_name(path)
            t1 = time.time()
            feats = {pool.name: (extract(enc, pool.train_imgs, device, size, pixels=pixels[(pool.name, "train")]),
                                 extract(enc, pool.test_imgs, device, size, pixels=pixels[(pool.name, "test")])) for pool in pools}
            t_extract = time.time() - t1
            del enc
            t1 = time.time()
            for pool in pools:
                (ctr, ptr), (cte, pte) = feats[pool.name]
                for task, (itr, ytr, ite, yte, names) in pool.label_sets.items():
                    n_cls = len(names)
                    ytr_d, yte_d = ytr.to(device), yte.to(device)
                    ctr_t, ptr_t, cte_t, pte_t = ctr[itr], ptr[itr], cte[ite], pte[ite]
                    c = readouts(ctr_t, ytr_d, cte_t, yte_d, n_cls)
                    q = readouts(ptr_t, ytr_d, pte_t, yte_d, n_cls)
                    results[(size, name, task)] = {"cls_knn": c["knn"], "cls_lin": c["lin"], "patch_knn": q["knn"], "patch_lin": q["lin"]}
                    for k in shots:
                        acc = None
                        for draw in range(args.shot_draws):
                            sel = subsample_per_class(ytr, k, args.seed * 1000 + draw)
                            ys = ytr_d[sel]
                            cs = readouts(ctr_t[sel], ys, cte_t, yte_d, n_cls)
                            ps = readouts(ptr_t[sel], ys, pte_t, yte_d, n_cls)
                            one = {"cls_knn": cs["knn"], "cls_lin": cs["lin"], "patch_knn": ps["knn"], "patch_lin": ps["lin"]}
                            acc = one if acc is None else {key: acc[key] + one[key] for key in one}
                        results[(size, name, f"{task}[{k}-shot]")] = {key: val / args.shot_draws for key, val in acc.items()}
            done.append(path)
            print(f"[probe] size {size} {name}: features {t_extract:.0f} s, readouts {time.time() - t1:.0f} s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
            write_out(partial=True)
        shown = [t for pool in pools for t in pool.label_sets] if not shots else \
            [t for pool in pools for task in pool.label_sets for t in [task] + [f"{task}[{k}-shot]" for k in shots]]
        for task in shown:
            print(f"\n{task} @ {size}", flush=True)
            print(f"{'encoder':44s} {'cls knn':>8s} {'cls lin':>8s} {'patch knn':>10s} {'patch lin':>10s}", flush=True)
            for path in done:
                v = results[(size, PL.row_name(path), task)]
                print(f"{PL.row_name(path):44s} {v['cls_knn']:8.3f} {v['cls_lin']:8.3f} {v['patch_knn']:10.3f} {v['patch_lin']:10.3f}", flush=True)
        if stopped:
            break
    if any(e == "init" for e in args.encoders):
        print("\n===== gain over init (linear probe accuracy; the domain gap is the difference between the cifar10 rows and the others) =====", flush=True)
        print(f"{'size':>5s} {'encoder':44s} {'task':20s} {'column':9s} {'accuracy':>9s} {'gain':>7s}", flush=True)
        for size, enc, task, col, value, gain in summarize_gains(results):
            print(f"{size:5d} {enc:44s} {task:20s} {col:9s} {value:9.3f} {gain:+7.3f}", flush=True)
    print(f"\n[probe] {time.time() - t0:.0f} s", flush=True)
    write_out(partial=stopped)
    if args.out:
        print(f"[probe] results written to {args.out}" + (" (PARTIAL: stopped by --max-minutes)" if stopped else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
