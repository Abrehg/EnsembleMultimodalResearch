"""
Stage 0 of text_to_text: parallel screening with automatic elimination (CHANGELOG_screen_stage0.md).

Many short single-GPU runs of the offline harness (collapse_fix_harness.py) on a small logi_glue-only pool, each with a different
hyperparameter / architecture-flag configuration. Runs that collapse, blow up or fall behind are stopped early (asynchronous
successive halving), and the best survivor's weights are promoted to weights/ as the stage-1 warm start.

  python screen_stage0.py run    --run-dir RUN --shard 0 --n-shards 2     # one shard (one node); launched once per node
  python screen_stage0.py select --run-dir RUN                            # after every shard has finished
  python screen_stage0.py list   --n-candidates 24 --seed 0               # print the candidate configurations

Refine round (screen_stage0_refine.sh, CHANGELOG_screen_stage0.md Round 7): the same machinery, but the candidates are the previous winner's
config (the control), one-factor changes of it and random combinations of a few changes (--around stage0_winner.json), and every candidate
starts from the previous winner's weights (--init-prefix, with --val-rows pinning the validation rows). Candidates save only their 'best' set.

Candidate = {"id", "config_env", "overrides"}:
  config_env  T2T_* environment variables read by the model/trainer (architecture flags, grad clip, ...). These travel to stage 1.
  overrides   keys of T2T_OVERRIDES (reward coefficients, hp.learning_rate, ...). These also travel to stage 1.
Run-only settings (pool, steps, eval cadence, paths) are added by this script and are not part of the winner's config.

Decision rules (pure functions, unit-tested in test_screen_stage0.py):
  hard kill   a non-finite metric, or a mean gradient norm over the last 50 steps above --max-gnorm (not applied to candidates that clip:
              their norm is measured before clipping and spikes there are harmless). Collapse is NOT a kill rule by default: the gate
              arms (Round 34 of CHANGELOG_collapse_fix_harness.md) looked "collapsed" (one token, no state use) for hundreds of steps while
              still learning the answer prior, and a kill on that would have stopped every candidate. A collapsed decoder scores badly
              anyway, because its first-token cross-entropy stays far above the prior. --collapse-window N turns the old rule back on.
  halving     at each rung in --halve-at, a candidate that just reached the rung is killed unless its score is in the top
              --keep fraction of every score recorded at that rung so far (ASHA: no waiting for slower candidates). At least the top half
              always survives, so a search cannot end with nobody left unless every candidate crashes or goes non-finite.
  cleanup     a killed candidate's checkpoint files (t2t_stage0_*) are deleted once its process has exited, since only completed candidates
              can be promoted and a candidate holds up to about 4 GB. --keep-killed-weights keeps them. Crashed candidates are left alone.
  score       mean of the harness's per-eval `score` over the last 3 evals. Per eval: prior_ce - first-token cross-entropy of logi_glue,
              in nats (0 = the decoder has learned the answer prior, positive = it is using the input).
  winner      best completed candidate by score (ties: state-use gap); its score must reach --min-score (default -1.5, i.e. within
              1.5 nats of the prior: a sane, stable decoder to warm-start stage 1 from, not a finished one).
"""
import argparse
import filecmp
import glob
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNNER = os.path.join(HERE, "collapse_fix_harness.py")
PROGRESS_PATH = os.path.join(HERE, "text_to_text_progress.json")
STAGE0_PREFIX = "t2t_stage0"     # checkpoint file prefix every candidate saves under (HARNESS_SAVE_PREFIX)

# --------------------------------------------------------------------------- #
# Search space
# --------------------------------------------------------------------------- #
# (kind, values): 'choice' picks one, 'logu' is log-uniform over (lo, hi). A choice of None omits the setting.
OVERRIDE_SPACE = {
    "hp.learning_rate": ("logu", (2e-4, 1.5e-3)),
    "hp.weight_decay": ("choice", [0.0, 0.01, 0.03]),
    "hp.warmup_steps": ("choice", [100, 300, 600]),
    "hp.label_smoothing": ("choice", [0.0, 0.1]),
    "hp.batch_size": ("choice", [8, 16]),
    "reward.ponder_cost_coef": ("choice", [0.0, 0.01, 0.05]),
    "reward.decoder_diversity_coef": ("choice", [0.0, 0.5]),
    "reward.decoder_diversity_contrastive_coef": ("choice", [0.0, 0.5]),
    "reward.blank_answer_penalty_coef_end": ("choice", [0.5, 1.0]),
    "reward.scheduled_sampling_prob": ("choice", [0.0, 0.35]),
    "reward.entropy_coef": ("choice", [0.0, 0.02]),
}
ENV_SPACE = {
    "T2T_DECODER_RECURSIVE_STEPS": ("choice", [1, 2, 4, 6]),
    "T2T_DECODER_EMB_INIT": ("choice", ["default", "scaled"]),
    "T2T_DECODER_LR_SCALE": ("choice", [1.0, 0.3, 0.1]),
    "T2T_GRAD_CLIP": ("choice", [0.0, 1.0, 5.0]),
    "T2T_DECODER_DROPOUT": ("choice", [0.0, 0.1, 0.2]),
    "T2T_DECODER_ACT_EPS": ("choice", [0.01, 0.1]),
    "T2T_DECODER_FFN_GATE": ("choice", [0, 1]),
    "T2T_DECODER_XATTN_SCALE": ("choice", [None, 4.0]),
    "T2T_DECODER_LOGIT_CAP": ("choice", [None, 30.0]),
}
# Hand-picked configurations that always run (so the search has known reference points).
ANCHORS = [
    {},                                                                                    # the current defaults, causal decoder
    {"T2T_DECODER_EMB_INIT": "scaled"},
    {"T2T_DECODER_EMB_INIT": "scaled", "T2T_GRAD_CLIP": 1.0},
    {"T2T_DECODER_EMB_INIT": "scaled", "T2T_GRAD_CLIP": 1.0, "T2T_DECODER_LR_SCALE": 0.3},
    {"T2T_DECODER_EMB_INIT": "scaled", "T2T_DECODER_RECURSIVE_STEPS": 1},                  # recursion off: causal by construction
    {"T2T_DECODER_EMB_INIT": "scaled", "T2T_DECODER_RECURSIVE_STEPS": 2},
]


def _draw(rng, spec):
    kind, values = spec
    if kind == "choice":
        return rng.choice(values)
    lo, hi = values
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def sample_candidates(n, seed):
    """n candidates: the anchors first, then seeded random draws over OVERRIDE_SPACE x ENV_SPACE. Deterministic in seed."""
    rng = random.Random(seed)
    out = []
    for anchor in ANCHORS[:n]:
        out.append({"config_env": {k: _fmt(v) for k, v in anchor.items()}, "overrides": {}})
    while len(out) < n:
        overrides = {k: v for k, v in ((k, _draw(rng, s)) for k, s in OVERRIDE_SPACE.items()) if v is not None}
        env = {k: _fmt(v) for k, v in ((k, _draw(rng, s)) for k, s in ENV_SPACE.items()) if v is not None}
        out.append({"config_env": env, "overrides": overrides})
    for i, c in enumerate(out):
        c["id"] = f"c{i:02d}"
    return out


def _fmt(v):
    return str(v)


# --------------------------------------------------------------------------- #
# Refine round (CHANGELOG_screen_stage0.md, Round 7): candidates around an existing winner, all warm-started from its weights
# --------------------------------------------------------------------------- #
# What may change. Everything else in the base config is copied unchanged. In particular T2T_DECODER_FFN_GATE decides which tensors
# the checkpoint has (the gate is an extra parameter), so a candidate that flipped it could not load the winner's weights; the
# other decoder flags (recursion depth, cross-attention gain, logit cap, dropout, ACT epsilon, embedding init) leave the tensors
# alone (checked by building the expert under each flag and comparing names and shapes).
AROUND_ENV = {
    "T2T_DECODER_LR_SCALE": [0.1, 0.3, 1.0],
    "T2T_GRAD_CLIP": [0.0, 1.0, 5.0, 50.0],
    "T2T_DECODER_DROPOUT": [0.0, 0.1, 0.2],
    "T2T_DECODER_RECURSIVE_STEPS": [1, 2, 4],
    "T2T_DECODER_XATTN_SCALE": [None, 4.0],
    "T2T_DECODER_LOGIT_CAP": [None, 30.0],
}
AROUND_OVERRIDES = {
    "hp.weight_decay": [0.0, 0.01, 0.03, 0.1],
    "hp.warmup_steps": [0, 100, 300],
    "hp.label_smoothing": [0.0, 0.1, 0.2],
    "hp.batch_size": [8, 16, 32],
    "reward.ponder_cost_coef": [0.0, 0.01, 0.05],
    "reward.scheduled_sampling_prob": [0.0, 0.2, 0.35, 0.5],
    "reward.blank_answer_penalty_coef_end": [0.5, 1.0, 2.0],
    "reward.entropy_coef": [0.0, 0.01, 0.02],
    "reward.decoder_diversity_coef": [0.0, 0.5],
    "reward.decoder_diversity_contrastive_coef": [0.0, 0.5],
}
LR_KEY = "hp.learning_rate"
LR_FACTOR_RANGE = (0.4, 2.5)      # random candidates scale the base learning rate by a log-uniform factor in this range
# One-factor changes that always run, after the control (the base unchanged): (env change, override change, lr multiplier).
AROUND_ANCHORS = [
    ({}, {}, 1.0),
    ({}, {}, 0.5), ({}, {}, 2.0),
    ({"T2T_DECODER_LR_SCALE": 1.0}, {}, 1.0), ({"T2T_DECODER_LR_SCALE": 0.1}, {}, 1.0),
    ({"T2T_GRAD_CLIP": 1.0}, {}, 1.0), ({"T2T_GRAD_CLIP": 5.0}, {}, 1.0),
    ({"T2T_DECODER_DROPOUT": 0.0}, {}, 1.0), ({"T2T_DECODER_DROPOUT": 0.2}, {}, 1.0),
    ({}, {"hp.label_smoothing": 0.0}, 1.0),
    ({}, {"hp.weight_decay": 0.1}, 1.0), ({}, {"hp.weight_decay": 0.0}, 1.0),
    ({}, {"hp.batch_size": 8}, 1.0), ({}, {"hp.batch_size": 32}, 1.0),
    ({}, {"reward.scheduled_sampling_prob": 0.0}, 1.0), ({}, {"reward.scheduled_sampling_prob": 0.5}, 1.0),
    ({"T2T_DECODER_RECURSIVE_STEPS": 2}, {}, 1.0), ({"T2T_DECODER_RECURSIVE_STEPS": 4}, {}, 1.0),
    ({}, {"reward.ponder_cost_coef": 0.0}, 1.0), ({}, {"reward.entropy_coef": 0.02}, 1.0),
    ({}, {"reward.blank_answer_penalty_coef_end": 0.5}, 1.0), ({}, {"hp.warmup_steps": 300}, 1.0),
]


def load_base(path):
    """The config of an earlier winner (stage0_winner.json): {"config_env": {...}, "overrides": {...}}."""
    with open(path) as f:
        w = json.load(f)
    return {"config_env": dict(w.get("config_env", {})), "overrides": dict(w.get("overrides", {}))}


def _signature(env, overrides):
    return json.dumps([sorted(env.items()), sorted(overrides.items())], sort_keys=True)


def sample_around(base, n, seed):
    """n candidates around ``base``: the control (base unchanged), the one-factor anchors, then seeded random candidates that change
    two to four settings at once (the learning rate by a log-uniform factor in LR_FACTOR_RANGE). Duplicates are dropped. Deterministic
    in (base, n, seed); every shard rebuilds the same list."""
    rng = random.Random(seed)
    base_env, base_ov = base["config_env"], base["overrides"]
    out, seen = [], set()

    def add(env_change, ov_change, lr_mult):
        env, ov = dict(base_env), dict(base_ov)
        for k, v in env_change.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = _fmt(v)
        ov.update(ov_change)
        if lr_mult != 1.0 and LR_KEY in ov:
            ov[LR_KEY] = float(f"{ov[LR_KEY] * lr_mult:.4g}")
        sig = _signature(env, ov)
        if sig in seen or len(out) >= n:
            return False
        seen.add(sig)
        out.append({"config_env": env, "overrides": ov})
        return True

    for env_change, ov_change, lr_mult in AROUND_ANCHORS:
        add(env_change, ov_change, lr_mult)
    dims = [("env", k) for k in AROUND_ENV] + [("ov", k) for k in AROUND_OVERRIDES] + [("lr", LR_KEY)]
    attempts = 0
    while len(out) < n and attempts < 200 * max(n, 1):
        attempts += 1
        env_change, ov_change, lr_mult = {}, {}, 1.0
        for kind, key in rng.sample(dims, rng.choice([2, 3, 4])):
            # Draw only values that differ from the base, so a candidate that "changes three settings" really does.
            if kind == "env":
                options = [v for v in AROUND_ENV[key] if (None if v is None else _fmt(v)) != base_env.get(key)]
                if options:
                    env_change[key] = rng.choice(options)
            elif kind == "ov":
                options = [v for v in AROUND_OVERRIDES[key] if v != base_ov.get(key)]
                if options:
                    ov_change[key] = rng.choice(options)
            else:
                lr_mult = math.exp(rng.uniform(math.log(LR_FACTOR_RANGE[0]), math.log(LR_FACTOR_RANGE[1])))
        add(env_change, ov_change, lr_mult)
    for i, c in enumerate(out):
        c["id"] = f"c{i:02d}"
    return out


def candidates_for(args):
    """The candidate list for this run: around an earlier winner when --around is given, else the first-round search."""
    if getattr(args, "around", None):
        return sample_around(load_base(args.around), args.n_candidates, args.seed)
    return sample_candidates(args.n_candidates, args.seed)


def shard_of(candidates, shard, n_shards):
    """Candidates assigned to one shard (one node): round robin by index."""
    return [c for i, c in enumerate(candidates) if i % n_shards == shard]


# --------------------------------------------------------------------------- #
# Decision logic (pure)
# --------------------------------------------------------------------------- #
def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def hard_kill_reason(records, max_gnorm=5000.0, clipped=False, collapse_window=0, unique_floor=0.03, gap_floor=0.05):
    """Reason string if the evals so far show a candidate that should be stopped, else None.

    clipped: the candidate clips gradients, so its (pre-clip) gradient norm is not a reason to stop it.
    collapse_window: 0 (default) = no collapse rule; N = kill after N consecutive evals with unique_pred_fraction under
    unique_floor and a state-use gap of at most gap_floor (see the module docstring for why this is off by default)."""
    if not records:
        return None
    last = records[-1]
    for key in ("val_loss", "unique_pred_fraction"):
        if key in last and not _finite(last[key]):
            return f"nonfinite {key}"
    if "score" in last and last["score"] is not None and not _finite(last["score"]):
        return "nonfinite score"
    g = last.get("gnorm_win50")
    if g is not None:
        if isinstance(g, float) and math.isinf(g):
            return "gradient norm infinite"
        if not clipped and _finite(g) and g > max_gnorm:
            return f"gradient blow-up (mean norm {g:.0f})"
    if collapse_window and len(records) >= collapse_window:
        tail = records[-collapse_window:]
        if all(_finite(r.get("unique_pred_fraction")) and r["unique_pred_fraction"] < unique_floor
               and _finite((r.get("state_use") or {}).get("gap")) and (r["state_use"]["gap"] <= gap_floor)
               for r in tail):
            return (f"collapsed: unique_pred_fraction under {unique_floor} and state-use gap at most {gap_floor} "
                    f"for {collapse_window} evals")
    return None


def is_clipped(cand):
    """Does this candidate clip gradients? (T2T_GRAD_CLIP in its config; the harness also reads HARNESS_GRAD_CLIP.)"""
    for key in ("T2T_GRAD_CLIP", "HARNESS_GRAD_CLIP"):
        try:
            if float(cand["config_env"].get(key, 0) or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def candidate_score(records, k=3):
    """Mean of the last k per-eval scores, or None when there is no score yet."""
    scores = [r["score"] for r in records if r.get("score") is not None and _finite(r["score"])]
    if not scores:
        return None
    tail = scores[-k:]
    return sum(tail) / len(tail)


def reached_rung(records, rung):
    return any(r.get("global_step", 0) >= rung for r in records)


def records_up_to(records, rung):
    return [r for r in records if r.get("global_step", 0) <= rung]


def survives_rung(cid, rung_table, keep_frac):
    """ASHA promotion test. rung_table maps candidate id -> score at this rung (None = no score).
    A candidate survives if its score is within the top ceil(n * keep_frac) of every entry so far, itself included.
    No score ranks last (and dies as soon as there is anyone to rank against)."""
    n = len(rung_table)
    keep = max(1, math.ceil(n * keep_frac))
    ranked = sorted(rung_table, key=lambda c: (rung_table[c] is None, -(rung_table[c] if rung_table[c] is not None else 0), c))
    return ranked.index(cid) < keep


# --------------------------------------------------------------------------- #
# Results I/O
# --------------------------------------------------------------------------- #
def results_path(run_dir, cid):
    return os.path.join(run_dir, "results", f"collapse_fix_harness_results_{cid}.jsonl")


def read_results(path):
    if not os.path.isfile(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue   # a line being written
    return [r for r in out if "global_step" in r]


# --------------------------------------------------------------------------- #
# Launching
# --------------------------------------------------------------------------- #
def build_env(cand, run_dir, gpu, args, base_env=None):
    env = dict(os.environ if base_env is None else base_env)
    env.update(cand["config_env"])
    if cand["overrides"]:
        env["T2T_OVERRIDES"] = json.dumps(cand["overrides"])
    else:
        env.pop("T2T_OVERRIDES", None)
    cid = cand["id"]
    env.update({
        "HARNESS_RUN_TAG": cid,
        "HARNESS_RESULTS_DIR": os.path.join(run_dir, "results"),
        "HARNESS_SAVE_DIR": os.path.join(run_dir, "weights", cid),
        "HARNESS_SAVE_PREFIX": STAGE0_PREFIX,
        "HARNESS_STOP_FILE": os.path.join(run_dir, "stop", cid),
        "HARNESS_LOGI_ONLY": "1",
        "HARNESS_POOL_SIZE": str(args.pool_size),
        "HARNESS_TARGET_STEPS": str(args.rungs[-1]),
        "HARNESS_EVAL_EVERY": str(args.eval_every),
        "HARNESS_VAL_SAMPLE": str(args.val_sample),
        "HARNESS_MAX_HOURS": str(args.max_hours),
        "HARNESS_PER_SOURCE_ROWS": str(args.per_source_rows),
    })
    # Refine round: warm start, a pinned validation size, and best-only saves (skip the 'latest' set with its optimizer state).
    if getattr(args, "init_prefix", None):
        env["HARNESS_INIT_PREFIX"] = args.init_prefix
    if getattr(args, "val_rows", 0):
        env["HARNESS_VAL_ROWS"] = str(args.val_rows)
    env["HARNESS_SAVE_BEST_ONLY"] = "0" if getattr(args, "save_latest", False) else "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if args.device:
        env["HARNESS_DEVICE"] = args.device
    return env


def launch(cand, run_dir, gpu, args):
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "stop"), exist_ok=True)
    log = open(os.path.join(run_dir, "logs", f"{cand['id']}.log"), "w")
    proc = subprocess.Popen([sys.executable, "-u", args.runner], env=build_env(cand, run_dir, gpu, args),
                            stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    return proc, log


def stop_process(proc, grace=10.0):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def delete_candidate_weights(run_dir, cid, prefix=STAGE0_PREFIX):
    """Delete a candidate's saved checkpoint files: every regular file in <run_dir>/weights/<cid> named '<prefix>_*', which also covers
    a half-written temp file left by a killed save. The directory itself and anything else in it stay (the directory may be a symlink
    to scratch). A candidate holds up to about 4 GB of checkpoints and the disk quota is shared, so a killed candidate's weights, which
    can never be promoted (only completed candidates are), are not worth keeping. Returns (files deleted, bytes freed)."""
    d = os.path.join(run_dir, "weights", cid)
    if not os.path.isdir(d):
        return 0, 0
    n = nbytes = 0
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if not name.startswith(prefix + "_") or os.path.islink(p) or not os.path.isfile(p):
            continue
        try:
            size = os.path.getsize(p)
            os.remove(p)
        except OSError as e:
            print(f"[screen] could not delete {p}: {e}", flush=True)
            continue
        n += 1
        nbytes += size
    return n, nbytes


# --------------------------------------------------------------------------- #
# One shard
# --------------------------------------------------------------------------- #
def run_shard(args):
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)
    cands = shard_of(candidates_for(args), args.shard, args.n_shards)
    gpus = list(range(args.gpus)) if args.gpus else [None]
    state = {c["id"]: {"status": "pending", "reason": None, "config_env": c["config_env"], "overrides": c["overrides"]}
             for c in cands}
    pending = list(cands)
    running = {}                      # cid -> (proc, log, gpu, cand)
    rung_tables = {r: {} for r in args.rungs}   # rung -> {cid: score}  (every candidate that reached it, incl. later killed)
    state_path = os.path.join(run_dir, f"state_shard{args.shard}.json")
    free = list(gpus)

    def save_state():
        tmp = state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"shard": args.shard, "n_shards": args.n_shards, "args": {"rungs": args.rungs, "keep": args.keep,
                                                                               "halve_at": args.halve_at},
                       "candidates": state}, f, indent=1, default=str)
        os.replace(tmp, state_path)

    def drop_from_rungs(cid):
        # A disqualified candidate (NaN, blow-up, collapse, crash) must not set the bar the others are judged against.
        for table in rung_tables.values():
            table.pop(cid, None)

    def kill(cid, reason, hard=True):
        proc, log, gpu, cand = running.pop(cid)
        stop_process(proc)
        log.close()
        state[cid].update(status="killed", reason=reason)
        free.append(gpu)
        if hard:
            drop_from_rungs(cid)
        print(f"[screen] shard {args.shard}: killed {cid}: {reason}", flush=True)
        if not args.keep_killed_weights:
            # stop_process has waited for the process to exit, so nothing is still writing into the directory.
            n, nbytes = delete_candidate_weights(run_dir, cid)
            state[cid]["weights_deleted"] = n
            if n:
                print(f"[screen] shard {args.shard}: deleted {n} checkpoint file(s) of {cid} ({nbytes / 1048576:.0f} MB)", flush=True)

    print(f"[screen] shard {args.shard}/{args.n_shards}: {len(cands)} candidates on {len(gpus)} slot(s)", flush=True)
    while pending or running:
        while pending and free:
            cand = pending.pop(0)
            gpu = free.pop(0)
            proc, log = launch(cand, run_dir, gpu, args)
            running[cand["id"]] = (proc, log, gpu, cand)
            state[cand["id"]].update(status="running", gpu=gpu)
            print(f"[screen] shard {args.shard}: started {cand['id']} on slot {gpu} "
                  f"env={cand['config_env']} overrides={cand['overrides']}", flush=True)
        time.sleep(args.poll)

        for cid in list(running):
            proc, log, gpu, cand = running[cid]
            records = read_results(results_path(run_dir, cid))
            state[cid]["step"] = records[-1]["global_step"] if records else 0
            state[cid]["score"] = candidate_score(records, args.score_window)
            reason = hard_kill_reason(records, args.max_gnorm, clipped=is_clipped(cand),
                                      collapse_window=args.collapse_window)
            if reason:
                kill(cid, reason)
                continue
            # rungs this candidate has newly reached
            for rung in args.rungs:
                if rung in args.halve_at and cid not in rung_tables[rung] and reached_rung(records, rung):
                    rung_tables[rung][cid] = candidate_score(records_up_to(records, rung), args.score_window)
                    state[cid][f"score@{rung}"] = rung_tables[rung][cid]
            for rung in args.halve_at:
                if cid in running and cid in rung_tables[rung] and state[cid].get(f"decided@{rung}") is None:
                    ok = survives_rung(cid, rung_tables[rung], args.keep)
                    state[cid][f"decided@{rung}"] = ok
                    if not ok:
                        kill(cid, f"halved at rung {rung} (score {rung_tables[rung][cid]})", hard=False)
                        break
            if cid in running and proc.poll() is not None:
                running.pop(cid)
                log.close()
                free.append(gpu)
                done = reached_rung(records, args.rungs[-1])
                if proc.returncode == 0 and done:
                    state[cid]["status"] = "completed"
                else:
                    state[cid].update(status="crashed", reason=f"exit code {proc.returncode}, last step "
                                                               f"{records[-1]['global_step'] if records else 0}")
                    drop_from_rungs(cid)
                print(f"[screen] shard {args.shard}: {cid} {state[cid]['status']}", flush=True)
        save_state()
    save_state()
    print(f"[screen] shard {args.shard}: done. " + str({k: sum(1 for v in state.values() if v['status'] == k)
                                                       for k in ('completed', 'killed', 'crashed')}), flush=True)
    return state


# --------------------------------------------------------------------------- #
# Selection and promotion
# --------------------------------------------------------------------------- #
def collect_candidates(run_dir):
    merged = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "state_shard*.json"))):
        with open(path) as f:
            merged.update(json.load(f)["candidates"])
    return merged


def ranked_candidates(run_dir, window=3):
    """Every completed candidate that has a score, best first (score, then last state-use gap, then id): [(cid, info)]."""
    state = collect_candidates(run_dir)
    rows = []
    for cid, st in state.items():
        if st["status"] != "completed":
            continue
        records = read_results(results_path(run_dir, cid))
        score = candidate_score(records, window)
        last_gap = (records[-1].get("state_use") or {}).get("gap") if records else None
        if score is None:
            continue
        key = (score, last_gap if _finite(last_gap) else -1e9, cid)
        rows.append((key, cid, {"score": score, "gap": last_gap, "step": records[-1]["global_step"]}))
    rows.sort(key=lambda r: r[0], reverse=True)
    return [(cid, info) for _, cid, info in rows]


def pick_winner(run_dir, window=3, min_score=-1.5):
    """Best candidate that finished (status completed) by score. Returns (cid, info, note); cid None if nothing qualifies."""
    ranked = ranked_candidates(run_dir, window)
    if not ranked:
        return None, None, "no candidate completed with a score"
    cid, info = ranked[0]
    if info["score"] < min_score:
        return None, info, f"best candidate {cid} has score {info['score']:.3f}, below the bar {min_score}"
    return cid, info, "ok"


BEST_COMPONENTS = ("combine", "router", "expert_registry", "text_output")


def weights_freshness(run_dir, cid, tol=1e-3):
    """Are the saved 'best' weights of this candidate really its best? Returns (ok, reason).
    The harness saves 'best' whenever a per-eval score improves, passing val_loss = 1 - score, so the file name carries
    'valLoss<1 - score>'. A save that failed (the Round-4 disk-quota outage) leaves the files of an earlier, worse step on disk.
    Fresh = all four components present, one common tag, and that tag equals 1 - the highest per-eval score in the results."""
    src = os.path.join(run_dir, "weights", cid)
    tags = {}
    for f in glob.glob(os.path.join(src, f"{STAGE0_PREFIX}_*_best_*")):
        m = re.match(rf"^{STAGE0_PREFIX}_({'|'.join(BEST_COMPONENTS)})_best_.*valLoss(-?\d+\.\d+)\.pt$", os.path.basename(f))
        if m:
            tags.setdefault(m.group(1), set()).add(float(m.group(2)))
    missing = [c for c in BEST_COMPONENTS if c not in tags]
    if missing:
        return False, f"no saved 'best' weights for {', '.join(missing)} under {src}"
    all_tags = set().union(*tags.values())
    if len(all_tags) != 1:
        return False, f"the components were saved at different steps (valLoss tags {sorted(all_tags)})"
    scores = [r["score"] for r in read_results(results_path(run_dir, cid)) if _finite(r.get("score"))]
    if not scores:
        return False, "no per-eval scores recorded"
    saved, best = 1.0 - next(iter(all_tags)), max(scores)
    if abs(saved - best) > tol:
        return False, f"stale weights: the saved set scored {saved:.3f} but the candidate's best eval was {best:.3f} (a later save failed)"
    return True, f"fresh (saved score {saved:.3f})"


def promote(run_dir, cid, weights_dir, overwrite=False):
    """Copy the winner's t2t_stage0_* best files into weights_dir. Each file goes via .partial, is verified, then renamed."""
    src_dir = os.path.join(run_dir, "weights", cid)
    files = sorted(glob.glob(os.path.join(src_dir, "t2t_stage0_*_best_*")))
    if not files:
        raise FileNotFoundError(f"winner {cid} has no saved 'best' weights under {src_dir}")
    os.makedirs(weights_dir, exist_ok=True)
    existing = glob.glob(os.path.join(weights_dir, "t2t_stage0_*"))
    if existing and not overwrite:
        raise FileExistsError(f"{weights_dir} already has stage-0 weights ({len(existing)} files); pass --overwrite")
    # Copy and verify every new file first; only then remove the old set and rename. A copy that fails halfway therefore leaves the
    # old stage-0 weights in place (with --overwrite the old set is a winner we still want if the new one cannot be written).
    staged = []
    for f in files:
        dest = os.path.join(weights_dir, os.path.basename(f))
        tmp = dest + ".partial"
        try:
            shutil.copyfile(f, tmp)
            if os.path.getsize(tmp) != os.path.getsize(f) or not filecmp.cmp(f, tmp, shallow=False):
                raise IOError(f"verification failed copying {f}")
        except BaseException:
            for _, t in staged + [(dest, tmp)]:
                if os.path.exists(t):
                    os.remove(t)
            raise
        staged.append((dest, tmp))
    keep = {t for _, t in staged}
    for old in existing:
        if old not in keep:         # an old set member (replaced below if it has the same name) or a stale .partial
            os.remove(old)
    copied = []
    for dest, tmp in staged:
        os.replace(tmp, dest)
        copied.append(os.path.basename(dest))
    return copied


def mark_progress(path, stage):
    data = {"completed": []}
    if os.path.isfile(path):
        with open(path) as f:
            data = json.load(f)
    if stage not in data["completed"]:
        data["completed"].append(stage)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def run_select(args):
    cid, info, note = pick_winner(args.run_dir, args.score_window, args.min_score)
    if cid is None:
        print(f"[screen] NO WINNER: {note}", flush=True)
        return 3
    # Round 6: take the best candidate whose saved weights are really its best. A failed save (disk quota) leaves an earlier step's
    # files behind, and promoting those would open the stage-1 gate on weights that are not what was scored.
    cid = None
    for c, i in ranked_candidates(args.run_dir, args.score_window):
        if i["score"] < args.min_score:
            break
        ok, why = weights_freshness(args.run_dir, c)
        if ok:
            cid, info = c, i
            break
        print(f"[screen] SKIPPING {c} (score {i['score']:.3f}): {why}", flush=True)
    if cid is None:
        print("[screen] NO WINNER: every candidate above the bar has missing or stale weights; rerun the best one with its saved "
              "config (state_shard*.json) into its weights directory, then run select again", flush=True)
        return 4
    state = collect_candidates(args.run_dir)
    copied = promote(args.run_dir, cid, args.weights_dir, overwrite=args.overwrite)
    winner = {"candidate": cid, "score": info["score"], "gap": info["gap"], "step": info["step"],
              "config_env": state[cid]["config_env"], "overrides": state[cid]["overrides"],
              "weights": copied, "run_dir": args.run_dir, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = args.winner_json
    if os.path.isfile(out):
        # A refine round replaces the previous winner's file; keep it, since it records the config the older weights belong to.
        shutil.copyfile(out, f"{out}.prev-{time.strftime('%Y%m%d-%H%M%S')}")
    with open(out + ".tmp", "w") as f:
        json.dump(winner, f, indent=2)
    os.replace(out + ".tmp", out)
    mark_progress(args.progress_path, "screen")
    print(f"[screen] WINNER {cid}: score {info['score']:.3f}, gap {info['gap']}; promoted {len(copied)} files; "
          f"config written to {out}; progress marked 'screen'", flush=True)
    summary = sorted(((s.get("score") if _finite(s.get("score")) else -9, c, s["status"], s.get("reason"))
                      for c, s in state.items()), reverse=True)
    for sc, c, status, why in summary:
        print(f"  {c}: {status:9s} score={sc:+.3f} {why or ''}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _csv_ints(s):
    return [int(x) for x in s.split(",") if x]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["run", "select", "list"])
    p.add_argument("--run-dir", default=os.path.join(HERE, "runs", "stage0"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--n-candidates", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpus", type=int, default=int(os.environ.get("SLURM_GPUS_ON_NODE", "0") or 0),
                   help="GPU slots on this node (0 = one CPU slot)")
    p.add_argument("--rungs", type=_csv_ints, default=[500, 1000, 2000, 3000])
    p.add_argument("--halve-at", type=_csv_ints, default=[1000, 2000])
    p.add_argument("--keep", type=float, default=0.5, help="fraction kept at each halving rung")
    p.add_argument("--score-window", type=int, default=3)
    p.add_argument("--max-gnorm", type=float, default=5000.0)
    p.add_argument("--collapse-window", type=int, default=0, help="0 = no collapse kill (default); N = kill after N collapsed evals")
    p.add_argument("--per-source-rows", type=int, default=200, help="validation rows per source for each eval report")
    p.add_argument("--pool-size", type=int, default=4000)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--val-sample", type=int, default=200)
    p.add_argument("--max-hours", type=float, default=40.0)
    p.add_argument("--poll", type=float, default=30.0, help="seconds between checks of the candidates' results")
    p.add_argument("--runner", default=DEFAULT_RUNNER)
    p.add_argument("--device", default="")
    p.add_argument("--weights-dir", default=os.path.join(HERE, "weights"))
    p.add_argument("--winner-json", default=os.path.join(HERE, "stage0_winner.json"))
    p.add_argument("--progress-path", default=PROGRESS_PATH)
    p.add_argument("--min-score", type=float, default=-1.5,
                   help="the winner's score (CE gain over the answer prior, nats) must reach this to be promoted")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--around", default=None, metavar="WINNER_JSON",
                   help="refine round: build the candidates around this earlier winner (stage0_winner.json) instead of the "
                        "first-round random search; pair with --init-prefix so they all start from its weights")
    p.add_argument("--init-prefix", default=None,
                   help="warm-start every candidate from <prefix>_{combine,router,expert_registry}_best_* in weights/ "
                        "(the harness refuses to start without them)")
    p.add_argument("--val-rows", type=int, default=0,
                   help="fixed validation rows for the logi-only pool (0 = a tenth of the pool). Pin it when the pool grows, so the "
                        "validation rows stay the same ones an earlier round used and never enter the training rows")
    p.add_argument("--save-latest", action="store_true",
                   help="also save each candidate's 'latest' set (about 2 GB more; default: only the 'best' set that gets promoted)")
    p.add_argument("--keep-killed-weights", action="store_true",
                   help="keep the checkpoint files of killed candidates (default: delete them when the candidate is killed)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.mode == "list":
        for c in candidates_for(args):
            print(c["id"], json.dumps({"env": c["config_env"], "overrides": c["overrides"]}))
        return 0
    if args.mode == "run":
        run_shard(args)
        return 0
    return run_select(args)


if __name__ == "__main__":
    sys.exit(main())
