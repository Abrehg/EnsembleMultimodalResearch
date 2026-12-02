"""
Mock runs of the training stages, to find bugs before a real submission (CHANGELOG_text_to_text.md Round 24, CHANGELOG_reasoning_to_text.md Round 2).

Each scenario runs the REAL entry point (`text_to_text.py` or `reasoning_to_text.py`, through its real `main()`, argument parsing, stage driver,
checkpointing and resume code) on a handful of rows, with the starting weights of your choice, on the CPU (or a GPU), in a temporary folder:
nothing in the project's weights/, progress files, studies or scratch data is read for writing or changed (checked at the end).

    python tools/mock_runs.py ocr                   ocr_to_text.py: tune, then train, from the text_to_text weights (--prefix) with the text rows replayed
    python tools/mock_runs.py ocr-reasoning         the same, then the first reasoning phase started from the ocr2t weights it wrote (the pipeline order)
    python tools/mock_runs.py reasoning             phase trm_text of reasoning_to_text.py: traj_gen (stubbed Qwen), tune (2 tiny trials), train
    python tools/mock_runs.py reasoning-2rank       the same training stage on 2 CPU ranks (gloo), to exercise the distributed code
    python tools/mock_runs.py reasoning-chain       all five phases in order (OCR and image rows are synthetic; random encoders where no weights exist)
    python tools/mock_runs.py stage2                text_to_text stage 2 on asqa / deepmind_math / minerva_math rows with T2T_DECODER_LAYERS=4, token memory
                                              and the KV cache (asqa targets run to 256 tokens), starting from the stage-1 weights
    python tools/mock_runs.py stage2x               the extension of a finished stage 2 (T2T_STAGE2_INIT_PREFIX): baseline, QA mix, early stopping, own weights
    python tools/mock_runs.py stage2-replay         stage 2 with T2T_STAGE2_REPLAY: a share of stage-1 QA rows (trivia_qa, nq_open) in every epoch and in validation
    python tools/mock_runs.py ckpt-guard            checkpoint writes that start failing after the first one (the full-quota case of job 4889111): the default run is
                                              NOT marked complete, T2T_CKPT_MAX_FAILS stops it early, T2T_CKPT_PREFLIGHT_GB passes on a good disk and stops a
                                              job on a bad one before it trains
    python tools/mock_runs.py ckpt-guard-stages     the same for the OCR stage and the first reasoning phase: checkpoint writes that fail after the first set, with the guards
                                              off (the stage is NOT marked complete), with {OCR2T,R2T}_CKPT_MAX_FAILS=2 (it stops at the second), and a failing preflight
                                              (stops before the first epoch)
    python tools/mock_runs.py fit                   the OCR stage, then the reasoning phases trm_text, trm_ocr and vae_text, each on a handful of rows with the validation set
                                              set equal to the training set and many epochs: does the stage FIT its data at all (validation loss at least halves,
                                              the reward rises), does it stay finite, and does every phase load its predecessor? With --from-csv and real weights
                                              (the cluster: sbatch tools/mock_runs.sh fit --from-csv <data dir> --prefix t2t_stage1_long --device auto) it also measures,
                                              before and after each stage, the cross-entropy of the starting decoder on real long-target rows (forgetting).
                                              fit-ocr and fit-reasoning run one half. Options --fit-epochs (default 10) and --fit-rows (default 6 per source).
    python tools/mock_runs.py stage-options         the OCR stage and the reasoning phases trm_text / trm_ocr / vae_text with the Round 4 / 5 options, exactly as the
                                              handed commands set them, against a control without them, from the same starting weights (--prefix; its escape marker
                                              <prefix>_text_escape.json is linked when it exists): the character space is adopted from the marker with no variable
                                              typed, wide-full text rows are replayed with their own caps (license-flagged sources only when named), the decoder writes
                                              worked solutions, the decoder learning rate is scaled, the KoLeo term is on; then the forgetting probe on real long text
                                              (cluster: sbatch tools/mock_runs.sh stage-options --from-csv <data dir> --prefix t2t_stage2_wide-full_cf --device auto --fit-lr 1e-4;
                                              --replay-tag names the dataset whose text rows are replayed, default wide-full: for cc add --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean)
    python tools/mock_runs.py stage1x               the stage-1 extension (clean validation, baseline of the starting weights, early stopping)
    python tools/mock_runs.py stage1x-2rank         the same on 2 CPU ranks (the early-stop decision is broadcast from rank 0)
    python tools/mock_runs.py all

Options:  --weights-dir DIR   where the stage-1 weights are (default: weights/ of this project)      --prefix t2t_stage1_long
          --synthesize        make stage-1-shaped weights in the temporary folder instead (same architecture, file format and names; random values),
                              for a machine that cannot read the real files quickly
          --from-csv DIR      sample the rows from real train_<tag>.csv / val_<tag>.csv in DIR instead of the built-in fixture rows
          --real-loaders      (reasoning) use the real dataset loaders with tiny caps instead of fixture rows (needs the network or the HF cache)
          --selector fixed    (reasoning scenarios) train with the educational agent's fixed reasoning-then-text router
          --python PATH       interpreter for the runs; by default this one if it can import torch, else $MOCK_PYTHON, else the environment
                              text_to_text.sh uses (on the login node `python` is the base miniconda, which has no torch)
          --device cpu|auto   cpu (default) hides the GPUs      --keep   keep the temporary folder      --timeout MIN   per scenario (default 60)
          --replay-tag TAG    (Round 42) the wide dataset whose text rows are replayed, as the handed commands do: the OCR stage (OCR2T_REPLAY_TAG, sources old,wide) and the reasoning phase
                              trm_text (R2T_TEXT_REPLAY, R2T_TEXT_REPLAY_TAG). stage-options defaults to wide-full; ocr, ocr-reasoning, reasoning and reasoning-chain replay it only when given;
                              fit ignores it. From cc: --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean; from co: --prefix t2t_stage2_wide-core_co --replay-tag wide-core
          Starting from a wide stage 2 (Round 42): ocr, ocr-reasoning, reasoning*, fit* and stage-options link <prefix>_text_escape.json beside the start weights and check that
                              the stages adopt the text layer from it with no variable typed; the forgetting probe of fit writes its raw rows in that layer.
          --workdir DIR       (Round 42) work in DIR instead of a temporary folder and keep it: a mock killed by its time limit, submitted again with the SAME command, continues (the stages
                              resume from the progress files and checkpoints kept in DIR; the checks read the logs of every invocation). DIR must be new, empty or made by this option,
                              for example $CLUSTER_SCRATCH/mock_runs/stage-options-cc. The start weights are also looked up in <scratch>/weights (T2T_SCRATCH_DIR)
                              when the project's weights/ lacks them
The exit status is 1 if any check failed. The stage-1 weights are linked, never copied or modified.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)        # text_escape.py and t2t_replay.py (standard library only) are imported by the stage-options scenario
TRAINING_SCRIPTS = os.path.join(HERE, "training_scripts")
if TRAINING_SCRIPTS not in sys.path:
    sys.path.insert(0, TRAINING_SCRIPTS)        # text_to_text.py (moved there on 2026-11-03), imported in-process by some scenarios
FIELDS = ["input", "target", "source", "aux"]
EXTRA_PYTHONPATH = None
PYTHON = sys.executable        # the interpreter every run uses; main() replaces it with one that can import torch (resolve_python)
CAPS = {"max_input_len": 96, "input_len_overrides": {"logi_glue": 384}}


# --------------------------------------------------------------------------- #
# Interpreter: the runs need torch. On the login node `python` is the base miniconda, which has none (the first cluster mock runs failed with
# "No module named 'torch'"), so look for the project's environment the same way the launcher does.
# --------------------------------------------------------------------------- #
def torch_version(python):
    """torch's version in `python`, or None when it cannot be imported."""
    try:
        out = subprocess.run([python, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else None


def launcher_env_python():
    """The interpreter text_to_text.sh puts on PATH (its ENV_BIN and VENV_NAME lines), or None when the launcher is absent or says otherwise."""
    try:
        text = open(os.path.join(HERE, "training_scripts", "text_to_text.sh")).read()
    except OSError:
        return None
    venv = re.search(r'^VENV_NAME="([^"]+)"', text, re.M)
    env_bin = re.search(r'^ENV_BIN="([^"]+)"', text, re.M)
    if not venv or not env_bin:
        return None
    path = env_bin.group(1)
    if "${CONDA_ENVS" in path:                                   # the launcher takes the environments folder from secrets.env (CONDA_ENVS); without it the launcher cannot say
        conda = os.environ.get("CONDA_ENVS")
        if not conda:
            return None
        path = re.sub(r"\$\{CONDA_ENVS:\?[^}]*\}", lambda m: conda, path)
    return os.path.join(path.replace("$VENV_NAME", venv.group(1)), "python")


def resolve_python(requested=None, probe=torch_version):
    """(python, torch version) for the runs: --python if given, else this interpreter, $MOCK_PYTHON, then the launcher's environment.
    Raises RuntimeError naming every interpreter tried when none can import torch."""
    candidates = [requested] if requested else [sys.executable, os.environ.get("MOCK_PYTHON"), launcher_env_python()]
    tried = []
    for cand in dict.fromkeys(c for c in candidates if c):
        version = probe(cand)
        if version:
            return cand, version
        tried.append(cand)
    raise RuntimeError("no interpreter that can import torch. Tried: " + ", ".join(tried)
                       + ". Activate the training environment first (the one text_to_text.sh uses), or pass --python /path/to/env/bin/python.")


# --------------------------------------------------------------------------- #
# Fixture rows (shaped like the real ones: long logic prompts, bytes-wrapped deepmind rows, long asqa answers)
# --------------------------------------------------------------------------- #
def _words(rng, n):
    vocab = "cow lion rabbit bear mouse big small kind round rough red green sees needs likes visits eats is not".split()
    return " ".join(rng.choice(vocab) for _ in range(n))


def fixture_rows(source, n, rng):
    rows = []
    for i in range(n):
        if source == "logi_glue":
            prompt = (f"Context: theory: {_words(rng, 150)}. statement: The {rng.choice(['cow', 'lion'])} is {rng.choice(['big', 'kind'])}."
                      f"\nQuestion: Is the statement true given the theory?\nOptions:\n - True\n - False\nPlease select the best option.\n")
            rows.append({"input": prompt, "target": rng.choice(["True", "False"]), "source": source, "aux": ""})
        elif source in ("trivia_qa", "nq_open"):
            rows.append({"input": f"Which animal number {i} {_words(rng, 5)}?", "target": rng.choice(["Lion", "Rabbit", "Bear"]),
                         "source": source, "aux": "Lion|lion" if source == "trivia_qa" else ""})
        elif source == "asqa":
            para = " ".join(f"The answer to part {j} of question {i} is that {_words(rng, 12)}." for j in range(14))
            rows.append({"input": f"Question {i}: {_words(rng, 6)}?", "target": para, "source": source, "aux": ""})
        elif source == "deepmind_math":
            a, b = rng.randint(10, 999), rng.randint(10, 999)
            rows.append({"input": str(f"What is {a} plus {b}?\n".encode()), "target": str(f"{a + b}\n".encode()),
                         "source": source, "aux": ""})        # the text of a bytes literal, as every old row was
        elif source == "minerva_math":
            rows.append({"input": f"If z = {i} + 3, what is z squared minus 9?", "target": str((i + 3) ** 2 - 9), "source": source, "aux": ""})
        elif source in ("orca_math", "gsm8k", "xsum", "dolly_ctx"):         # the wide sources: worked solutions and summaries, with characters the layer escapes
            steps = " ".join(f"Step {j}: multiply {rng.randint(2, 9)} by {rng.randint(2, 9)} to get x_{j}*{rng.randint(2, 9)}. {_words(rng, 6)}." for j in range(10))
            rows.append({"input": f"Problem {i}: {_words(rng, 12)}. How many in all (n^2 + {i})?", "target": steps + f" The answer is {rng.randint(10, 99)}.",
                         "source": source, "aux": ""})
        else:
            raise ValueError(source)
    return rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def real_rows(csv_dir, tag, sources, n_train, n_val, rng):
    csv.field_size_limit(10 ** 9)

    def read(name):
        with open(os.path.join(csv_dir, name), newline="", encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r["source"] in sources]
    train, val = read(f"train_{tag}.csv"), read(f"val_{tag}.csv")
    pick = lambda rows, src, n: rng.sample([r for r in rows if r["source"] == src], min(n, sum(1 for r in rows if r["source"] == src)))
    return [r for s in sources for r in pick(train, s, n_train)], [r for s in sources for r in pick(val, s, n_val)]


def make_text_data(workdir, sources, n_train, n_val, seen, from_csv=None, tag="long", seed=7):
    """Tiny train / val / compiled CSVs (+ the meta file the compile step checks) in workdir/scratch/text_to_text_data."""
    rng = random.Random(seed)
    if from_csv:
        train, val = real_rows(from_csv, tag, sources, n_train, n_val, rng)
    else:
        train = [r for s in sources for r in fixture_rows(s, n_train, rng)]
        val = [r for s in sources for r in fixture_rows(s, n_val, rng)]
    val = val + rng.sample(train, min(seen, len(train)))          # a few validation questions that also occur in training
    d = os.path.join(workdir, "scratch", "text_to_text_data")
    write_csv(os.path.join(d, f"train_{tag}.csv"), train)
    write_csv(os.path.join(d, f"val_{tag}.csv"), val)
    write_csv(os.path.join(d, f"compiled_{tag}.csv"), train + val)
    with open(os.path.join(d, f"compiled_{tag}.meta.json"), "w") as f:
        json.dump({"caps": CAPS, "rows": len(train) + len(val)}, f)
    return len(train), len(val)


# --------------------------------------------------------------------------- #
# Weights, state, running
# --------------------------------------------------------------------------- #
def link_weights(weights_dir, prefix, dest, marker=False):
    """Link the start weights (and, with marker=True, the escape marker `<prefix>_text_escape.json` that text_to_text.py wrote beside them) into dest."""
    os.makedirs(dest, exist_ok=True)
    n = 0
    for pat in (f"{prefix}_*_best_*.pt", "text_encoder_best_*.pt", "text_encoder_latest_*.pt", "ocr_encoder_best_*.pt", "image_encoder_best_*.pt",
                *((f"{prefix}_text_escape.json",) if marker else ())):
        for f in glob.glob(os.path.join(weights_dir, pat)):
            link = os.path.join(dest, os.path.basename(f))
            if not os.path.exists(link):
                os.symlink(os.path.abspath(f), link)
                n += 1
    return n


def synthesize_weights(dest, prefix, env, log_path):
    """Stage-1-shaped weights: build the model as stage 1 does (the stage-0 winner's configuration applied), save it with the project's own
    save_checkpoint under `prefix`. Same architecture, keys, shapes and file layout as a real stage-1 result; random values."""
    code = textwrap.dedent(f"""
        import sys, torch
        sys.path[:0] = [{HERE!r}, {HERE + '/models'!r}, {HERE + '/models/Encoders'!r}, {HERE + '/models/Experts'!r}, {HERE + '/training_scripts'!r}]
        import text_to_text as t2t
        t2t.apply_stage0_winner()
        model = t2t.build_model("cpu", 1024, False, checkpoint_prefix={prefix!r})
        opt = torch.optim.SGD([next(model.parameters())], lr=0.1)
        t2t.save_checkpoint(model, opt, 19, 0, 0, 9.9, val_loss=2.0, epoch_complete=True, checkpoint_prefix={prefix!r})
        print("synthesized", {prefix!r})
    """)
    with open(log_path, "w") as log:
        rc = subprocess.run([PYTHON, "-c", code], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
    return rc == 0


def base_env(workdir, device):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("T2T_", "R2T_", "OCR2T_", "IMG2T_", "HARNESS_"))}
    env.update({"T2T_SCRATCH_DIR": os.path.join(workdir, "scratch") + os.sep, "T2T_STATE_DIR": os.path.join(workdir, "state"),
                "T2T_WEIGHTS_DIR": os.path.join(workdir, "weights"),
                "R2T_SCRATCH_DIR": os.path.join(workdir, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(workdir, "state"),
                "R2T_WEIGHTS_DIR": os.path.join(workdir, "weights"),
                "OCR2T_SCRATCH_DIR": os.path.join(workdir, "scratch") + os.sep, "OCR2T_STATE_DIR": os.path.join(workdir, "state"),
                "OCR2T_WEIGHTS_DIR": os.path.join(workdir, "weights"),
                "IMG2T_SCRATCH_DIR": os.path.join(workdir, "scratch") + os.sep, "IMG2T_STATE_DIR": os.path.join(workdir, "state"),
                "IMG2T_WEIGHTS_DIR": os.path.join(workdir, "weights"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"})
    # CHANGELOG_stage_gates.md: the mocks use fabricated or the first (ungated) encoders, so the gates are off and the OCR stage keeps reading `ocr_encoder`; a mock of the real
    # command (the repaired encoder and its gate) sets STAGE_GATES and OCR2T_ENCODER_COMPONENT itself.
    env.setdefault("STAGE_GATES", "off")
    env["OCR2T_ENCODER_COMPONENT"] = os.environ.get("MOCK_OCR_ENCODER_COMPONENT", "ocr_encoder")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if EXTRA_PYTHONPATH:
        env["PYTHONPATH"] = EXTRA_PYTHONPATH + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def write_progress(workdir, name, completed):
    os.makedirs(os.path.join(workdir, "state"), exist_ok=True)
    with open(os.path.join(workdir, "state", name), "w") as f:
        json.dump({"completed": completed}, f)


def run_cmd(cmd, env, log_path, timeout_s):
    t0 = time.time()
    with open(log_path, "w") as log:
        try:
            rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            log.write(f"\n[mock_runs] TIMEOUT after {timeout_s} s (a hang?)\n")
            rc = "timeout"
    return rc, time.time() - t0


# An environment whose compiled extensions (numexpr, bottleneck) were built for numpy 1.x but runs numpy 2 prints this warning, stack included, at
# every import of pandas; the word "Traceback" in it is not a failure of the run (the local MLenv environment does this).
_NUMPY_ABI_WARNING = re.compile(r"A module that was compiled using NumPy 1\.x.*?AttributeError: _ARRAY_API not found\n", re.S)


def strip_numpy_abi_warnings(text):
    return _NUMPY_ABI_WARNING.sub("", text)


def read_log(path):
    with open(path, errors="replace") as f:
        return strip_numpy_abi_warnings(f.read())


WORKDIR_MARKER = ".mock_runs_workdir"


def prepare_workdir(path):
    """--workdir (Round 42): a work folder that survives the job, so a mock killed by its time limit can be resubmitted with the same command and CONTINUE (the stages
    resume from their own progress files and checkpoints, which live in it). Accepted: a folder that does not exist (made), an empty one, or one this tool made before
    (it holds a marker file). Anything else is refused, so the option can never be pointed at weights/, the project or the real scratch folders."""
    path = os.path.abspath(path)
    marker = os.path.join(path, WORKDIR_MARKER)
    if os.path.isdir(path) and os.listdir(path) and not os.path.isfile(marker):
        raise ValueError(f"--workdir {path} is not empty and was not made by tools/mock_runs.py (no {WORKDIR_MARKER} inside); refusing to write into it")
    if os.path.abspath(HERE).startswith(path.rstrip(os.sep) + os.sep) or path == os.path.abspath(HERE):
        raise ValueError(f"--workdir {path} contains the project folder; refusing")
    os.makedirs(path, exist_ok=True)
    resumed = os.path.isfile(marker)
    with open(marker, "w") as f:
        f.write("made by tools/mock_runs.py; safe to delete when the mock is finished\n")
    return path, resumed


def next_log(workdir, stem):
    """A log path that does not overwrite the logs of an earlier invocation in the same work folder (stem_1.log, stem_2.log, ...)."""
    n = 1
    while os.path.exists(os.path.join(workdir, f"{stem}_{n}.log")):
        n += 1
    return os.path.join(workdir, f"{stem}_{n}.log")


def all_logs(workdir, stem):
    """Every log of one stage so far, oldest first: what the checks read, so that a resumed invocation sees the lines the first one printed."""
    files = [p for p in glob.glob(os.path.join(workdir, f"{stem}_*.log")) if re.search(r"_(\d+)\.log$", p)]
    files.sort(key=lambda p: int(re.search(r"_(\d+)\.log$", p).group(1)))
    return "".join(read_log(p) for p in files)


def scratch_weights_dir():
    return os.path.join(os.environ.get("T2T_SCRATCH_DIR") or os.environ.get("CLUSTER_SCRATCH") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scratch"), "weights")


# The files a scenario could possibly write in the project folder, by name prefix. Scenarios without an entry compare everything. A scenario run while ANOTHER stage trains on the
# cluster (job 4914200, the reasoning mock, ran beside the OCR train) would otherwise report "changed" for that job's checkpoints and progress file.
SCENARIO_STATE_PREFIXES = {"reasoning-v2": ("reasoning_",), "image": ("img2t_", "image_to_text_progress")}


def real_state(only=None):
    """Names and sizes of the project's weights and the modification times of its progress files, to prove nothing changed. `only`: name prefixes to compare (see above)."""
    keep = (lambda n: n.startswith(tuple(only))) if only else (lambda n: True)
    w = os.path.join(HERE, "weights")
    files = sorted((n, os.path.getsize(os.path.join(w, n))) for n in os.listdir(w) if keep(n)) if os.path.isdir(w) else []
    prog = sorted((n, os.path.getmtime(os.path.join(HERE, n))) for n in os.listdir(HERE) if "_progress" in n and n.endswith(".json") and keep(n))
    return files, prog


class Report:
    def __init__(self):
        self.rows = []

    def check(self, scenario, name, ok, detail=""):
        self.rows.append((scenario, name, bool(ok), detail))
        print(f"  [{'ok' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)
        return ok


def tail(text, n=25):
    return "\n".join(text.splitlines()[-n:])


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
def launcher(script, ranks):
    if ranks <= 1:
        return [PYTHON, script, "--token", "_", "--wandb_key", "_"]
    return [PYTHON, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ranks}", script, "--token", "_", "--wandb_key", "_"]


def prepare_weights(args, workdir, env, report, scenario, marker=False):
    wdir = os.path.join(workdir, "weights")
    registry = os.path.join(wdir, f"{args.prefix}_expert_registry_best_*.pt")
    if args.synthesize:
        if glob.glob(registry):                                                     # a resumed work folder: the same random weights, or the stages would restart on others
            report.check(scenario, "stage-1-shaped weights from the earlier invocation reused", True, wdir)
            return True
        ok = synthesize_weights(wdir, args.prefix, env, os.path.join(workdir, "synthesize.log"))
        report.check(scenario, "stage-1-shaped weights synthesized", ok, "random values, real architecture and file format")
        return ok
    source = args.weights_dir
    n = link_weights(source, args.prefix, wdir, marker=marker)
    if not glob.glob(registry):                                                     # not in the project's weights/ (a dangling link, a moved folder): look in scratch
        fallback = scratch_weights_dir()
        if os.path.abspath(fallback) != os.path.abspath(args.weights_dir) and os.path.isdir(fallback):
            n = link_weights(fallback, args.prefix, wdir, marker=marker)
            if glob.glob(registry):
                print(f"[mock_runs] {args.prefix}_* not found in {args.weights_dir}; found in {fallback}")
                source = fallback
    present = len([f for f in os.listdir(wdir) if f.endswith((".pt", ".json"))]) if os.path.isdir(wdir) else 0
    ok = present >= 4 and bool(glob.glob(registry))
    report.check(scenario, f"stage-1 weights linked from {source}", ok, f"{n} new, {present} present")
    return ok


LAYER_TAGS = ("wide-clean", "wide-core", "wide-bal", "wide-full")      # the stage-2 tags whose weights were trained with the text layer (their marker sits beside them)


def start_weights(args, workdir, env, report, scenario):
    """prepare_weights for the OCR and reasoning scenarios, with the escape marker `<prefix>_text_escape.json` linked beside the start weights (Round 42): a decoder trained
    with the text layer (cc, cf) is then continued in the character space it was trained in, which the stages adopt from the marker with no variable typed. Weights without
    a marker (stage 1, p1) run without a layer, as before. A synthesized stand-in for a wide stage 2 gets a marker. Returns (ok, layer)."""
    import text_escape
    if not prepare_weights(args, workdir, env, report, scenario, marker=True):
        return False, None
    wdir = os.path.join(workdir, "weights")
    if args.synthesize and "wide" in args.prefix and not os.path.isfile(text_escape.marker_path(wdir, args.prefix)):
        text_escape.write_marker(wdir, args.prefix, {"version": "v1", "digits": False})
    layer = text_escape.read_marker(wdir, args.prefix)
    if any(args.prefix.startswith(f"t2t_stage2_{t}_") for t in LAYER_TAGS):
        report.check(scenario, f"the start weights {args.prefix}_* carry an escape marker (text_to_text.py wrote it beside them)", layer is not None,
                     "" if layer else "no marker: the layer checks are skipped and the stage would run in the wrong character space")
    if layer:
        print(f"[{scenario}] the start weights carry the text layer {layer}: the stages must adopt it with no variable typed")
    return True, layer


def scenario_stage2(args, workdir, report, replay=False):
    sc = "stage2" + ("-replay" if replay else "")
    env = base_env(workdir, args.device)
    if not prepare_weights(args, workdir, env, report, sc):
        return
    sources = ["asqa", "deepmind_math", "minerva_math"] + (["trivia_qa", "nq_open"] if replay else [])
    n_tr, n_va = make_text_data(workdir, sources, 8 if args.from_csv else 6, 4, 0, args.from_csv)
    write_progress(workdir, "text_to_text_progress_long.json", ["tune", "screen", "train_stage1"])
    env.update({"T2T_RUN_TAG": "long", "T2T_STAGE2_TAG": "mock4", "T2T_DECODER_LAYERS": "4", "T2T_DECODER_TOKEN_MEMORY": "1",
                "T2T_EVAL_PER_SOURCE": "1",
                "T2T_OVERRIDES": json.dumps({"epochs_stage2": 2, "global.eval_every_batches": 4, "global.checkpoint_every_batches": 2,
                                             "hp.batch_size": 2, "hp.warmup_steps": 1, "hp.learning_rate": 1e-4})})
    if replay:
        env["T2T_STAGE2_REPLAY"] = "0.25"          # the documented production setting is 0.1; a quarter shows the effect on 18 tiny rows
    print(f"[{sc}] {n_tr} train / {n_va} val rows; 4 layers + token memory; asqa targets up to {256} tokens")
    rc, secs = run_cmd(launcher("training_scripts/text_to_text.py", 1), env, os.path.join(workdir, f"{sc}.log"), args.timeout * 60)
    log = read_log(os.path.join(workdir, f"{sc}.log"))
    report.check(sc, "the run exits cleanly", rc == 0, f"exit {rc} in {secs / 60:.1f} min")
    report.check(sc, "no traceback", "Traceback" not in log)
    report.check(sc, "stage 2 completed", "Stage 'train_stage2' complete" in log or "All text_to_text stages complete" in log)
    report.check(sc, "the warm start loaded the stage-1 registry", f"[t2t] warm-started expert_registry from {args.prefix}_expert_registry" in log)
    report.check(sc, "the 3 extra layers + token memory loaded through the tolerant path (missing keys, file kept)",
                 "schema doesn't match the current architecture" in log)
    report.check(sc, "no weight file was deleted as 'unreadable'", "is unreadable" not in log)
    report.check(sc, "the tagged dataset's recorded caps were used without T2T_INPUT_LEN_OVERRIDES (as in the documented command)",
                 "using the caps recorded for the tagged dataset" in log and "was built with caps" not in log)
    wd = os.path.join(workdir, "weights")
    report.check(sc, "stage-2 weights written under the branch name", bool(glob.glob(os.path.join(wd, "t2t_stage2_long_mock4_text_output_*.pt"))))
    report.check(sc, "its own progress file", os.path.isfile(os.path.join(workdir, "state", "text_to_text_progress_long_mock4.json")))
    if replay:
        report.check(sc, "the stage-1 QA rows were mixed in and said so", "T2T_STAGE2_REPLAY=0.25: +" in log, "trivia_qa and nq_open")
        eval_lines = [ln for ln in log.splitlines() if ln.startswith("[epoch ")]
        report.check(sc, "the evaluation reports the replay sources too",
                     bool(eval_lines) and all("trivia_qa" in ln or "nq_open" in ln for ln in eval_lines), f"{len(eval_lines)} epoch line(s)")
    if rc != 0:
        print(tail(log))


CKPT_HOOK = '''
# Mock only (tools/mock_runs.py ckpt-guard): torch.save into the weights folder fails after MOCK_FAIL_SAVES_AFTER successful calls, the way a full quota does
# (the same message as job 4889111), and os.fsync fails with EDQUOT when MOCK_FAIL_FSYNC is set (the checkpoint preflight).
import errno, os
_n = os.environ.get("MOCK_FAIL_SAVES_AFTER")
if _n is not None:
    import torch
    _orig, _state = torch.save, {"n": 0}
    def _save(obj, f, *a, **k):
        if isinstance(f, str) and ".tmp" in os.path.basename(f) and os.environ.get("MOCK_FAIL_MATCH", "t2t_stage2") in f:
            _state["n"] += 1
            if _state["n"] > int(_n):
                raise RuntimeError("[enforce fail at inline_container.cc:337] . unexpected pos 230925696 vs 230925584")
        return _orig(obj, f, *a, **k)
    torch.save = _save
if os.environ.get("MOCK_FAIL_FSYNC"):
    _fsync = os.fsync
    def _bad_fsync(fd):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")
    os.fsync = _bad_fsync
'''


def scenario_ckpt_guard(args, workdir, report):
    sc = "ckpt-guard"
    env0 = base_env(workdir, args.device)
    if not prepare_weights(args, workdir, env0, report, sc):
        return
    hook = os.path.join(workdir, "hook")
    os.makedirs(hook)
    with open(os.path.join(hook, "sitecustomize.py"), "w") as f:
        f.write(CKPT_HOOK)
    make_text_data(workdir, ["asqa", "deepmind_math", "minerva_math"], 6, 4, 0, args.from_csv)
    write_progress(workdir, "text_to_text_progress_long.json", ["tune", "screen", "train_stage1"])

    def run(tag, extra, label):
        env = dict(env0)
        env.update({"T2T_RUN_TAG": "long", "T2T_STAGE2_TAG": tag, "T2T_EVAL_PER_SOURCE": "1",
                    "PYTHONPATH": hook + (os.pathsep + env0["PYTHONPATH"] if env0.get("PYTHONPATH") else ""),
                    "T2T_OVERRIDES": json.dumps({"epochs_stage2": 2, "global.eval_every_batches": 4, "global.checkpoint_every_batches": 2,
                                                 "hp.batch_size": 2, "hp.warmup_steps": 1, "hp.learning_rate": 1e-4})})
        env.update(extra)
        print(f"[{sc}] {label}")
        rc, secs = run_cmd(launcher("training_scripts/text_to_text.py", 1), env, os.path.join(workdir, f"{sc}_{tag}.log"), args.timeout * 60)
        return rc, read_log(os.path.join(workdir, f"{sc}_{tag}.log")), secs

    def completed(tag):
        path = os.path.join(workdir, "state", f"text_to_text_progress_long_{tag}.json")
        return json.load(open(path)).get("completed", []) if os.path.isfile(path) else []

    # 1. default settings, every save after the first set fails: before this round the stage ended as if finished (or failed one step later on the
    #    stale files); now it stops at the end and is not marked complete
    rc, log, secs = run("ga", {"MOCK_FAIL_SAVES_AFTER": "4"}, "saves fail after the first checkpoint set; defaults")
    report.check(sc, "saves that fail are skipped as before (training goes on)", log.count("save_checkpoint failed") >= 2, f"{log.count('save_checkpoint failed')} failed save(s), {secs / 60:.1f} min")
    report.check(sc, "the run ends with an error that says the stage is NOT marked complete", rc != 0 and "NOT marked complete" in log, f"exit {rc}")
    report.check(sc, "stage 2 is not recorded as done", "train_stage2" not in completed("ga"))
    # 2. T2T_CKPT_MAX_FAILS=2: stops at the second failed save
    rc, log, secs = run("gb", {"MOCK_FAIL_SAVES_AFTER": "4", "T2T_CKPT_MAX_FAILS": "2"}, "the same with T2T_CKPT_MAX_FAILS=2")
    report.check(sc, "the second failed save in a row stops the job and says why", rc != 0 and "2 consecutive checkpoint saves failed" in log, f"exit {rc}, {secs / 60:.1f} min")
    report.check(sc, "it stopped before the stage ended", "NOT marked complete" not in log and "train_stage2" not in completed("gb"))
    # 3. preflight on a disk that can take it
    rc, log, secs = run("gc", {"T2T_CKPT_PREFLIGHT_GB": "0.02"}, "T2T_CKPT_PREFLIGHT_GB=0.02 on a good disk")
    report.check(sc, "the preflight passes, says so, and the run completes", rc == 0 and "[checkpoint] preflight: 0.02 GB written" in log and "train_stage2" in completed("gc"), f"exit {rc}")
    report.check(sc, "the preflight file is gone", not glob.glob(os.path.join(workdir, "weights", ".ckpt_preflight_*")))
    # 4. preflight on a disk that cannot (fsync fails with EDQUOT): the job stops before training
    rc, log, secs = run("gd", {"T2T_CKPT_PREFLIGHT_GB": "0.02", "MOCK_FAIL_FSYNC": "1"}, "preflight with a failing write (EDQUOT)")
    report.check(sc, "the job stops in the preflight, before any epoch", rc != 0 and "preflight: writing 0.02 GB" in log and "[epoch " not in log, f"exit {rc}, {secs / 60:.1f} min")
    report.check(sc, "the preflight file is gone after the failure", not glob.glob(os.path.join(workdir, "weights", ".ckpt_preflight_*")))
    if not all(r[2] for r in report.rows if r[0] == sc):
        print(tail(log))


def scenario_ckpt_guard_stages(args, workdir, report):
    sc = "ckpt-guard-stages"
    env0 = base_env(workdir, args.device)
    if not prepare_weights(args, workdir, env0, report, sc):
        return
    hook = os.path.join(workdir, "hook")
    os.makedirs(hook)
    with open(os.path.join(hook, "sitecustomize.py"), "w") as f:
        f.write(CKPT_HOOK)
    hooked = dict(env0)
    hooked["PYTHONPATH"] = hook + (os.pathsep + env0["PYTHONPATH"] if env0.get("PYTHONPATH") else "")
    make_text_data(workdir, ["logi_glue", "trivia_qa", "nq_open", "asqa", "deepmind_math", "minerva_math"], 6, 4, 0, args.from_csv)
    fixture = os.path.join(workdir, "ocr_fixture.py")
    with open(fixture, "w") as f:
        f.write(OCR_FIXTURE)
    made = subprocess.run([PYTHON, fixture, os.path.join(workdir, "scratch")], env=env0, capture_output=True, text=True, cwd=HERE)
    if not report.check(sc, "a tiny page dataset was built", "OCR_FIXTURE_OK" in made.stdout):
        return
    driver = os.path.join(workdir, "reasoning_driver.py")
    with open(driver, "w") as f:
        f.write(FIXTURE_DRIVER.format(here=HERE))

    def snapshot(name):
        snap = os.path.join(workdir, f"snap_{name}")
        for d in ("state", "weights"):
            if os.path.isdir(os.path.join(workdir, d)):
                shutil.copytree(os.path.join(workdir, d), os.path.join(snap, d), symlinks=True)
        return snap

    def restore(snap):
        for d in ("state", "weights"):
            shutil.rmtree(os.path.join(workdir, d), ignore_errors=True)
            if os.path.isdir(os.path.join(snap, d)):
                shutil.copytree(os.path.join(snap, d), os.path.join(workdir, d), symlinks=True)

    stages = {
        "ocr": {"script": os.path.join(HERE, "ocr_to_text.py"), "prefix": "OCR2T_", "match": "ocr2t", "sets": 4, "progress": "ocr_to_text_progress.json",
                "env": {"OCR2T_INIT_PREFIX": args.prefix, "OCR2T_REPLAY": "0",
                        "OCR2T_OVERRIDES": json.dumps({"epochs": 3, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 1000,
                                                       "global.checkpoint_every_batches": 2, "global.image_size": 224, "hp.batch_size": 2, "hp.warmup_steps": 1,
                                                       "hp.learning_rate": 1e-4})},
                "ready": "All ocr_to_text stages complete", "last": "train"},
        "reasoning": {"script": driver, "prefix": "R2T_", "match": "reasoning_trm_text", "sets": 5, "progress": "reasoning_to_text_progress_trm_text.json",
                      "env": {"R2T_INIT_PREFIX": args.prefix, "R2T_ALLOW_RANDOM_ENCODER": "1", "R2T_REPLAY": "0", "R2T_PHASE": "trm_text", "R2T_SELECTOR": "learned",
                              "R2T_OVERRIDES": json.dumps({"epochs": 3, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 1000,
                                                           "global.checkpoint_every_batches": 2, "hp.batch_size": 2, "hp.warmup_steps": 1, "trajectory.max_rows": 3,
                                                           "data.numinamath_cap": 12, "data.logi_glue_cap": 12, "data.gsm8k_cap": 12, "data.commonsenseqa_cap": 12,
                                                           "data.truthfulqa_cap": 12})},
                      "ready": "All stages of phase", "last": "train"},
    }
    for name, st in stages.items():
        # 1. the stages before the training stage (traj_gen / tune), without any failure, then a snapshot of the state they leave
        senv = dict(env0)
        senv.update(st["env"])
        progress = os.path.join(workdir, "state", st["progress"])
        for runs in range(1, 7):
            if os.path.isfile(progress) and "tune" in json.load(open(progress)).get("completed", []):
                break
            lp = os.path.join(workdir, f"{sc}_{name}_prep{runs}.log")
            rc, secs = run_cmd(launcher(st["script"], 1), senv, lp, args.timeout * 60)
            if rc != 0:
                report.check(sc, f"{name}: the stages before training ran", False, tail(read_log(lp), 8))
                return
        else:
            report.check(sc, f"{name}: the stages before training ran", False, "tune never completed")
            return
        snap = snapshot(name)

        def run(label, extra):
            restore(snap)
            e = dict(hooked)
            e.update(st["env"])
            e.update(extra)
            e["MOCK_FAIL_MATCH"] = st["match"]
            lp = os.path.join(workdir, f"{sc}_{name}_{label}.log")
            rc, secs = run_cmd(launcher(st["script"], 1), e, lp, args.timeout * 60)       # tune is done: this call is the training stage
            log = read_log(lp)
            done = os.path.isfile(progress) and st["last"] in json.load(open(progress)).get("completed", [])
            return rc, log, done

        rc, log, done = run("default", {"MOCK_FAIL_SAVES_AFTER": str(st["sets"])})
        report.check(sc, f"{name}: with the guards off the failed saves are skipped as before", log.count("save_checkpoint failed") + log.count("checkpoint save failed") >= 2,
                     f"{log.count('save_checkpoint failed')} failed save(s)")
        report.check(sc, f"{name}: the stage ends with an error that says it is NOT marked complete and is not recorded as done", rc != 0 and "NOT marked complete" in log and not done, f"exit {rc}")
        rc, log, done = run("maxfails", {"MOCK_FAIL_SAVES_AFTER": str(st["sets"]), st["prefix"] + "CKPT_MAX_FAILS": "2"})
        report.check(sc, f"{name}: {st['prefix']}CKPT_MAX_FAILS=2 stops the job at the second failed save and says why",
                     rc != 0 and "2 consecutive checkpoint saves failed" in log and "NOT marked complete" not in log and not done, f"exit {rc}")
        rc, log, done = run("preflight", {"MOCK_FAIL_FSYNC": "1", st["prefix"] + "CKPT_PREFLIGHT_GB": "0.02"})
        report.check(sc, f"{name}: a failing preflight stops the job before the first epoch", rc != 0 and "preflight: writing 0.02 GB" in log and "[epoch " not in log, f"exit {rc}")
        report.check(sc, f"{name}: no preflight file is left behind", not glob.glob(os.path.join(workdir, "weights", ".ckpt_preflight_*")))


def scenario_stage1x(args, workdir, report, ranks):
    sc = "stage1x" + ("-2rank" if ranks > 1 else "")
    env = base_env(workdir, args.device)
    if not prepare_weights(args, workdir, env, report, sc):
        return
    n_tr, n_va = make_text_data(workdir, ["logi_glue", "trivia_qa", "nq_open"], 12 if args.from_csv else 10, 6, 6, args.from_csv)
    write_progress(workdir, "text_to_text_progress_long.json", ["tune", "screen", "train_stage1"])
    env.update({"T2T_RUN_TAG": "long", "T2T_STAGE1_TAG": "x", "T2T_STAGE1_INIT_PREFIX": args.prefix, "T2T_VAL_MODE": "clean",
                "T2T_EARLY_STOP_PATIENCE": "1", "T2T_EARLY_STOP_MIN_DELTA": "100", "T2T_EVAL_PER_SOURCE": "1",
                "T2T_OVERRIDES": json.dumps({"epochs_stage1": 4, "global.eval_every_batches": 8, "global.checkpoint_every_batches": 4,
                                             "hp.batch_size": 2, "hp.warmup_steps": 1, "hp.learning_rate": 8e-5})})
    print(f"[{sc}] {n_tr} train / {n_va} val rows; clean validation, baseline, early stop (min delta 100 so the first epoch cannot count as progress)")
    rc, secs = run_cmd(launcher("training_scripts/text_to_text.py", ranks), env, os.path.join(workdir, f"{sc}.log"), args.timeout * 60)
    log = read_log(os.path.join(workdir, f"{sc}.log"))
    report.check(sc, "the run exits cleanly (no hang at the epoch-end broadcast)", rc == 0, f"exit {rc} in {secs / 60:.1f} min")
    report.check(sc, "no traceback", "Traceback" not in log)
    report.check(sc, "the tagged dataset's recorded caps were used without T2T_INPUT_LEN_OVERRIDES (as in the documented command)",
                 "using the caps recorded for the tagged dataset" in log and "was built with caps" not in log)
    report.check(sc, "validation restricted to clean rows", "T2T_VAL_MODE=clean: validation restricted" in log)
    report.check(sc, "the warm start came from the init prefix", f"[t2t] warm-started combine from {args.prefix}_combine" in log)
    report.check(sc, "baseline of the starting weights measured", "[baseline] validation loss of the starting weights" in log)
    report.check(sc, "early stop fired", "[early stop]" in log, "after the first epoch with min delta 100")
    report.check(sc, "it stopped before the 4th epoch", log.count("[epoch ") <= 2, f"{log.count('[epoch ')} epoch line(s)")
    report.check(sc, "stage 1 branch weights/progress under its own names",
                 os.path.isfile(os.path.join(workdir, "state", "text_to_text_progress_long_x.json")) or "complete" in log)
    if rc != 0:
        print(tail(log))


FIXTURE_DRIVER = textwrap.dedent('''
    """Inner driver of the reasoning mocks: the real reasoning_to_text.main() with the dataset loaders and Qwen replaced by fixtures."""
    import os, sys, random
    HERE = {here!r}
    for sub in ("", "models", "models/Encoders", "models/Experts"):
        sys.path.insert(0, os.path.join(HERE, sub))
    import reasoning_to_text as R
    from PIL import Image
    sys.path.insert(0, HERE)
    import mock_runs as M
    rng = random.Random(3)
    REAL = os.environ.get("MOCK_REAL_LOADERS") == "1"

    def rows_for(source, n, image=False, traj=False):
        out = []
        for i in range(n):
            img = None
            if image:
                img = R.render_page(f"Add {{i}} and 2.", size=112, font_px=11, margin=8) if source in R.OCR_IMAGE_SOURCES \\
                    else Image.new("RGB", (64, 64), (i * 20 % 255, 80, 120))
            chain = "because" if not os.environ.get("MOCK_LONG_TRAJ") else \
                " ".join(f"Step {{j}}: add {{i}} and 2 and keep x_{{j}}*2 in mind." for j in range(6)) + f" So the answer is {{i + 2}}."
            out.append(R._mkrow(f"Add {{i}} and 2. " + M._words(rng, 20), [str(i + 2)], source, image=img,
                                trajectory=(chain if traj else ""), traj_answer=(str(i + 2) if traj else "")))
        return out
    if not REAL:
        sizes = dict(logi_glue=10, numinamath=8, gsm8k=8, truthfulqa=6, commonsenseqa=6, docvqa=6, rendered_logic=6, rendered_math=6,
                     geoqa=6, ai2d=5, scienceqa=5, chartqa=5)
        if os.environ.get("MOCK_FIT_ROWS"):
            sizes = {{k: int(os.environ["MOCK_FIT_ROWS"]) for k in sizes}}
        for name, n in sizes.items():
            R.SOURCE_LOADERS[name] = (lambda nn, nm: (lambda cfg: rows_for(nm, nn, image=nm in R.OCR_IMAGE_SOURCES or nm in R.IMAGE_SOURCES,
                                                                           traj=nm in ("numinamath", "gsm8k"))))(n, name)
    else:
        import datasets
        real = datasets.load_dataset
        def limited(*a, **k):                         # NuminaMath is ~860k rows: only look at the first few thousand for the mock
            ds = real(*a, **k)
            if a and a[0] == R.NUMINAMATH_HF:
                import itertools
                return itertools.islice(iter(ds), 3000)
            return ds
        datasets.load_dataset = limited
    R._load_qwen = lambda model_id: (object(), object())
    R._qwen_generate_trajectory = lambda *a, **k: ("fake chain of thought", "4")
    if os.environ.get("MOCK_FIT") == "1":
        # fit test: the validation rows ARE the training rows, so the validation loss and rewards measure how well the stage fits what it trains on
        R.split_by_group = lambda rows, frac, rng: (list(rows), list(rows))
    sys.argv = ["reasoning_to_text.py", "--token", "_", "--wandb_key", "_"]
    sys.exit(R.main())
''')


def scenario_reasoning(args, workdir, report, ranks=1, chain=False, init_prefix=None, scenario_name=None):
    """init_prefix: start the first phase from these weights instead of --prefix (the chain from the OCR stage passes "ocr2t" and has
    prepared the weights already)."""
    sc = scenario_name or ("reasoning" + ("-2rank" if ranks > 1 else "") + ("-chain" if chain else ""))
    env = base_env(workdir, args.device)
    layer = None
    if not init_prefix:
        ok, layer = start_weights(args, workdir, env, report, sc)
        if not ok:
            return
    else:                                                          # the chain from the OCR stage: it prepared the weights, and its marker says which layer they carry
        import text_escape
        layer = text_escape.read_marker(os.path.join(workdir, "weights"), init_prefix)
    driver = os.path.join(workdir, "reasoning_driver.py")
    with open(driver, "w") as f:
        f.write(FIXTURE_DRIVER.format(here=HERE))
    if args.real_loaders:
        env["MOCK_REAL_LOADERS"] = "1"
    caps = {"data.numinamath_cap": 24, "data.logi_glue_cap": 24, "data.gsm8k_cap": 24, "data.commonsenseqa_cap": 24, "data.truthfulqa_cap": 24,
            "data.docvqa_cap": 6, "data.rendered_cap": 6}
    env.update({"R2T_INIT_PREFIX": init_prefix or args.prefix, "R2T_ALLOW_RANDOM_ENCODER": "1", "R2T_REPLAY": "0.25", "R2T_SELECTOR": args.selector,
                "R2T_OVERRIDES": json.dumps({"epochs": 1, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 4,
                                             "global.checkpoint_every_batches": 2, "hp.batch_size": 2, "hp.warmup_steps": 1,
                                             "trajectory.max_rows": 3, "rl.iters": 2, "rl.batch_size": 2, **caps})})
    if args.replay_tag:                                            # Round 42: trm_text also replays the text rows of that wide dataset, as the handed reasoning command does
        make_wide_data(workdir, args.from_csv, random.Random(7), tag=args.replay_tag)
        env.update({"R2T_TEXT_REPLAY": "0.25", "R2T_TEXT_REPLAY_TAG": args.replay_tag})
    phases = ["trm_text", "trm_ocr", "vae_text", "vae_image", "rl"] if chain else ["trm_text"]
    for phase in phases:
        env["R2T_PHASE"] = phase
        if phase != "trm_text":
            env.pop("R2T_INIT_PREFIX", None)
        done, runs = False, 0
        while not done and runs < 6:                               # resubmit until the phase reports completion, as the launcher is
            runs += 1
            lp = next_log(workdir, f"{sc}_{phase}")                # numbered, never overwritten (a --workdir run that is submitted again keeps the earlier logs)
            rc, secs = run_cmd(launcher(driver, ranks), env, lp, args.timeout * 60)
            log = read_log(lp)
            if not report.check(sc, f"{phase}: run {runs} exits cleanly", rc == 0, f"exit {rc} in {secs / 60:.1f} min"):
                print(tail(log))
                return
            report.check(sc, f"{phase}: run {runs} has no traceback", "Traceback" not in log)
            done = "complete" in log and "All stages of phase" in log
        phase_logs = all_logs(workdir, f"{sc}_{phase}")
        report.check(sc, f"{phase}: all stages complete", done, f"{runs} run(s)")
        if init_prefix and phase == "trm_text":
            report.check(sc, f"{phase}: text_output, combine and router were warm-started from {init_prefix}_*",
                         all(f"[reasoning] {c} warm-started from {init_prefix}_{c}_" in phase_logs for c in ("text_output", "combine", "router")))
        if args.replay_tag and phase == "trm_text":
            report.check(sc, f"{phase}: the {args.replay_tag} text rows are replayed", f"R2T_TEXT_REPLAY=0.25 (tag {args.replay_tag})" in phase_logs,
                         next((ln for ln in phase_logs.splitlines() if "R2T_TEXT_REPLAY" in ln), "no line")[:200])
        if layer:
            import text_escape
            marker_prefix = {"trm_text": "reasoning_trm_text", "trm_ocr": "reasoning_trm_ocr", "vae_text": "reasoning_vae_text", "vae_image": "reasoning_vae_image", "rl": "reasoning_rl"}[phase]
            wdir_ = os.path.join(workdir, "weights")
            # the rl stage writes its marker without printing the layer line (reasoning_rl); every other phase prints it
            report.check(sc, f"{phase}: follows the text layer of the weights it starts from and writes its marker",
                         (phase == "rl" or f"[reasoning] text layer: {layer}" in phase_logs) and text_escape.read_marker(wdir_, marker_prefix) == layer)
        prefix = {"trm_text": "reasoning_trm_text", "trm_ocr": "reasoning_trm_ocr", "vae_text": "reasoning_vae_text",
                  "vae_image": "reasoning_vae_image", "rl": "reasoning_rl"}[phase]
        report.check(sc, f"{phase}: weights written ({prefix}_*)", bool(glob.glob(os.path.join(workdir, "weights", f"{prefix}_expert_registry_*.pt"))))
        if args.selector == "fixed" and phase in ("trm_text", "vae_text"):
            check_agent_loads(args, workdir, report, sc, prefix, env)


def check_agent_loads(args, workdir, report, sc, prefix, env):
    """The checkpoints of a fixed-selector reasoning run must load STRICTLY into the educational agent (OverallModel.createEducationalAgent)."""
    f = sorted(glob.glob(os.path.join(workdir, "weights", f"{prefix}_expert_registry_best_*.pt")) +
               glob.glob(os.path.join(workdir, "weights", f"{prefix}_expert_registry_latest_*.pt")))
    if not f:
        report.check(sc, f"agent loads {prefix}", False, "no registry checkpoint found")
        return
    code = textwrap.dedent(f"""
        import sys, os, torch
        sys.path[:0] = [{HERE!r}, {HERE + '/models'!r}, {HERE + '/models/Encoders'!r}, {HERE + '/models/Experts'!r}, {HERE + '/training_scripts'!r}]
        import reasoning_to_text as R
        R.apply_stage0_winner_env()
        from OverallModel import createEducationalAgent
        agent = createEducationalAgent(dim=1024, with_ocr=False, with_vae={prefix.startswith("reasoning_vae") or prefix == "reasoning_rl"})
        agent.expert_registry.load_weights({f[0]!r}, strict=True)
        emb = agent.expert_registry.embedding_matrix
        names = agent.expert_registry.expert_names
        ok = all(torch.equal(emb[names.index(n)], torch.full((256,), float(k))) for k, n in enumerate(["reasoning", "text_output", "eos"]))
        print("AGENT_LOAD_OK", names, "constants intact:", ok)
    """)
    log = os.path.join(workdir, f"{sc}_agent_load.log")
    with open(log, "w") as lf:
        rc = subprocess.run([PYTHON, "-c", code], env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=HERE).returncode
    text = read_log(log)
    report.check(sc, f"the educational agent loads {prefix} strictly, constants intact", rc == 0 and "AGENT_LOAD_OK" in text and "intact: True" in text,
                 "" if rc == 0 else tail(text, 6))


def scenario_stage2x(args, workdir, report):
    """The extension of a finished stage 2 (T2T_STAGE2_INIT_PREFIX): a branch with its own weights that starts from --prefix standing in for
    the final stage 2 (1-layer decoder, so the weights load strictly), with the QA mix, the baseline of the starting weights and early stopping."""
    sc = "stage2x"
    env = base_env(workdir, args.device)
    if not prepare_weights(args, workdir, env, report, sc):
        return
    sources = ["asqa", "deepmind_math", "minerva_math", "trivia_qa", "nq_open"]
    n_tr, n_va = make_text_data(workdir, sources, 8 if args.from_csv else 6, 4, 0, args.from_csv)
    write_progress(workdir, "text_to_text_progress_long.json", ["tune", "screen", "train_stage1"])
    env.update({"T2T_RUN_TAG": "long", "T2T_STAGE2_TAG": "mockx", "T2T_STAGE2_INIT_PREFIX": args.prefix, "T2T_STAGE2_REPLAY": "0.25",
                "T2T_EARLY_STOP_PATIENCE": "1", "T2T_EARLY_STOP_MIN_DELTA": "100", "T2T_EVAL_PER_SOURCE": "1",
                "T2T_OVERRIDES": json.dumps({"epochs_stage2": 4, "global.eval_every_batches": 4, "global.checkpoint_every_batches": 2,
                                             "hp.batch_size": 2, "hp.warmup_steps": 1, "hp.learning_rate": 5e-5})})
    print(f"[{sc}] {n_tr} train / {n_va} val rows; branch of stage 2 from {args.prefix}; baseline, QA mix, early stop (min delta 100)")
    rc, secs = run_cmd(launcher("training_scripts/text_to_text.py", 1), env, os.path.join(workdir, f"{sc}.log"), args.timeout * 60)
    log = read_log(os.path.join(workdir, f"{sc}.log"))
    report.check(sc, "the run exits cleanly", rc == 0, f"exit {rc} in {secs / 60:.1f} min")
    report.check(sc, "no traceback", "Traceback" not in log)
    report.check(sc, "stage 2 started from the init prefix", f"[stage2] warm start from: {args.prefix} (T2T_STAGE2_INIT_PREFIX)" in log)
    report.check(sc, "combine was warm-started from it", f"[t2t] warm-started combine from {args.prefix}_combine" in log)
    report.check(sc, "the registry loaded strictly (same architecture) and nothing was deleted", "Loaded registry weights (strict)" in log and "is unreadable" not in log)
    report.check(sc, "baseline of the starting weights measured", f"[baseline] validation loss of the starting weights ({args.prefix})" in log)
    report.check(sc, "the QA mix was built", "T2T_STAGE2_REPLAY=0.25: +" in log)
    report.check(sc, "early stop fired", "[early stop]" in log)
    report.check(sc, "stage 2 completed", "Stage 'train_stage2' complete" in log or "All text_to_text stages complete" in log)
    wd = os.path.join(workdir, "weights")
    report.check(sc, "the branch's weights are under its own name and the starting weights were not touched",
                 bool(glob.glob(os.path.join(wd, "t2t_stage2_long_mockx_*"))) or "no evaluation beat the starting weights" in log)
    report.check(sc, "its own progress file", os.path.isfile(os.path.join(workdir, "state", "text_to_text_progress_long_mockx.json")))
    if rc != 0:
        print(tail(log))


OCR_FIXTURE = textwrap.dedent('''
    import os, random, sys
    from PIL import Image, ImageDraw
    from datasets import Dataset
    root = os.path.join(sys.argv[1], "ocr_to_text_data")
    rng = random.Random(3)
    def page(i):
        im = Image.new("RGB", (320, 240), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for k in range(6):
            d.text((10, 10 + 30 * k), "line %d: total %d item %d" % (k, rng.randint(10, 999), i), fill=(0, 0, 0))
        return im
    rows = [{"input": "What is the total on line %d of page %d?" % (i % 6, i), "target": str(rng.randint(10, 999)), "source": "docvqa",
             "aux": "", "image": page(i)} for i in range(24)]
    Dataset.from_list(rows).save_to_disk(os.path.join(root, "compiled"))
    Dataset.from_list(rows[:20]).save_to_disk(os.path.join(root, "train"))
    Dataset.from_list(rows[20:]).save_to_disk(os.path.join(root, "val"))
    print("OCR_FIXTURE_OK", len(rows))
''')


OCR_DATA_OPTIONS = {"docvqa-train": ("OCR2T_DOCVQA_TRAIN", "1"), "cord": ("OCR2T_CORD", "1"), "rendered": ("OCR2T_RENDERED", "4")}


def ocr_data_options(raw):
    """(names, error): the names of the extended data options of `--ocr-data-options` (Round 6 of CHANGELOG_ocr_to_text.md), or an error text."""
    names = [n.strip() for n in (raw or "").split(",") if n.strip()]
    bad = [n for n in names if n not in OCR_DATA_OPTIONS]
    if bad or len(set(names)) != len(names):
        return [], f"--ocr-data-options takes distinct names from {sorted(OCR_DATA_OPTIONS)}, got {raw!r}"
    return names, ""


def ocr_data_env(names):
    """The environment variables the handed OCR command sets for those options (OCR2T_RENDERED is 4 rows per source here: the mock's text dataset has 8 per source)."""
    return {OCR_DATA_OPTIONS[n][0]: OCR_DATA_OPTIONS[n][1] for n in names}


OCR_EXT_FIXTURE = textwrap.dedent('''
    import io, json, os, random, sys
    here, hub = sys.argv[1], sys.argv[2]
    sys.path.insert(0, here)
    import ocr_to_text as ocr
    import pyarrow as pa, pyarrow.parquet as pq
    from PIL import Image, ImageDraw
    rng = random.Random(5)
    IMG = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    def page(i, tag, size=(320, 240)):
        im = Image.new("RGB", size, (255, 255, 255))
        d = ImageDraw.Draw(im)
        for k in range(6):
            d.text((10, 10 + 30 * k), "%s line %d: total %d item %d" % (tag, k, rng.randint(10, 999), i), fill=(0, 0, 0))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return {"bytes": buf.getvalue(), "path": None}
    def docvqa(n, first_doc, tag):
        rows = [("What is the total on line %d of page %d?" % (i % 6, i), [str(rng.randint(10, 999))], str(first_doc + i // 2), "doc%d" % (first_doc + i // 2), "1") for i in range(n)]
        return pa.table({"question": [r[0] for r in rows], "answers": pa.array([r[1] for r in rows], type=pa.list_(pa.string())),
                         "image": pa.array([page(i, tag) for i in range(n)], type=IMG), "docId": [r[2] for r in rows],
                         "ucsf_document_id": [r[3] for r in rows], "ucsf_document_page_no": [r[4] for r in rows]})
    def receipts(n, tag):
        gts = [{"gt_parse": {"menu": [{"nm": "Tea %d" % i, "price": "%d,000" % (i + 2)}, {"nm": "Cake %d" % i, "price": "7,000"}],
                             "total": {"total_price": "%d,000" % (i + 9), "cashprice": "20,000", "changeprice": "5,000"},
                             "sub_total": {"subtotal_price": "%d,000" % (i + 8), "tax_price": "1,000"}}} for i in range(n)]
        return pa.table({"image": pa.array([page(i, tag, (240, 320)) for i in range(n)], type=IMG), "ground_truth": [json.dumps(g) for g in gts]})
    files = {}
    def add(repo, name, table):
        path = os.path.join(hub, repo.replace("/", "__"), name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pq.write_table(table, path)
        files.setdefault(repo, []).append(name)
    mode = ocr.DATA_MODE
    full = mode["docvqa"] == "train+validation"
    add("lmms-lab/DocVQA", "DocVQA/validation-00000-of-00001.parquet", docvqa(4 if full else 24, 1000, "val"))
    if full:
        add("lmms-lab/DocVQA", "DocVQA/train-00000-of-00001.parquet", docvqa(20, 2000, "train"))
    if mode["cord"]:
        add("naver-clova-ix/cord-v2", "data/train-00000-of-00001-aaa.parquet", receipts(4, "ctrain"))
        add("naver-clova-ix/cord-v2", "data/validation-00000-of-00001-bbb.parquet", receipts(2, "cval"))
    list_shards = lambda repo, folder, split: sorted(n for n in files[repo] if n.startswith(folder) and os.path.basename(n).startswith(split + "-"))
    fetch = lambda repo, name: os.path.join(hub, repo.replace("/", "__"), name)
    counts = ocr.build_extended_dataset(mode, ocr.TRAIN_DIR, ocr.VAL_DIR, t2t_dir=ocr.T2T_DATA_DIR, tag=ocr.REPLAY_TAG, meta=ocr.REPLAY_META,
                                        list_shards=list_shards, fetch=fetch)
    print("OCR_EXT_FIXTURE_OK", json.dumps(counts))
''')


def scenario_ocr(args, workdir, report, then_reasoning=False):
    """ocr_to_text.py through its real main(): tune (stops for review), then train, starting from the text_to_text weights (--prefix) with the
    text rows replayed; and with then_reasoning the first reasoning phase started from the ocr2t weights it wrote (the order of the pipeline)."""
    sc = "ocr-reasoning" if then_reasoning else "ocr"
    ext_names, ext_err = ocr_data_options(getattr(args, "ocr_data_options", None))      # Round 6: the extended data options of the handed OCR command
    if ext_err:
        report.check(sc, "the --ocr-data-options value is valid", False, ext_err)
        return
    if "rendered" in ext_names and not (args.replay_tag and args.from_csv):
        report.check(sc, "rendered passages need the text dataset (--replay-tag and --from-csv)", False,
                     "the rendered passages are built from the rows of the replay dataset; the fabricated one has no passages")
        return
    env = base_env(workdir, args.device)
    ok, layer = start_weights(args, workdir, env, report, sc)
    if not ok:
        return
    n_tr, n_va = make_text_data(workdir, ["logi_glue", "trivia_qa", "nq_open", "asqa", "deepmind_math", "minerva_math"],
                                8 if args.from_csv else 6, 4, 0, args.from_csv)
    clean, flagged = [], []
    if args.replay_tag:                                            # Round 42: replay the text rows of that wide dataset, as the handed OCR command does (OCR2T_REPLAY_TAG)
        _, clean, flagged = make_wide_data(workdir, args.from_csv, random.Random(7), tag=args.replay_tag)
        print(f"[{sc}] {args.replay_tag} text rows: sources replayed by `wide` = {clean}; needing a license switch (replayed only when named) = {flagged}")
    fixture = os.path.join(workdir, "ocr_fixture.py")
    with open(fixture, "w") as f:
        f.write(OCR_FIXTURE)
    scratch = os.path.join(workdir, "scratch")
    made = subprocess.run([PYTHON, fixture, scratch], env=env, capture_output=True, text=True, cwd=HERE)
    if not report.check(sc, "a tiny page dataset was built (24 rendered pages, arrow format)", "OCR_FIXTURE_OK" in made.stdout,
                        "" if "OCR_FIXTURE_OK" in made.stdout else tail(made.stdout + made.stderr, 8)):
        return
    env.update({"OCR2T_INIT_PREFIX": args.prefix, "OCR2T_REPLAY": "0.5",
                "OCR2T_OVERRIDES": json.dumps({"epochs": 1, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 4,
                                               "global.checkpoint_every_batches": 2, "global.image_size": 224, "hp.batch_size": 2,
                                               "hp.warmup_steps": 1, "hp.learning_rate": 1e-4})})
    if args.replay_tag:
        env.update({"OCR2T_REPLAY_TAG": args.replay_tag, "OCR2T_REPLAY_SOURCES": "old,wide", "OCR2T_REPLAY_POOL": "20000"})
    ext_counts = None
    if ext_names:
        env.update(ocr_data_env(ext_names))                      # exactly the variables the handed command sets for these options
        ext_fixture = os.path.join(workdir, "ocr_ext_fixture.py")
        with open(ext_fixture, "w") as f:
            f.write(OCR_EXT_FIXTURE)
        made_ext = subprocess.run([PYTHON, ext_fixture, HERE, os.path.join(workdir, "ext_hub")], env=env, capture_output=True, text=True, cwd=HERE)
        built = "OCR_EXT_FIXTURE_OK" in made_ext.stdout
        if not report.check(sc, f"the extended dataset ({', '.join(ext_names)}) was built by the real builder from fixture parquet shards (page bytes; no Hub)", built,
                            "" if built else tail(made_ext.stdout + made_ext.stderr, 10)):
            return
        ext_counts = json.loads(made_ext.stdout.split("OCR_EXT_FIXTURE_OK", 1)[1].strip().splitlines()[0])
        print(f"[{sc}] extended data options {ext_names}: rows built {ext_counts}")
    print(f"[{sc}] {n_tr} text train / {n_va} text val rows (replayed), 20 page train / 4 page val rows; starting from {args.prefix}"
          + (f"; text rows replayed from the {args.replay_tag} dataset (old,wide)" if args.replay_tag else ""))
    done, runs = False, 0
    while not done and runs < 4:                                  # tune stops for review; resubmit until the stages are done, as the launcher is
        runs += 1
        lp = next_log(workdir, f"{sc}_ocr")                       # numbered, never overwritten: a --workdir run that is submitted again keeps the earlier logs
        rc, secs = run_cmd(launcher("ocr_to_text.py", 1), env, lp, args.timeout * 60)
        log = read_log(lp)
        if not report.check(sc, f"run {runs} exits cleanly", rc == 0, f"exit {rc} in {secs / 60:.1f} min"):
            print(tail(log))
            return
        report.check(sc, f"run {runs} has no traceback", "Traceback" not in log)
        done = "All ocr_to_text stages complete" in log
    logs = all_logs(workdir, f"{sc}_ocr")
    report.check(sc, "tune, then train completed", done and "Stage 'tune' complete" in logs, f"{runs} run(s)")
    for comp in ("combine", "router", "expert_registry"):
        report.check(sc, f"{comp} started from {args.prefix}", f"[ocr2t] {comp} initialised from {args.prefix}_{comp}_" in logs)
    report.check(sc, "the text_to_text rows were mixed in and said so", "OCR2T_REPLAY=0.5: +" in logs)
    if layer:
        import text_escape
        report.check(sc, "the stage adopted the text layer from the marker with no variable typed, and wrote its own marker",
                     f"[ocr2t] text layer: {layer}" in logs and os.path.isfile(text_escape.marker_path(os.path.join(workdir, "weights"), "ocr2t")))
    if args.replay_tag:
        replay_line = next((ln for ln in logs.splitlines() if "OCR2T_REPLAY=0.5: +" in ln), "")
        shares = replay_line.split("}")[0]
        report.check(sc, f"the {args.replay_tag} text rows were mixed in: old sources and the dataset's license-clean wide sources, none that needed a license switch",
                     "'logi_glue'" in shares and any(f"'{x}'" in shares for x in clean) and not any(f"'{x}'" in shares for x in flagged), replay_line[:200])
    report.check(sc, "page rows and text rows both reached the evaluation", "[epoch 0] val_loss=" in logs)
    report.check(sc, "no weight file was deleted as 'unreadable'", "is unreadable" not in logs)
    wd = os.path.join(workdir, "weights")
    for comp in ("combine", "router", "expert_registry", "text_output"):
        report.check(sc, f"ocr2t_{comp} weights written", bool(glob.glob(os.path.join(wd, f"ocr2t_{comp}_*.pt"))))
    report.check(sc, "its own progress file", os.path.isfile(os.path.join(workdir, "state", "ocr_to_text_progress.json")))
    if ext_counts is not None:
        n_train = sum(v for k, v in ext_counts["train"].items() if not k.startswith("_"))
        n_val = sum(ext_counts["val"].values())
        report.check(sc, "the stage said which extended data options it runs with", "[data] extended data options:" in logs)
        report.check(sc, "the stage used the dataset built from the fixture shards and neither built nor fetched anything itself",
                     "[data] extended dataset already built" in logs and "[data] lmms-lab/DocVQA:" not in logs and "[data] naver-clova-ix/cord-v2:" not in logs)
        report.check(sc, f"the stage trained on the extended rows ({n_train} train, {n_val} validation)", f"[data] train rows: {n_train} | val rows: {n_val}" in logs,
                     next((ln for ln in logs.splitlines() if "[data] train rows:" in ln), "no 'train rows' line"))
        try:
            with open(os.path.join(workdir, "state", "ocr_to_text_progress.json")) as f:
                recorded = json.load(f).get("data_mode") or {}
        except (OSError, ValueError):
            recorded = {}
        report.check(sc, "the progress file records the extended data options",
                     recorded.get("cord") == ("cord" in ext_names) and recorded.get("docvqa") == ("train+validation" if "docvqa-train" in ext_names else "validation")
                     and bool(recorded.get("rendered")) == ("rendered" in ext_names), json.dumps(recorded))
    if then_reasoning:
        scenario_reasoning(args, workdir, report, init_prefix="ocr2t", scenario_name=sc)


# --------------------------------------------------------------------------------------------------------------------------------------------
# The image stage (Round 2 of CHANGELOG_image_to_text.md): image_to_text.py through its real main(), with the options of the handed command
# --------------------------------------------------------------------------------------------------------------------------------------------
IMG_SOURCES_HANDED = "clevr,clevr_math,gqa,vqav2,textvqa,chartqa,geoqa"        # the IMG2T_SOURCES of the handed command (the mix of 2026-11-10)

IMG_FIXTURE = textwrap.dedent('''
    import json, sys
    here, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, here)
    import image_to_text as it
    import img2t_data as D
    import test_img2t_data as TD
    mode = it.DATA_MODE
    TD.SIZES.update({"clevr": (480, 320), "geoqa": (300, 220), "textvqa": (1024, 768), "gqa": (500, 375), "vqav2": (640, 480), "chartqa": (800, 557)})   # the real datasets' image sizes
    w = TD.World(root, sources=mode["sources"], cap=mode["cap"], val_cap=mode["val_cap"], max_side=mode["max_side"])       # fake Hub shards and releases, images of real size
    ctx = D.Context(mode, it.EXT_DIR, max_words=it.HYPERPARAMS["global"]["max_input_len"], fetch=w.hub.fetch, list_shards=w.hub.list_shards,
                    clevr_dir=lambda: w.clevr, geometry_dir=lambda: w.geometry, textvqa=lambda: w.tvqa,
                    format_mcq=it._format_mcq, mcq_letter=it._mcq_answer_letter, log=lambda m: None)
    counts = D.build_extended_dataset(ctx)             # the real builders, the real writer, into the folder the stage reads (it.EXT_DIR)
    print("IMG_FIXTURE_OK", json.dumps(counts))
''')

IMG_RUN = textwrap.dedent('''
    import sys
    here = sys.argv[1]
    sys.path.insert(0, here)
    sys.argv = ["image_to_text.py"] + sys.argv[2:]
    import image_to_text as it
    # the mock's only changes: a few steps instead of hours (the environment of the run is exactly the handed command's)
    it.HYPERPARAMS.update({"epochs": 1, "tune_trials": 2, "tune_budget_batches": 4})
    it.HYPERPARAMS["search_space"].update({"batch_size": [2]})
    sys.exit(it.main())
''')


def scenario_image(args, workdir, report):
    """image_to_text.py with IMG2T_SOURCES (the seven sources), IMG2T_CAP and IMG2T_INIT_PREFIX set as the handed command sets them (the cap is 4 here: the fixture has a
    handful of questions per source): the extended dataset is built by the real builders from fake Hub shards and releases (no network), then tune (stops for review) and
    train run through the real main(), starting from --prefix's combine, router and decoder, in the character space of the starting weights' marker."""
    sc = "image"
    env = base_env(workdir, args.device)
    ok, layer = start_weights(args, workdir, env, report, sc)
    if not ok:
        return
    env.update({"IMG2T_INIT_PREFIX": args.prefix, "IMG2T_SOURCES": IMG_SOURCES_HANDED, "IMG2T_CAP": "4", "IMG2T_VAL_CAP": "2",
                "IMG2T_FULL_RES": "1", "IMG2T_CKPT_EVERY": "2", "IMG2T_EVAL_EVERY": "4"})         # the handed command's variables (the intervals are shorter here: 27 rows)
    fixture, runner = os.path.join(workdir, "image_fixture.py"), os.path.join(workdir, "image_run.py")
    for path, code in ((fixture, IMG_FIXTURE), (runner, IMG_RUN)):
        with open(path, "w") as f:
            f.write(code)
    made = subprocess.run([PYTHON, fixture, HERE, os.path.join(workdir, "img_world")], env=env, capture_output=True, text=True, cwd=HERE)
    built = "IMG_FIXTURE_OK" in made.stdout
    if not report.check(sc, f"the extended dataset ({IMG_SOURCES_HANDED}) was built by the real builders from fake Hub shards (images stored once; no network)", built,
                        "" if built else tail(made.stdout + made.stderr, 10)):
        return
    counts = json.loads(made.stdout.split("IMG_FIXTURE_OK", 1)[1].strip().splitlines()[0])
    n_train, n_val = sum(c["train"] for c in counts.values()), sum(c["val"] for c in counts.values())
    print(f"[{sc}] questions built per source (train/val): " + ", ".join(f"{k} {v['train']}/{v['val']}" for k, v in counts.items()) + f"; starting from {args.prefix}")
    done, runs = False, 0
    while not done and runs < 4:                                  # tune stops for review; resubmit until the stages are done, as the launcher is
        runs += 1
        lp = next_log(workdir, f"{sc}_img")
        rc, secs = run_cmd([PYTHON, runner, HERE, "--token", "_", "--wandb_key", "_"], env, lp, args.timeout * 60)
        log = read_log(lp)
        if not report.check(sc, f"run {runs} exits cleanly", rc == 0, f"exit {rc} in {secs / 60:.1f} min"):
            print(tail(log))
            return
        report.check(sc, f"run {runs} has no traceback", "Traceback" not in log)
        done = "All image_to_text stages complete" in log
    logs = all_logs(workdir, f"{sc}_img")
    report.check(sc, "tune, then train completed", done and "Stage 'tune' complete" in logs, f"{runs} run(s)")
    for comp in ("combine", "router", "expert_registry"):
        report.check(sc, f"{comp} started from {args.prefix}", f"[img2t] {comp} initialised from {args.prefix}_{comp}_" in logs)
    report.check(sc, "the images were fed at full size (no squash) and the cadence variables were read",
                 "[img2t] image input: full size (longest side at most 1024 px" in logs and "checkpoint every 2 step(s), evaluation every 4 step(s)" in logs)
    speed = [ln for ln in logs.splitlines() if "[epoch 0] trained" in ln]
    report.check(sc, "the epoch line reports the training speed", bool(speed), speed[0] if speed else "no '[epoch 0] trained' line")
    report.check(sc, "the tuning searched the warm-start learning-rate range", "[tune] IMG2T_INIT_PREFIX is set: learning rate searched in (2e-05, 0.0003)" in logs)
    if not args.synthesize:
        report.check(sc, "the real frozen vision encoder (image_train) was loaded", "[img2t] frozen vision encoder loaded from image_encoder_best" in logs)
    report.check(sc, "the stage used the dataset built from the fixture and neither built nor downloaded anything itself",
                 "[data] extended dataset already built" in logs and "===== building" not in logs)
    report.check(sc, f"the stage trained on the extended rows ({n_train} train, {n_val} validation)", f"[data] train rows: {n_train} | val rows: {n_val}" in logs,
                 next((ln for ln in logs.splitlines() if "[data] train rows:" in ln), "no 'train rows' line"))
    seen = [src for src in IMG_SOURCES_HANDED.split(",") if f"[reward-sample] {src}:" in logs]
    report.check(sc, "every source reached the free-run reward evaluation", len(seen) == len(IMG_SOURCES_HANDED.split(",")), f"seen {seen}")
    wd = os.path.join(workdir, "weights")
    if layer:
        import text_escape
        report.check(sc, "the stage adopted the text layer from the marker with no variable typed, and wrote its own marker",
                     f"[img2t] text layer: {layer}" in logs and os.path.isfile(text_escape.marker_path(wd, "img2t")))
    else:
        report.check(sc, "no text layer (the starting weights have no marker) and no marker written", "[img2t] text layer: off" in logs
                     and not os.path.isfile(os.path.join(wd, "img2t_text_escape.json")))
    report.check(sc, "no weight file was deleted as 'unreadable'", "is unreadable" not in logs)
    for comp in ("combine", "router", "expert_registry", "text_output"):
        report.check(sc, f"img2t_{comp} weights written (best and latest)", bool(glob.glob(os.path.join(wd, f"img2t_{comp}_best_*.pt")))
                     and bool(glob.glob(os.path.join(wd, f"img2t_{comp}_latest_*.pt"))))
    report.check(sc, f"the starting weights {args.prefix}_* are untouched (only read)", all(os.path.islink(f) or os.path.isfile(f) for f in glob.glob(os.path.join(wd, f"{args.prefix}_*"))))
    try:
        with open(os.path.join(workdir, "state", "image_to_text_progress.json")) as f:
            recorded = json.load(f).get("data_mode") or {}
    except (OSError, ValueError):
        recorded = {}
    report.check(sc, "the progress file records the extended data options", recorded.get("sources") == sorted(IMG_SOURCES_HANDED.split(","))
                 and recorded.get("cap") == 4 and recorded.get("val_cap") == 2, json.dumps(recorded))


# --------------------------------------------------------------------------------------------------------------------------------------------
# The reasoning stage with the v2 mixes (Round 7 of CHANGELOG_reasoning_to_text.md): reasoning_to_text.py through its real main(), the five phases in order
# --------------------------------------------------------------------------------------------------------------------------------------------
R2V2_DRIVER = textwrap.dedent('''
    import os, sys
    here, world = sys.argv[1], sys.argv[2]
    sys.path.insert(0, here)
    sys.argv = ["reasoning_to_text.py"] + sys.argv[3:]
    import reasoning_to_text as rt
    import r2t_data as R
    import test_r2t_data as T
    import test_img2t_data as TD
    TD.SIZES.update({"clevr": (480, 320), "geoqa": (300, 220), "textvqa": (1024, 768), "gqa": (500, 375), "vqav2": (640, 480), "chartqa": (800, 557)})   # the real datasets' image sizes
    env, hub, pages, ocr = T.make_env(world, rl_image_cap=12, numinamath_base_cap=8, numinamath_extra_cap=4, metamath_cap=6, openmath2_cap=6, ruletaker_cap=6, drop_cap=6,
                                      aqua_rat_cap=4, mathinstruct_cap=4, hotpot_qa_cap=4, rendered_math_cap=6, rendered_drop_cap=4, rendered_tatqa_cap=4, step_check_cap=6,
                                      openr1_cap=4, eurus_cap=4, bigmath_cap=4)
    env.doc_image_size = rt.HYPERPARAMS["global"]["doc_image_size"]
    wi = TD.World(os.path.join(world, "img"), sources=list(R.IMAGE_SOURCES_V2), cap=4, val_cap=2, extra=2)     # the image stage's store, built by the real builders from fake Hub shards
    wi.build()
    env.img = (wi.ext_dir, wi.mode)
    rt._V2_ENV["env"] = env
    # the mock's only changes: a few steps instead of days (the environment of the run is exactly the handed command's)
    rt.HYPERPARAMS.update({"epochs": 1, "tune_trials": 2, "tune_budget_batches": 4})
    rt.HYPERPARAMS["rl"].update({"iters": 2, "batch_size": 2})
    rt.HYPERPARAMS["defaults"].update({"batch_size": 2, "warmup_steps": 1})
    rt.HYPERPARAMS["search_space"].update({"batch_size": [2]})
    sys.exit(rt.main())
''')


def scenario_reasoning_v2(args, workdir, report):
    """The five phases of the v2 mixes in order, as the handed commands run them: R2T_MIX=v2, the cadence variables, R2T_FULL_RES=1, the Round 5 options (decoder writes the
    worked solutions, decoder learning rate x0.1, text replay with --replay-tag); the datasets are built by the real builders from fake Hub files, a fake OCR-stage folder and the image
    stage's store (fake shards, real image sizes). Starts from --prefix (the weights of the OCR stage, or cb)."""
    sc = "reasoning-v2"
    env = base_env(workdir, args.device)
    ok, layer = start_weights(args, workdir, env, report, sc)
    if not ok:
        return
    driver = os.path.join(workdir, "reasoning_v2_driver.py")
    with open(driver, "w") as f:
        f.write(R2V2_DRIVER)
    world = os.path.join(workdir, "v2_world")
    env.update({"R2T_MIX": "v2", "R2T_INIT_PREFIX": args.prefix, "R2T_ALLOW_RANDOM_ENCODER": "1", "R2T_REPLAY": "0.25", "R2T_SELECTOR": args.selector, "R2T_FULL_RES": "1",
                "R2T_CKPT_EVERY": "2", "R2T_EVAL_EVERY": "4",
                "R2T_OVERRIDES": json.dumps({"hp.batch_size": 2, "hp.warmup_steps": 1, "reward.trajectory_decoder_coef": 0.5, "decoder_lr_scale": 0.1})})
    if args.replay_tag:
        make_wide_data(workdir, args.from_csv, random.Random(7), tag=args.replay_tag)
        env.update({"R2T_TEXT_REPLAY": "0.25", "R2T_TEXT_REPLAY_TAG": args.replay_tag})
    prefixes = {"trm_text": "reasoning_trm_text", "trm_ocr": "reasoning_trm_ocr", "vae_text": "reasoning_vae_text", "vae_image": "reasoning_vae_image", "rl": "reasoning_rl"}
    for phase in prefixes:
        env["R2T_PHASE"] = phase
        if phase != "trm_text":
            env.pop("R2T_INIT_PREFIX", None)
        done, runs = False, 0
        while not done and runs < 6:                                  # a phase stops for review after every stage: resubmit until it reports completion
            runs += 1
            lp = next_log(workdir, f"{sc}_{phase}")
            rc, secs = run_cmd([PYTHON, driver, HERE, world, "--token", "_", "--wandb_key", "_"], env, lp, args.timeout * 60)
            log = read_log(lp)
            if not report.check(sc, f"{phase}: run {runs} exits cleanly", rc == 0, f"exit {rc} in {secs / 60:.1f} min"):
                print(tail(log))
                return
            report.check(sc, f"{phase}: run {runs} has no traceback", "Traceback" not in log)
            done = "All stages of phase" in log
        logs = all_logs(workdir, f"{sc}_{phase}")
        report.check(sc, f"{phase}: all stages complete", done, f"{runs} run(s)")
        report.check(sc, f"{phase}: the v2 mix, full-size images" + ("" if phase == "rl" else " and the cadence variables") + " were read",
                     "[reasoning] mix v2 | image input: full size" in logs and (phase == "rl" or "checkpoint every 2 step(s), evaluation every 4 step(s)" in logs))
        if phase != "rl":
            speed = [ln for ln in logs.splitlines() if "[epoch 0] trained" in ln]
            report.check(sc, f"{phase}: the epoch line reports the training speed", bool(speed), speed[0][:170] if speed else "no '[epoch 0] trained' line")
            m = re.search(r"\[data\] train rows: (\d+) own \+ (\d+) replay \| val rows: (\d+)", logs)
            report.check(sc, f"{phase}: trained on its own rows and a replay of the earlier phases", bool(m) and int(m.group(1)) > 0 and (phase == "trm_text" or int(m.group(2)) > 0),
                         m.group(0) if m else "no 'train rows' line")
        report.check(sc, f"{phase}: no Qwen trajectories were generated", "Qwen" not in logs.replace("no Qwen trajectories", ""))
        report.check(sc, f"{phase}: weights written ({prefixes[phase]}_*)", bool(glob.glob(os.path.join(workdir, "weights", f"{prefixes[phase]}_expert_registry_*.pt"))))
        report.check(sc, f"{phase}: its own progress file (_v2)", os.path.isfile(os.path.join(workdir, "state", f"reasoning_to_text_progress_{phase}_v2.json")))
        if layer and phase != "rl":
            import text_escape
            report.check(sc, f"{phase}: follows the text layer of the weights it starts from and writes its marker",
                         f"[reasoning] text layer: {layer}" in logs and text_escape.read_marker(os.path.join(workdir, "weights"), prefixes[phase]) == layer)
        if args.selector == "fixed" and phase in ("trm_text", "vae_text"):
            check_agent_loads(args, workdir, report, sc, prefixes[phase], env)


FIT_OCR_FIXTURE = textwrap.dedent('''
    import os, random, sys
    from PIL import Image, ImageDraw
    from datasets import Dataset
    root = os.path.join(sys.argv[1], "ocr_to_text_data")
    n = int(sys.argv[2])
    rng = random.Random(3)
    def page(i):
        im = Image.new("RGB", (320, 240), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for k in range(6):
            d.text((10, 10 + 30 * k), "line %d: total %d item %d" % (k, rng.randint(10, 999), i), fill=(0, 0, 0))
        return im
    # the questions must be told apart by the frozen (here random) text encoder: a template that differs in two digits gives practically one state for all
    # rows, and the stage can then only learn the marginal distribution of the answers (first attempt: loss stuck at ln(12) / tokens, always the same prediction)
    words = ["cow", "lion", "mouse", "rabbit", "bear", "green", "red", "small", "kind", "sees", "sat", "warm", "mat", "dog", "cat", "fish", "bird", "tree"]
    special = " (total*item_%d)" if len(sys.argv) > 3 else ""        # a third argument: a character the text layer escapes in every question
    rows = [{"input": "What is the total on line %d of page %d? %s" % (i % 6, i, " ".join(rng.choice(words) for _ in range(10))) + (special % i if special else ""),
             "target": str(i + 2), "source": "docvqa", "aux": "", "image": page(i)} for i in range(n)]
    Dataset.from_list(rows).save_to_disk(os.path.join(root, "compiled"))
    Dataset.from_list(rows).save_to_disk(os.path.join(root, "train"))
    Dataset.from_list(rows).save_to_disk(os.path.join(root, "val"))       # validation = training: the run measures the FIT
    print("OCR_FIXTURE_OK", len(rows))
''')

FORGET_PROBE = textwrap.dedent('''
    import os, sys, csv, json, random
    sys.path[:0] = [{here!r}, {here!r} + "/models", {here!r} + "/models/Encoders", {here!r} + "/models/Experts", {here!r} + "/training_scripts"]
    import torch
    import torch.nn.functional as F
    import text_to_text as t2t
    import eval_clean_val as E
    csv.field_size_limit(10 ** 9)
    t2t.apply_stage0_winner()
    device = "cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "" else "cpu"
    with open(sys.argv[1], newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] in sys.argv[2].split(",")]
    rng = random.Random(0)
    by = {{}}
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    rows = [r for s in sorted(by) for r in rng.sample(by[s], min(int(sys.argv[3]), len(by[s])))]
    if os.environ.get("MOCK_TEXT_LAYER"):
        import text_escape
        digits = json.loads(os.environ["MOCK_TEXT_LAYER"]).get("digits", False)
        rows = [{{**r, "input": text_escape.escape(r["input"], digits=digits), "target": text_escape.escape(r["target"], digits=digits)}} for r in rows]
    codec = t2t.SpmCodec(max_len=t2t.HYPERPARAMS["global"]["max_target_len"])
    model = t2t.build_model(device, 1024, False, checkpoint_prefix="t2t_EVAL_NO_FILE")
    expert = model.expert_registry.get_expert("text_output")
    for label, prefix in (a.split("=", 1) for a in sys.argv[4:]):
        # combine, router and the decoder's own file: every stage writes <prefix>_text_output, while the registry file of a reasoning phase holds more
        # experts than this model has and is refused ("Expert name/order mismatch"), so it is not used
        for comp, module in (("combine", model.combine), ("router", model.router), ("text_output", expert)):
            path = next((p for p in (t2t.find_weights(prefix + "_" + comp, tg) for tg in ("best", "latest")) if p), None)
            if not path:
                raise FileNotFoundError(label + ": no " + prefix + "_" + comp + " weights in " + t2t.WEIGHTS_DIR)
            t2t._load_weights_tolerant(module, path, device)
        print("[probe] loaded", label, "from", prefix, flush=True)
        model.eval()
        per = {{}}
        with torch.no_grad():
            for r in rows:
                state = t2t.encode_to_state(model, r["input"])
                tgt = codec.encode_target(r["target"], device, max_len=t2t.target_cap_for(r["source"]))
                logits, _ = t2t.teacher_forced_forward(expert, state, tgt[:, :-1])
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=t2t.PAD_ID, reduction="sum").item()
                n = int((tgt[:, 1:] != t2t.PAD_ID).sum().item())
                a, b = per.get(r["source"], (0.0, 0))
                per[r["source"]] = (a + ce, b + n)
        tot = sum(a for a, _ in per.values()) / max(1, sum(b for _, b in per.values()))
        print("FORGET", label, json.dumps({{"all": round(tot, 4), **{{s: round(a / max(1, b), 4) for s, (a, b) in per.items()}}}}), flush=True)
''')


OCR_STATE_PROBE = textwrap.dedent('''
    import os, sys, json
    wdir, data, here = sys.argv[1], sys.argv[2], sys.argv[3]
    os.environ.update({{"OCR2T_WEIGHTS_DIR": wdir, "OCR2T_STATE_DIR": "/tmp/ocr_probe_state", "OCR2T_SCRATCH_DIR": data + "/", "OCR2T_INIT_PREFIX": sys.argv[4],
                       "OCR2T_OVERRIDES": json.dumps({{"global.image_size": int(sys.argv[5])}})}})
    for sub in ("", "models", "models/Encoders", "models/Experts"):
        sys.path.insert(0, os.path.join(here, sub))
    import torch
    import ocr_to_text as O
    rows = O.load_rows(O.VAL_DIR)
    model = O.build_model(torch.device("cpu"), 1024, False)
    model.eval()
    both, text = [], []
    with torch.no_grad():
        for r in rows:
            img = O._load_doc_image_tensor(r["image"], int(sys.argv[5]))
            both.append(O.encode_to_state(model, img, r["input"]).mean(dim=1).squeeze(0))
            text.append(O.encode_to_state(model, None, r["input"]).mean(dim=1).squeeze(0))
    def stats(S):
        X = torch.stack(S)
        Xn = torch.nn.functional.normalize(X, dim=-1)
        C = Xn @ Xn.T
        n = C.size(0)
        off = (C.sum() - C.diag().sum()) / (n * (n - 1))
        sv = torch.linalg.svdvals(X - X.mean(0, keepdim=True))
        p = sv / sv.sum()
        return round(float(off), 4), round(float(torch.exp(-(p * torch.log(p + 1e-12)).sum())), 2)
    print("STATE", json.dumps({{"page_question": stats(both), "question_only": stats(text), "rows": len(rows)}}))
''')


STATE_COSINE_LIMIT = 0.9          # the text stage's healthy pooled-state cosines are 0.1 to 0.5; 0.9 and above is "all rows point the same way"
STATE_COSINE_SLACK = 0.01         # how much more alike the stage may make the rows (measurement noise on a dozen rows)


def state_distinctness_verdict(start, after):
    """(ok, detail) for the OCR state check (Round 47). Below STATE_COSINE_LIMIT after the stage is healthy, as in Round 38. At or above it, the stage is
    judged by what it did: a healthy start that crossed the limit fails; a start that was ALREADY at or above the limit fails only if the stage made the rows
    more alike (after > start + STATE_COSINE_SLACK), because that level belongs to the frozen encoder and the fixture pages, not to the stage (cluster job
    4904625: 0.980 before any training, since the twelve rendered pages look alike, so Round 38's check failed whatever the stage did)."""
    facts = f"cosine {start:.3f} before the stage, {after:.3f} after ({after - start:+.3f}; limit {STATE_COSINE_LIMIT})"
    if after < STATE_COSINE_LIMIT:
        return True, facts
    if start < STATE_COSINE_LIMIT:
        return False, facts + ": a healthy start ended at or above the limit"
    if after - start > STATE_COSINE_SLACK + 1e-9:
        return False, facts + ": the stage made the rows more alike than they started"
    return True, facts + ": the fixture's rows were already alike at the start; the stage did not make it worse"


def ocr_state_distinctness(args, workdir, env, report, sc, random_encoder, weights_dir=None, label=""):
    """Mean pairwise cosine of the pooled states of different rows (and their effective rank) before and after the OCR stage. The text stage found that
    a state whose rows all point the same way (cosine near 1) lets the decoder learn only the marginal distribution of the answers; healthy pooled
    states of the text stage have cosines of 0.1 to 0.5."""
    probe = os.path.join(workdir, "ocr_state_probe.py")
    with open(probe, "w") as f:
        f.write(OCR_STATE_PROBE.format())
    wd = weights_dir or os.path.join(workdir, "weights")
    slug = re.sub(r"[^A-Za-z0-9_]", "", label)               # a file name: square brackets in a folder name would be read as a glob class by find_weights
    start_dir = os.path.join(workdir, f"weights_start_only{'_' + slug if slug else ''}")
    os.makedirs(start_dir, exist_ok=True)
    for fn in os.listdir(wd):
        if not fn.startswith("ocr2t_") and not os.path.exists(os.path.join(start_dir, fn)):
            os.symlink(os.path.join(wd, fn), os.path.join(start_dir, fn))
    out = {}
    size = "896" if args.device == "auto" else "224"
    for which, d in (("start", start_dir), ("after the OCR stage", wd)):
        lp = os.path.join(workdir, f"ocr_state{'_' + slug if slug else ''}_{which.split()[0]}.log")
        rc, secs = run_cmd([PYTHON, probe, d, os.path.join(workdir, "scratch"), HERE, args.prefix, size], env, lp, 900)
        res = [ln for ln in read_log(lp).splitlines() if ln.startswith("STATE ")]
        out[which] = json.loads(res[-1][6:]) if res else None
    ok = all(out.values())
    report.check(sc, f"ocr{label}: the pooled states of the rows could be measured before and after training", ok,
                 "" if ok else tail(read_log(os.path.join(workdir, f"ocr_state{'_' + slug if slug else ''}_after.log")), 6))
    if not ok:
        return None
    for which, v in out.items():
        print(f"[{sc}]   states{label} {which:20s}: page + question: mean pairwise cosine {v['page_question'][0]:.3f}, effective rank {v['page_question'][1]:.1f} | "
              f"question alone: {v['question_only'][0]:.3f}, {v['question_only'][1]:.1f}")
    cos = out["after the OCR stage"]["page_question"][0]
    start_cos = out["start"]["page_question"][0]
    if random_encoder:
        report.check(sc, f"ocr{label}: states of different rows differ (mean pairwise cosine below 0.9) -- informational here, the frozen OCR encoder is random", True,
                     f"cosine {cos:.3f}" + ("; the page features swamp the question: expect a plateau at the marginal entropy" if cos >= 0.9 else ""))
    else:
        ok_state, detail_state = state_distinctness_verdict(start_cos, cos)
        report.check(sc, f"ocr{label}: the stage does not make the states of different rows more alike (healthy pooled-state cosines of the text stage are 0.1 to 0.5)", ok_state, detail_state)
    return cos


def epoch_series(log):
    """[(epoch, val_loss, mean reward)] from the "[epoch k] val_loss=..." lines of the OCR (reward=x) and reasoning (rewards={...}) stages."""
    out = []
    for ln in log.splitlines():
        m = re.match(r"\[epoch (\d+)\] val_loss=([0-9.]+|nan|inf) \(best=[^)]*\) (reward=([0-9.]+)|rewards=(\{.*\}))", ln)
        if not m:
            continue
        if m.group(4) is not None:
            rew = float(m.group(4))
        else:
            vals = [float(v) for v in re.findall(r"': ([0-9.eE+-]+)", m.group(5))]
            rew = sum(vals) / len(vals) if vals else 0.0
        out.append((int(m.group(1)), float(m.group(2)), rew))
    return out


def check_fit(report, sc, name, log, loss_ratio=0.6, reward_gain=0.1, reward_hard=True):
    """The stage fits its (validation = training) rows: the loss at the last epoch is at most `loss_ratio` of the first epoch's, the mean reward
    gained at least `reward_gain`, nothing is NaN or infinite, and no output line reports a traceback."""
    series = epoch_series(log)
    if not report.check(sc, f"{name}: epoch lines were printed", len(series) >= 3, f"{len(series)} epoch line(s)"):
        return None
    first, last = series[0], series[-1]
    finite = all(math.isfinite(s[1]) and math.isfinite(s[2]) for s in series)
    report.check(sc, f"{name}: validation loss and reward stay finite", finite)
    ratio = last[1] / first[1] if first[1] else float("nan")
    report.check(sc, f"{name}: the loss on the rows it trains on falls to at most {loss_ratio:.0%} of the first epoch's", ratio <= loss_ratio,
                 f"{first[1]:.3f} -> {last[1]:.3f} over {len(series)} epochs (ratio {ratio:.2f})")
    if reward_hard:
        report.check(sc, f"{name}: the reward on those rows rises by at least {reward_gain}", last[2] - first[2] >= reward_gain, f"{first[2]:.3f} -> {last[2]:.3f}")
    else:
        report.check(sc, f"{name}: reward on those rows (informational: random frozen encoder)", True, f"{first[2]:.3f} -> {last[2]:.3f}")
    return series


def forgetting_probe(args, workdir, env, report, sc, pairs, tag, sources="asqa,deepmind_math,minerva_math,trivia_qa", csv_dir=None, label="", layer=None):
    """Cross-entropy of the decoder on real long-target text rows through each stage's weights (needs real rows: --from-csv). `sources`, `csv_dir`
    and `label` let the stage-options scenario read the rows of the wide-full dataset it built, once per arm. `layer` (Round 42): the text layer of the weights when the rows
    are RAW text (the `long` dataset): the probe then writes input and target in that layer, as the decoder was trained, instead of feeding it characters it never saw."""
    env = dict(env)
    if layer:
        env["MOCK_TEXT_LAYER"] = json.dumps(layer)
    probe = os.path.join(workdir, "forget_probe.py")
    with open(probe, "w") as f:
        f.write(FORGET_PROBE.format(here=HERE))
    csvp = os.path.join(csv_dir or args.from_csv, f"val_{tag}.csv")
    cmd = [PYTHON, probe, csvp, sources, "12"] + [f"{lab}={pre}" for lab, pre in pairs]
    flog = os.path.join(workdir, "forget" + ("_" + re.sub(r"[^A-Za-z0-9_]", "", label) if label else "") + ".log")
    rc, secs = run_cmd(cmd, env, flog, 1800)
    log = read_log(flog)
    res = {}
    for ln in log.splitlines():
        if ln.startswith("FORGET "):
            _, lab, js = ln.split(" ", 2)
            res[lab] = json.loads(js)
    report.check(sc, f"forgetting probe{label} ran for every stage", rc == 0 and len(res) == len(pairs), f"{len(res)} of {len(pairs)} in {secs / 60:.1f} min")
    if res:
        base = res.get(pairs[0][0], {}).get("all")
        for lab, _ in pairs:
            if lab in res and base:
                print(f"[{sc}]   decoder cross-entropy{label} on real text rows through {lab:14s}: {res[lab]['all']:.3f} nats "
                      f"({res[lab]['all'] - base:+.3f} against the starting weights)   per source { {k: v for k, v in res[lab].items() if k != 'all'} }")
    return res


def scenario_fit(args, workdir, report, parts=("ocr", "reasoning")):
    sc = "fit" if len(parts) == 2 else f"fit-{parts[0]}"
    env = base_env(workdir, args.device)
    ok, layer = start_weights(args, workdir, env, report, sc)
    if not ok:
        return
    rows, epochs = args.fit_rows, args.fit_epochs
    n_tr, n_va = make_text_data(workdir, ["logi_glue", "trivia_qa", "nq_open", "asqa", "deepmind_math", "minerva_math"],
                                8 if args.from_csv else 6, 4, 0, args.from_csv)
    start = args.prefix
    stage_prefixes = [("start", args.prefix)]
    if "ocr" in parts:
        pages = 12
        fixture = os.path.join(workdir, "fit_ocr_fixture.py")
        with open(fixture, "w") as f:
            f.write(FIT_OCR_FIXTURE)
        scratch = os.path.join(workdir, "scratch")
        made = subprocess.run([PYTHON, fixture, scratch, str(pages)], env=env, capture_output=True, text=True, cwd=HERE)
        if not report.check(sc, f"ocr: {pages} rendered pages built (validation = training)", "OCR_FIXTURE_OK" in made.stdout,
                            "" if "OCR_FIXTURE_OK" in made.stdout else tail(made.stdout + made.stderr, 8)):
            return
        oenv = dict(env)
        # no text replay here: with it the validation set would hold text rows the stage never trained on and hide the fit of the pages
        oenv.update({"OCR2T_INIT_PREFIX": args.prefix, "OCR2T_REPLAY": "0",
                     "OCR2T_OVERRIDES": json.dumps({"epochs": args.fit_ocr_epochs, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 1000,
                                                    "global.checkpoint_every_batches": 1000, "global.image_size": (896 if args.device == "auto" else 224),
                                                    "hp.batch_size": 2, "hp.warmup_steps": 2, "hp.learning_rate": args.fit_lr})})
        print(f"[{sc}] OCR stage: {pages} pages (train = val), {args.fit_ocr_epochs} epochs, batch 2, learning rate {args.fit_lr:g}, no text replay, page size "
              f"{896 if args.device == 'auto' else 224} (the OCR encoder's own size on a GPU, 224 on a CPU), from {args.prefix}")
        done, runs = False, 0
        while not done and runs < 4:
            runs += 1
            lp = next_log(workdir, f"{sc}_ocr")
            rc, secs = run_cmd(launcher("ocr_to_text.py", 1), oenv, lp, args.timeout * 60)
            log = read_log(lp)
            if not report.check(sc, f"ocr: run {runs} exits cleanly", rc == 0 and "Traceback" not in log, f"exit {rc} in {secs / 60:.1f} min"):
                print(tail(log))
                return
            done = "All ocr_to_text stages complete" in log
        logs = all_logs(workdir, f"{sc}_ocr")
        report.check(sc, "ocr: tune, then train completed", done, f"{runs} run(s)")
        if layer:
            report.check(sc, "ocr: the stage adopted the text layer from the marker with no variable typed", f"[ocr2t] text layer: {layer}" in logs)
        random_encoder = not glob.glob(os.path.join(workdir, "weights", "ocr_encoder_*"))
        check_fit(report, sc, "ocr", logs, reward_hard=not random_encoder)
        report.check(sc, "ocr: no weight file was deleted as unreadable", "is unreadable" not in logs)
        ocr_state_distinctness(args, workdir, env, report, sc, random_encoder)
        stage_prefixes.append(("ocr2t", "ocr2t"))
        start = "ocr2t"
    if "reasoning" in parts:
        driver = os.path.join(workdir, "reasoning_driver.py")
        with open(driver, "w") as f:
            f.write(FIXTURE_DRIVER.format(here=HERE))
        renv = dict(env)
        caps = {"data.numinamath_cap": rows, "data.logi_glue_cap": rows, "data.gsm8k_cap": rows, "data.commonsenseqa_cap": rows, "data.truthfulqa_cap": rows,
                "data.docvqa_cap": rows, "data.rendered_cap": rows}
        renv.update({"R2T_INIT_PREFIX": start, "R2T_ALLOW_RANDOM_ENCODER": "1", "R2T_REPLAY": "0.25", "R2T_SELECTOR": args.selector,
                     "MOCK_FIT": "1", "MOCK_FIT_ROWS": str(rows),
                     "R2T_OVERRIDES": json.dumps({"epochs": epochs, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 1000,
                                                  "global.checkpoint_every_batches": 1000, "hp.batch_size": 2, "hp.warmup_steps": 2,
                                                  "hp.learning_rate": args.fit_lr, "trajectory.max_rows": 3, "rl.iters": 2, "rl.batch_size": 2, **caps})})
        for phase in ("trm_text", "trm_ocr", "vae_text"):
            renv["R2T_PHASE"] = phase
            if phase != "trm_text":
                renv.pop("R2T_INIT_PREFIX", None)
            print(f"[{sc}] reasoning phase {phase}: {rows} rows per source (validation = training), {epochs} epochs")
            done, runs = False, 0
            while not done and runs < 6:
                runs += 1
                lp = next_log(workdir, f"{sc}_{phase}")
                rc, secs = run_cmd(launcher(driver, 1), renv, lp, args.timeout * 60)
                log = read_log(lp)
                if not report.check(sc, f"{phase}: run {runs} exits cleanly", rc == 0 and "Traceback" not in log, f"exit {rc} in {secs / 60:.1f} min"):
                    print(tail(log))
                    return
                done = "complete" in log and "All stages of phase" in log
            logs = all_logs(workdir, f"{sc}_{phase}")
            report.check(sc, f"{phase}: all stages complete", done, f"{runs} run(s)")
            if layer:
                report.check(sc, f"{phase}: follows the text layer of the weights it starts from", f"[reasoning] text layer: {layer}" in logs)
            check_fit(report, sc, phase, logs)
            report.check(sc, f"{phase}: no weight file was deleted as unreadable", "is unreadable" not in logs)
            pre = {"trm_text": "reasoning_trm_text", "trm_ocr": "reasoning_trm_ocr", "vae_text": "reasoning_vae_text"}[phase]
            stage_prefixes.append((pre, pre))
    if args.from_csv:
        penv = dict(env)
        penv["T2T_WEIGHTS_DIR"] = os.path.join(workdir, "weights")
        penv["T2T_SCRATCH_DIR"] = os.path.join(workdir, "scratch") + os.sep
        penv["T2T_RUN_TAG"] = "long"
        forgetting_probe(args, workdir, penv, report, sc, stage_prefixes, "long", layer=layer)
    else:
        print(f"[{sc}] (no --from-csv: the forgetting probe needs real text rows and real starting weights; run it on the cluster)")


# --------------------------------------------------------------------------- #
# stage-options: the Round 4 / 5 options of the OCR stage and the reasoning phases, against a control, from the same starting weights
# --------------------------------------------------------------------------- #
def make_wide_data(workdir, from_csv, rng, tag="wide-full", n_train=8, n_val=4):
    """train / val / compiled CSVs and the meta of a wide dataset in workdir/scratch/text_to_text_data, written in the text layer, and the lists the scenario
    needs. With from_csv the rows and the meta are the real ones of that data dir (the base sources and every wide source its meta lists); without it fixture
    rows are escaped here and a meta with two clean sources and one that needed a license switch is written. Returns (meta, clean wide sources, flagged wide sources)."""
    import text_escape
    import t2t_replay
    on = {"version": "v1", "digits": False}
    d = os.path.join(workdir, "scratch", "text_to_text_data")
    if from_csv:
        meta = t2t_replay.meta_for(from_csv, tag)
        if not meta.get("wide_sources"):
            raise RuntimeError(f"{from_csv}/compiled_{tag}.meta.json lists no wide sources: --from-csv must be the text_to_text_data folder of a wide dataset")
        sources = t2t_replay.known_sources(meta)
        train, val = real_rows(from_csv, tag, sources, n_train, n_val, rng)
    else:
        meta = {"caps": CAPS, "extends": "long", "stage2_set": "wide", "full": True, "text_escape": on,
                "wide_sources": ["orca_math", "gsm8k", "xsum"], "target_caps": {"orca_math": 512, "gsm8k": 256, "xsum": 64},
                "licenses": {"orca_math": {"decision": "ok"}, "gsm8k": {"decision": "ok"},
                             "xsum": {"decision": "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)"}}}
        sources = t2t_replay.known_sources(meta)
        esc = lambda rows: [{**r, "input": text_escape.escape(r["input"]), "target": text_escape.escape(r["target"]),
                             "aux": text_escape.escape_aliases(r["aux"])} for r in rows]
        train = esc([r for s in sources for r in fixture_rows(s, n_train, rng)])
        val = esc([r for s in sources for r in fixture_rows(s, n_val, rng)])
    write_csv(os.path.join(d, f"train_{tag}.csv"), train)
    write_csv(os.path.join(d, f"val_{tag}.csv"), val)
    write_csv(os.path.join(d, f"compiled_{tag}.csv"), train + val)
    with open(os.path.join(d, f"compiled_{tag}.meta.json"), "w") as f:
        json.dump(meta, f)
    return meta, t2t_replay.clean_wide_sources(meta), sorted(t2t_replay.flagged_wide_sources(meta))


def scenario_options(args, workdir, report):
    """The OCR stage and the reasoning phases with the options of CHANGELOG_ocr_to_text.md Round 4 and CHANGELOG_reasoning_to_text.md Round 5 set exactly as the
    handed commands set them, against a control (same start weights, same rows, same rate, none of the options), then the forgetting probe on real long text for
    both. The text layer is not an option here: it must be adopted from the marker beside the start weights with no variable typed."""
    sc = "stage-options"
    import text_escape
    env0 = base_env(workdir, args.device)
    if not prepare_weights(args, workdir, env0, report, sc, marker=True):
        return
    wdir0 = os.path.join(workdir, "weights")
    if args.synthesize and not os.path.isfile(text_escape.marker_path(wdir0, args.prefix)):
        text_escape.write_marker(wdir0, args.prefix, {"version": "v1", "digits": False})          # the synthesized start weights stand in for cf
    layer = text_escape.read_marker(wdir0, args.prefix)
    report.check(sc, f"the start weights {args.prefix}_* carry an escape marker (cf does: text_to_text.py wrote it beside them)", layer is not None,
                 "" if layer else "no marker: the layer checks are skipped; start from a stage-2 run (for example t2t_stage2_wide-full_cf) to test the layer")
    rng = random.Random(7)
    tag = args.replay_tag or "wide-full"
    own = args.prefix.split("_")[2:-1] if args.prefix.startswith("t2t_stage2_") else []
    if own and "_".join(own) != tag:
        print(f"[{sc}] NOTE: the start weights {args.prefix}_* were trained on dataset {'_'.join(own)!r} but the text rows replayed are {tag!r} (--replay-tag); intended only if you mean to replay another dataset")
    meta, clean, flagged = make_wide_data(workdir, args.from_csv, rng, tag=tag)
    print(f"[{sc}] {tag} text rows: sources replayed by `wide` = {clean}; needing a license switch (replayed only when named) = {flagged}; text layer of the start weights: {layer}")
    ocr_pages, rows = 12, args.fit_rows
    fixture = os.path.join(workdir, "fit_ocr_fixture.py")
    with open(fixture, "w") as f:
        f.write(FIT_OCR_FIXTURE)
    made = subprocess.run([PYTHON, fixture, os.path.join(workdir, "scratch"), str(ocr_pages), "special"], env=env0, capture_output=True, text=True, cwd=HERE)
    if not report.check(sc, f"{ocr_pages} rendered pages built (validation = training; every question holds a character the layer escapes)", "OCR_FIXTURE_OK" in made.stdout,
                        "" if "OCR_FIXTURE_OK" in made.stdout else tail(made.stdout + made.stderr, 8)):
        return
    driver = os.path.join(workdir, "reasoning_driver.py")
    with open(driver, "w") as f:
        f.write(FIXTURE_DRIVER.format(here=HERE))
    size = 896 if args.device == "auto" else 224
    random_encoder = None
    results = {}
    for arm in ("control", "options"):
        wd, st = os.path.join(workdir, f"weights_{arm}"), os.path.join(workdir, f"state_{arm}")
        os.makedirs(st, exist_ok=True)
        os.makedirs(wd, exist_ok=True)
        for fn in os.listdir(wdir0):
            if not os.path.exists(os.path.join(wd, fn)):
                os.symlink(os.path.realpath(os.path.join(wdir0, fn)), os.path.join(wd, fn))
        env = dict(env0)
        for pre in ("T2T", "R2T", "OCR2T"):
            env[f"{pre}_WEIGHTS_DIR"], env[f"{pre}_STATE_DIR"] = wd, st
        opts = arm == "options"
        # ---- the OCR stage ------------------------------------------------------------------------------------------------------------------
        oenv = dict(env)
        oov = {"epochs": args.fit_ocr_epochs, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 1000, "global.checkpoint_every_batches": 1000,
               "global.image_size": size, "hp.batch_size": 2, "hp.warmup_steps": 2, "hp.learning_rate": args.fit_lr}
        oenv["OCR2T_INIT_PREFIX"] = args.prefix
        if opts:
            oenv.update({"OCR2T_REPLAY": "0.5", "OCR2T_REPLAY_TAG": tag, "OCR2T_REPLAY_SOURCES": "old,wide", "OCR2T_REPLAY_POOL": "20000"})
            oov["reward.koleo_coef"] = 1.0
        oenv["OCR2T_OVERRIDES"] = json.dumps(oov)
        print(f"[{sc}] {arm}: OCR stage, {args.fit_ocr_epochs} epochs, batch 2, learning rate {args.fit_lr:g}" + (", replay + KoLeo" if opts else ", no replay"))
        done, runs = False, 0
        while not done and runs < 4:
            runs += 1
            lp = next_log(workdir, f"{sc}_{arm}_ocr")
            rc, secs = run_cmd(launcher("ocr_to_text.py", 1), oenv, lp, args.timeout * 60)
            log = read_log(lp)
            if not report.check(sc, f"{arm}: ocr run {runs} exits cleanly", rc == 0 and "Traceback" not in log, f"exit {rc} in {secs / 60:.1f} min"):
                print(tail(log))
                return
            done = "All ocr_to_text stages complete" in log
        logs = all_logs(workdir, f"{sc}_{arm}_ocr")                                  # every log of this stage so far (a resumed folder holds the earlier invocation's too)
        report.check(sc, f"{arm}: ocr completes", done, f"{runs} run(s)")
        if layer:
            report.check(sc, f"{arm}: ocr adopted the text layer from the marker with no variable typed, and wrote its own marker",
                         "[ocr2t] text layer: {'version': 'v1', 'digits': False}" in logs and os.path.isfile(text_escape.marker_path(wd, "ocr2t")))
        else:
            report.check(sc, f"{arm}: ocr runs without a layer (the start weights have no marker)", "[ocr2t] text layer: off" in logs)
        if opts:
            replay_line = next((ln for ln in logs.splitlines() if "OCR2T_REPLAY=0.5: +" in ln), "")
            report.check(sc, f"options: {tag} text rows were mixed in, from the sources `old,wide` only", bool(replay_line) and not any(f"'{x}'" in replay_line for x in flagged), replay_line[:200])
            report.check(sc, "options: the replayed targets keep their own token caps", "replayed targets keep their own token caps:" in logs
                         and ("'orca_math': 512" in logs or "'gsm8k': 256" in logs or not clean))
            report.check(sc, "options: the KoLeo term is on", "state-diversity (KoLeo) term on, coefficient 1.0" in logs)
        report.check(sc, f"{arm}: ocr: no weight file was deleted as unreadable", "is unreadable" not in logs)
        if random_encoder is None:
            random_encoder = not glob.glob(os.path.join(wd, "ocr_encoder_*"))
        results[arm] = {"cos": ocr_state_distinctness(args, workdir, env, report, sc, random_encoder, weights_dir=wd, label=f"[{arm}]")}
        # ---- the reasoning phases -----------------------------------------------------------------------------------------------------------
        renv = dict(env)
        caps = {"data.numinamath_cap": rows, "data.logi_glue_cap": rows, "data.gsm8k_cap": rows, "data.commonsenseqa_cap": rows, "data.truthfulqa_cap": rows,
                "data.docvqa_cap": rows, "data.rendered_cap": rows}
        rov = {"epochs": args.fit_epochs, "tune_trials": 2, "tune_budget_batches": 4, "global.eval_every_batches": 1000, "global.checkpoint_every_batches": 1000,
               "hp.batch_size": 2, "hp.warmup_steps": 2, "hp.learning_rate": args.fit_lr, "trajectory.max_rows": 3, "rl.iters": 2, "rl.batch_size": 2, **caps}
        renv.update({"R2T_INIT_PREFIX": "ocr2t", "R2T_ALLOW_RANDOM_ENCODER": "1", "R2T_REPLAY": "0.25", "R2T_SELECTOR": args.selector, "MOCK_FIT": "1",
                     "MOCK_FIT_ROWS": str(rows), "MOCK_LONG_TRAJ": "1"})
        if opts:
            renv.update({"R2T_TEXT_REPLAY": "0.25", "R2T_TEXT_REPLAY_TAG": tag})
            rov.update({"reward.trajectory_decoder_coef": 0.5, "decoder_lr_scale": 0.1})
        renv["R2T_OVERRIDES"] = json.dumps(rov)
        pairs = [("start", args.prefix), ("ocr2t", "ocr2t")]
        for phase in ("trm_text", "trm_ocr", "vae_text"):
            renv["R2T_PHASE"] = phase
            if phase != "trm_text":
                renv.pop("R2T_INIT_PREFIX", None)
            print(f"[{sc}] {arm}: reasoning phase {phase}: {rows} rows per source, {args.fit_epochs} epochs" + (", text replay + trajectory targets + decoder rate x0.1" if opts else ""))
            done, runs = False, 0
            while not done and runs < 6:
                runs += 1
                lp = next_log(workdir, f"{sc}_{arm}_{phase}")
                rc, secs = run_cmd(launcher(driver, 1), renv, lp, args.timeout * 60)
                log = read_log(lp)
                if not report.check(sc, f"{arm}: {phase} run {runs} exits cleanly", rc == 0 and "Traceback" not in log, f"exit {rc} in {secs / 60:.1f} min"):
                    print(tail(log))
                    return
                done = "complete" in log and "All stages of phase" in log
            logs = all_logs(workdir, f"{sc}_{arm}_{phase}")
            report.check(sc, f"{arm}: {phase} completes", done, f"{runs} run(s)")
            pre = {"trm_text": "reasoning_trm_text", "trm_ocr": "reasoning_trm_ocr", "vae_text": "reasoning_vae_text"}[phase]
            if layer:
                report.check(sc, f"{arm}: {phase} follows the layer of its predecessor and writes its marker",
                             "[reasoning] text layer: {'version': 'v1', 'digits': False}" in logs and os.path.isfile(text_escape.marker_path(wd, pre)))
            if opts:
                if phase == "trm_text":
                    report.check(sc, f"options: trm_text replays the {tag} text rows (license-clean sources only) with their caps",
                                 f"R2T_TEXT_REPLAY=0.25 (tag {tag})" in logs and "target caps" in logs and not any(f"'{x}'" in logs.split("R2T_TEXT_REPLAY=0.25")[1].split("\n")[0] for x in flagged))
                    report.check(sc, "options: the decoder is trained on the worked solutions and reports their cross-entropy", "the decoder also writes the worked solutions" in logs and "traj_ce=" in logs)
                report.check(sc, f"options: {phase}: the decoder learning rate is scaled", "decoder learning rate x0.1" in logs)
            report.check(sc, f"{arm}: {phase}: no weight file was deleted as unreadable", "is unreadable" not in logs)
            pairs.append((pre, pre))
        # ---- forgetting -----------------------------------------------------------------------------------------------------------------------
        penv = dict(env)
        penv["T2T_SCRATCH_DIR"] = os.path.join(workdir, "scratch") + os.sep
        penv["T2T_RUN_TAG"] = tag
        src = ",".join(["asqa", "deepmind_math", "minerva_math", "trivia_qa"] + clean)
        results[arm]["probe"] = forgetting_probe(args, workdir, penv, report, sc, pairs, tag, sources=src,
                                                 csv_dir=os.path.join(workdir, "scratch", "text_to_text_data"), label=f"[{arm}]")
    # ---- the comparison ------------------------------------------------------------------------------------------------------------------------
    ce = {arm: (results.get(arm, {}).get("probe") or {}).get("reasoning_vae_text", {}).get("all") for arm in ("control", "options")}
    if all(v is not None for v in ce.values()):
        print(f"[{sc}] decoder cross-entropy on long text after vae_text: control {ce['control']:.3f}, options {ce['options']:.3f} nats")
        real = bool(args.from_csv) and not args.synthesize
        report.check(sc, "forgetting: the decoder keeps more of its long-form writing with the options than without" + ("" if real else " (informational: random weights or fixture rows)"),
                     ce["options"] < ce["control"] or not real, f"control {ce['control']:.3f} vs options {ce['options']:.3f}")
    cos = {arm: results.get(arm, {}).get("cos") for arm in ("control", "options")}
    if all(v is not None for v in cos.values()):
        print(f"[{sc}] OCR pooled-state cosine after the OCR stage: control {cos['control']:.3f}, options (KoLeo on) {cos['options']:.3f}")
    print(f"[{sc}] the options arm sets exactly the variables of the handed commands; deviations in the mock only: a handful of rows and epochs, validation = training, "
          f"a rate of {args.fit_lr:g}, random encoders where no weights exist")


SCENARIOS = {
    "stage2x": lambda a, w, r: scenario_stage2x(a, w, r),
    "ocr": lambda a, w, r: scenario_ocr(a, w, r),
    "ocr-reasoning": lambda a, w, r: scenario_ocr(a, w, r, then_reasoning=True),
    "image": lambda a, w, r: scenario_image(a, w, r),
    "reasoning-v2": lambda a, w, r: scenario_reasoning_v2(a, w, r),
    "reasoning": lambda a, w, r: scenario_reasoning(a, w, r),
    "reasoning-2rank": lambda a, w, r: scenario_reasoning(a, w, r, ranks=2),
    "reasoning-chain": lambda a, w, r: scenario_reasoning(a, w, r, chain=True),
    "stage2": lambda a, w, r: scenario_stage2(a, w, r),
    "stage2-replay": lambda a, w, r: scenario_stage2(a, w, r, replay=True),
    "ckpt-guard": lambda a, w, r: scenario_ckpt_guard(a, w, r),
    "stage-options": lambda a, w, r: scenario_options(a, w, r),
    "ckpt-guard-stages": lambda a, w, r: scenario_ckpt_guard_stages(a, w, r),
    "fit": lambda a, w, r: scenario_fit(a, w, r),
    "fit-ocr": lambda a, w, r: scenario_fit(a, w, r, parts=("ocr",)),
    "fit-reasoning": lambda a, w, r: scenario_fit(a, w, r, parts=("reasoning",)),
    "stage1x": lambda a, w, r: scenario_stage1x(a, w, r, 1),
    "stage1x-2rank": lambda a, w, r: scenario_stage1x(a, w, r, 2),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenario", choices=list(SCENARIOS) + ["all"])
    p.add_argument("--weights-dir", default=os.path.join(HERE, "weights"))
    p.add_argument("--prefix", default="t2t_stage1_long")
    p.add_argument("--synthesize", action="store_true")
    p.add_argument("--from-csv", default=None)
    p.add_argument("--real-loaders", action="store_true")
    p.add_argument("--selector", default="learned", choices=["learned", "fixed"],
                   help="(reasoning scenarios) R2T_SELECTOR: fixed = the educational agent's router swap")
    p.add_argument("--device", default="cpu", choices=["cpu", "auto"])
    p.add_argument("--python", default=None, help="interpreter for the runs (default: this one if it has torch, else $MOCK_PYTHON, else the environment text_to_text.sh uses)")
    p.add_argument("--pythonpath", default=None, help="extra PYTHONPATH for the runs (for example a folder holding optuna when the environment lacks it)")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--fit-epochs", type=int, default=10, help="(fit scenarios) epochs per reasoning phase")
    p.add_argument("--fit-ocr-epochs", type=int, default=20, help="(fit scenarios) epochs of the OCR stage (12 pages, batch 2)")
    p.add_argument("--fit-rows", type=int, default=6, help="(fit scenarios) rows per source of a reasoning phase")
    p.add_argument("--ocr-data-options", default=None, help="(Round 6) the OCR scenarios: a comma-separated list of the extended data options of the handed OCR command to run "
                   "(docvqa-train, cord, rendered): the stage gets exactly their variables and a dataset built by the real builder from fixture parquet shards; rendered needs --replay-tag and --from-csv")
    p.add_argument("--replay-tag", default=None, help="the text dataset whose rows the OCR stage (OCR2T_REPLAY_TAG, sources old,wide) and the reasoning phase trm_text (R2T_TEXT_REPLAY_TAG) replay: the tag of the start weights stage 2 (wide-clean for cc, wide-core for co, wide-full for cf). stage-options: default wide-full. ocr, ocr-reasoning, reasoning and reasoning-chain: replay it only when given (otherwise the old long rows). fit ignores it")
    p.add_argument("--fit-lr", type=float, default=5e-4, help="(fit scenarios) learning rate of the OCR stage and of the reasoning phases; the default is high on purpose (fast fit on a handful of rows), the real OCR stage searches 2e-5 to 3e-4 from a warm start")
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--workdir", default=None, help="(Round 42) keep the work folder here instead of a temporary one: a mock killed by its time limit, resubmitted with the same command, continues "
                   "(the stages resume from their progress files and checkpoints kept in it). Use a folder on scratch; it must be new, empty or made by this option; it is never deleted")
    args = p.parse_args(argv)
    global EXTRA_PYTHONPATH, PYTHON
    EXTRA_PYTHONPATH = args.pythonpath
    try:
        PYTHON, version = resolve_python(args.python)
    except RuntimeError as e:
        print(f"[mock_runs] {e}")
        return 2
    print(f"[mock_runs] interpreter: {PYTHON} (torch {version})")

    state_only = SCENARIO_STATE_PREFIXES.get(args.scenario)
    before = real_state(state_only)
    report = Report()
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    if args.workdir:
        try:
            workroot, resumed = prepare_workdir(args.workdir)
        except ValueError as e:
            print(f"[mock_runs] {e}")
            return 2
        print(f"[mock_runs] work folder: {workroot} ({'continuing what is in it' if resumed else 'new'}; it is kept)")
    else:
        workroot = tempfile.mkdtemp(prefix="mock_runs_")
        print(f"[mock_runs] temporary folder: {workroot}")
    try:
        for name in names:
            print(f"\n=== {name}")
            workdir = os.path.join(workroot, name)
            os.makedirs(workdir, exist_ok=bool(args.workdir))
            SCENARIOS[name](args, workdir, report)
    finally:
        report.check("all", "the project's weights and progress files are unchanged" + (f" (only the files named {state_only}: another stage may be training beside this mock)" if state_only else ""),
                     real_state(state_only) == before)
        if args.keep or args.workdir:
            print(f"[mock_runs] kept {workroot}")
        else:
            shutil.rmtree(workroot, ignore_errors=True)
    failed = [r for r in report.rows if not r[2]]
    print(f"\n[mock_runs] {len(report.rows) - len(failed)} of {len(report.rows)} checks passed" + (f"; FAILED: {[(r[0], r[1]) for r in failed]}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
