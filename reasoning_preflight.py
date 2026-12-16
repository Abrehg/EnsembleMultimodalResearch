"""
Pre-flight check of a reasoning phase (CHANGELOG_reasoning_to_text.md Round 10): everything the phase needs to exist, checked in seconds on a login node, before a 48-hour job
waits in the queue to fail on the first minute. Standard library only (no torch, no datasets). Reads nothing large and writes nothing.

    python reasoning_preflight.py --phase trm_text                  # arm A, stage tune or train
    python reasoning_preflight.py --phase trm_text --stage train    # also needs the tuned hyper-parameters
    python reasoning_preflight.py --phase trmvae_text --stage train # arm B: the same tuned hyper-parameters, the same data
    python reasoning_preflight.py --phase dec_text --stage train    # the decoder-only control: the same again, the reasoning module off
    python reasoning_preflight.py --phase trm2_text --stage train   # the depth-trained arm (Round 12): the same again, fixed-depth recursion with deep supervision
    python reasoning_preflight.py --phase trm3_text --stage train   # the context arm (Round 15): trm2 plus the question's tokens as context of the block (trm3p_text: one step)
    python reasoning_preflight.py --phase ocr_reason --arch trm     # later phases: the predecessor's weights and the OCR gates

The environment is the one the phase will run with (R2T_INIT_PREFIX, R2T_SCRATCH_DIR, R2T_WEIGHTS_DIR, R2T_STATE_DIR, R2T_TEXT_REPLAY_TAG, ...). Exit 0 only when every
check passes; each line says what was looked at.
"""
import argparse
import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("R2T_SCRATCH_DIR") or os.path.join(os.environ.get("CLUSTER_SCRATCH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "scratch"), "")
WEIGHTS = os.environ.get("R2T_WEIGHTS_DIR", os.path.join(ROOT, "weights"))
STATE = os.environ.get("R2T_STATE_DIR", ROOT)
DATA_V2 = os.path.join(SCRATCH, "reasoning_to_text_data", "v2")
TEXT_SOURCES = ["numinamath", "gsm8k", "commonsenseqa", "logi_glue", "truthfulqa", "metamath", "openmath2", "ruletaker", "strategyqa", "drop", "qasc", "finqa"]
EXTRA_SOURCES = ["aqua_rat", "mathinstruct", "hendrycks_math", "hotpot_qa", "tat_qa"]
ARCH_PHASE = {"trm": "trm_text", "trmvae": "trmvae_text", "cot": "cot_text"}
FORMAT_VERSION = 2
RESULTS = []


def check(ok, what, detail=""):
    RESULTS.append((bool(ok), what, detail))
    print(("[ ok ] " if ok else "[FAIL] ") + what + (f"  -- {detail}" if detail else ""), flush=True)
    return ok


def latest_or_best(prefix, comp):
    for tag in ("best", "latest"):
        hits = sorted(glob.glob(os.path.join(WEIGHTS, f"{prefix}_{comp}_{tag}_epoch_*_complete_*.pt")))
        if hits:
            return hits[-1]
    return None


def check_start_weights(prefix, what):
    ok_all = True
    for comp in ("combine", "router", "expert_registry", "text_output"):
        p = latest_or_best(prefix, comp)
        ok_all &= check(p is not None, f"{what}: {prefix}_{comp}", os.path.basename(p) if p else f"no file {prefix}_{comp}_best|latest_epoch_*_complete_*.pt in {WEIGHTS}")
    marker = os.path.join(WEIGHTS, f"{prefix}_text_escape.json")
    check(os.path.isfile(marker), f"{what}: the escape-layer marker {os.path.basename(marker)}", "the phase follows the character space of its start weights" if os.path.isfile(marker) else "missing (a start without it would use the wrong character space)")
    return ok_all


def check_text_data(tiers_extra):
    names = TEXT_SOURCES + (EXTRA_SOURCES if tiers_extra else [])
    missing, stale = [], []
    for n in names:
        marker = os.path.join(DATA_V2, "text", n, "DONE.json")
        if not os.path.isfile(marker):
            missing.append(n)
            continue
        try:
            with open(marker) as f:
                rec = json.load(f)
            if rec.get("format") != FORMAT_VERSION and rec.get("record", {}).get("format") != FORMAT_VERSION:
                stale.append(n)
        except (OSError, ValueError):
            stale.append(n)
    check(not missing and not stale, f"the v2 text data ({len(names)} sources) is built at format {FORMAT_VERSION}", f"missing {missing} stale {stale}" if (missing or stale) else DATA_V2 + "/text")


RL_TEXT_SOURCES = ["deepscaler", "openr1", "eurus", "bigmath"]


def check_rl_data():
    """The text-only RL phase's own sets (r2t_data rl_text) must be built: they are downloaded from the Hub (Big-Math is gated: accept its terms with the account whose token the job uses)."""
    missing, stale = [], []
    for n in RL_TEXT_SOURCES:
        marker = os.path.join(DATA_V2, "rl_text", n, "DONE.json")
        if not os.path.isfile(marker):
            missing.append(n)
            continue
        try:
            with open(marker) as f:
                rec = json.load(f)
            if rec.get("format") != FORMAT_VERSION and rec.get("record", {}).get("format") != FORMAT_VERSION:
                stale.append(n)
        except (OSError, ValueError):
            stale.append(n)
    check(not missing and not stale, f"the RL text data ({len(RL_TEXT_SOURCES)} sources) is built at format {FORMAT_VERSION}",
          f"missing {missing} stale {stale}: R2T_MIX=v3 R2T_PHASE=rl_text sbatch reasoning_prepare_data.sh" if (missing or stale) else DATA_V2 + "/rl_text")


def check_replay_data(tag):
    csv = os.path.join(SCRATCH, "text_to_text_data", f"compiled_{tag}.csv")
    check(os.path.isfile(csv) or bool(glob.glob(os.path.join(SCRATCH, "text_to_text_data", f"*{tag}*"))), f"the text replay data of tag '{tag}' exists", csv)


def check_tuned_hp():
    path = os.path.join(STATE, "studies", "reasoning_to_text", "reasoning_to_text_best_hparams.json")
    ok = os.path.isfile(path)
    check(ok, "the tuned hyper-parameters exist (the text arms and the control must train with the same ones)", path if ok else f"missing {path}: run the tune stage of trm_text first")
    if ok:
        with open(path) as f:
            print("       " + json.dumps(json.load(f), sort_keys=True))


def check_disk(min_gb):
    for label, path in (("weights", WEIGHTS), ("scratch", SCRATCH)):
        try:
            free = shutil.disk_usage(path).free / 1e9
            if free <= 0:                                   # a network mount that reports nothing (the Mac's sshfs): the job's own 12 GB write test is the real check
                check(True, f"free space for {label} ({path})", "the file system reports no free-space figure here; the launcher writes and deletes 12 GB before training")
            else:
                check(free >= min_gb, f"free space for {label} ({path})", f"{free:.0f} GB free, need about {min_gb} GB (df reports the file system, not your quota)")
        except OSError as e:
            check(False, f"free space for {label}", str(e))


def check_progress(phase):
    path = os.path.join(STATE, f"reasoning_to_text_progress_{phase}_v2.json")
    done = []
    if os.path.isfile(path):
        with open(path) as f:
            done = json.load(f).get("completed", [])
    print(f"       progress file {os.path.basename(path)}: completed {done}")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["trm_text", "trmvae_text", "dec_text", "trm2_text", "trm3_text", "trm3p_text", "cot_text", "ocr_reason", "rl_text"])
    ap.add_argument("--stage", default=None, choices=["tune", "train"], help="default: the phase's next unfinished stage")
    ap.add_argument("--arch", default=os.environ.get("R2T_ARCH"), choices=[None, "trm", "trmvae", "cot"])
    a = ap.parse_args()

    print(f"[preflight] phase {a.phase} | weights {WEIGHTS} | scratch {SCRATCH} | state {STATE}")
    stages = {"trm_text": ["tune", "train"]}.get(a.phase, ["train"])
    done = check_progress(a.phase)
    stage = a.stage or next((s for s in stages if s not in done), None)
    if stage is None:
        print(f"       phase {a.phase} has finished all its stages")
        return 0
    print(f"       stage to run: {stage}")

    if a.phase in ("trm_text", "trmvae_text", "dec_text", "trm2_text", "trm3_text", "trm3p_text", "cot_text"):
        init = os.environ.get("R2T_INIT_PREFIX")
        check(bool(init), "R2T_INIT_PREFIX names the start weights (the arms and the control all start from cb)", init or "set R2T_INIT_PREFIX=t2t_stage2_wide-bal_cb")
        if init:
            check_start_weights(init, "start weights")
        check_text_data(tiers_extra=False)
        tag = os.environ.get("R2T_TEXT_REPLAY_TAG")
        if os.environ.get("R2T_TEXT_REPLAY") and tag:
            check_replay_data(tag)
        else:
            check(False, "text replay is on (R2T_TEXT_REPLAY and R2T_TEXT_REPLAY_TAG): the decoder forgets its long-form writing without it", "the cluster mock measured +4 nats without it, +0.6 with it")
        check(os.environ.get("R2T_MIX") in ("v2", "v3"), "R2T_MIX is v2 or v3", os.environ.get("R2T_MIX", "unset"))
        if stage == "train":
            check_tuned_hp()
        pre = os.path.join(WEIGHTS, f"reasoning_{a.phase}_expert_registry_latest_epoch_*")
        if glob.glob(pre):
            print(f"       note: {a.phase} already has weights ({len(glob.glob(pre))} latest file(s)): the job resumes from them")
        check_disk(25)
    else:
        arch = a.arch
        check(arch is not None, "R2T_ARCH names the architecture picked after the arms comparison", arch or "set R2T_ARCH=trm, trmvae or cot")
        if arch:
            check_start_weights(f"reasoning_{ARCH_PHASE[arch]}", "predecessor weights")
        gates_dir = os.environ.get("STAGE_GATE_DIR") or os.path.join(ROOT, "Logs", "gates")
        rl_from_arm = a.phase == "rl_text" and os.environ.get("R2T_RL_TEXT_FROM", "").strip().lower() == "arm"          # text-only RL without the OCR path: the text arms' gate only
        arm_gate = "cot_readout" if arch == "cot" else "reasoning_text"                   # the readable chain of thought has its own gate (eval_cot.py)
        for g in ([arm_gate] if rl_from_arm else ([arm_gate, "ocr_encoder", "ocr_stage"] if a.phase in ("ocr_reason", "rl_text") else [])):
            p = os.path.join(gates_dir, g + ".json")
            ok = False
            if os.path.isfile(p):
                with open(p) as f:
                    ok = bool(json.load(f).get("passed"))
            check(ok, f"gate '{g}' passed", p if ok else f"{p} missing or failed: the OCR phases do not start without it (Logs/STAGE_GATES.md)")
        if a.phase == "rl_text":
            check_rl_data()
        check_disk(25)

    bad = [w for ok, w, _ in RESULTS if not ok]
    print("\n[preflight] " + ("ALL CHECKS PASSED" if not bad else f"{len(bad)} CHECK(S) FAILED: " + "; ".join(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
