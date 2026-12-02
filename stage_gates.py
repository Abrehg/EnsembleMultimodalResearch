"""
Stage gates: a recorded, machine-checked "this component passed its acceptance test" that the next stage refuses to start without.

Why (CHANGELOG_stage_gates.md): the frozen OCR encoder was accepted on its pretraining loss alone (valLoss 0.4911). The loss never asked whether the encoder's output depends on
the page, and the output did not (a text page and a blank page differed by 0.1% in relative L2; the OCR stage then trained for five hours on a constant input and the DocVQA
evaluation showed the page had no effect at all). A loss that goes down is not an acceptance test. A gate is: it measures the property the next stage relies on, with a control
that must fail when the property is absent, writes the result next to the weights it judged, and the next stage reads that record before it loads anything.

A record is a small JSON file `<gate dir>/<name>.json`:
    {"gate": name, "passed": bool, "created": iso time, "metrics": {...}, "thresholds": {...}, "subjects": [{"file": basename, "bytes": size}, ...], "notes": "..."}
`require(name, subject_files)` raises GateError unless the record exists, passed, and its subjects are exactly the given files (name and byte size, so a gate cannot be reused
for another weights file). The gate directory is `STAGE_GATE_DIR` or `<project>/Logs/gates`.

Switches (documented in Logs/STAGE_GATES.md):
    STAGE_GATES=off    no check at all (unit tests, mocks with random encoders, deliberate experiments); a loud line is printed
    STAGE_GATES=warn   a failed or missing gate prints a warning and the stage continues
    (unset)            a failed or missing gate stops the stage with the instruction to run it

Nothing here imports torch: it can run on a login node.
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


class GateError(RuntimeError):
    pass


def gate_dir():
    return os.environ.get("STAGE_GATE_DIR") or os.path.join(ROOT, "Logs", "gates")


def record_path(name):
    if not name or any(c in name for c in "/\\ "):
        raise ValueError(f"bad gate name {name!r}")
    return os.path.join(gate_dir(), name + ".json")


def mode():
    m = (os.environ.get("STAGE_GATES") or "").strip().lower()
    if m not in ("", "off", "warn"):
        raise ValueError(f"STAGE_GATES={m!r}: expected off, warn or unset")
    return m


def subjects_of(files):
    out = []
    for f in files or []:
        out.append({"file": os.path.basename(f), "bytes": os.path.getsize(f) if os.path.isfile(f) else None})
    return sorted(out, key=lambda s: s["file"])


def write_record(name, passed, metrics, thresholds, subject_files=(), notes=""):
    """Writes the record atomically; returns its path. `passed` must be a bool decided by the caller from `metrics` and `thresholds`."""
    os.makedirs(gate_dir(), exist_ok=True)
    rec = {"gate": name, "passed": bool(passed), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "metrics": metrics, "thresholds": thresholds,
           "subjects": subjects_of(subject_files), "notes": notes}
    path = record_path(name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, sort_keys=True, default=float)
    os.replace(tmp, path)
    return path


def read_record(name):
    path = record_path(name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check(name, subject_files=(), how_to_run=""):
    """(ok, message) without raising: the record exists, passed, and judged exactly these files."""
    rec = read_record(name)
    hint = f" Run: {how_to_run}" if how_to_run else ""
    if rec is None:
        return False, f"gate '{name}' has no record in {gate_dir()}.{hint}"
    if not rec.get("passed"):
        return False, f"gate '{name}' FAILED on {rec.get('created')}: {json.dumps(rec.get('metrics'), sort_keys=True)[:600]} (thresholds {json.dumps(rec.get('thresholds'), sort_keys=True)[:300]}).{hint}"
    want = subjects_of(subject_files)
    if subject_files and rec.get("subjects") != want:
        return False, f"gate '{name}' passed for {rec.get('subjects')} but this stage would use {want}: the record belongs to other weights.{hint}"
    return True, f"gate '{name}' passed on {rec.get('created')}"


def require(name, subject_files=(), how_to_run="", log=print):
    """The call a stage makes before it loads weights it depends on. Returns the record (or None when switched off)."""
    m = mode()
    if m == "off":
        log(f"[gate] STAGE_GATES=off: gate '{name}' NOT checked")
        return None
    ok, msg = check(name, subject_files, how_to_run)
    if ok:
        log(f"[gate] {msg}")
        return read_record(name)
    if m == "warn":
        log(f"[gate] WARNING (STAGE_GATES=warn): {msg}")
        return None
    raise GateError(msg + "  (STAGE_GATES=warn continues with a warning, STAGE_GATES=off skips the check; use them only for tests and mocks.)")
