"""The cluster's folders are not written into the repository: they come from secrets.env (PROJECT_DIR, CONDA_ENVS, CLUSTER_SCRATCH; load_secrets.sh), and the Python defaults
follow CLUSTER_SCRATCH (Logs/CLEANUP_LOG.md, 2026-12-01)."""
import glob
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "weights", "weights_archive", "wandb", "runs", "studies", "scratch", "__pycache__", "node_modules"}
SKIP_LOG_DIRS = {"jobs", "results", "archive", "gates"}
CLUSTER_PREFIX = "/gp" + "fs/"                  # written in two pieces so that this file does not contain what it forbids
LOCAL_PREFIX = "/Us" + "ers/"


def repo_text_files():
    for dp, dn, fn in os.walk(ROOT):
        rel = os.path.relpath(dp, ROOT)
        dn[:] = [d for d in dn if d not in SKIP_DIRS and not (rel == "Logs" and d in SKIP_LOG_DIRS)]
        for f in fn:
            if f.startswith("._") or f in ("secrets.env",) or not f.endswith((".py", ".sh", ".md", ".json", ".txt", ".example", ".gitignore")) and f != ".gitignore":
                continue
            if f.endswith("_progress.json") or "_progress" in f or f.endswith(".log"):
                continue
            yield os.path.join(dp, f)


class TestNoPathsInTheRepository(unittest.TestCase):
    def test_no_file_names_a_cluster_or_a_local_user_path(self):
        found = []
        for p in repo_text_files():
            try:
                with open(p, encoding="utf-8") as f:
                    t = f.read()
            except (OSError, UnicodeDecodeError):
                continue
            if CLUSTER_PREFIX in t or LOCAL_PREFIX in t:
                found.append(os.path.relpath(p, ROOT))
        self.assertEqual(found, [], "move the path into secrets.env and read it from a variable")


class TestLauncherVariables(unittest.TestCase):
    LAUNCHERS = sorted(glob.glob(os.path.join(ROOT, "*.sh")) + glob.glob(os.path.join(ROOT, "tools", "*.sh")) + glob.glob(os.path.join(ROOT, "training_scripts", "*.sh")))

    def test_a_launcher_that_uses_a_cluster_variable_loads_secrets_first(self):
        for p in self.LAUNCHERS:
            if os.path.basename(p) == "load_secrets.sh":
                continue
            lines = open(p, encoding="utf-8").read().splitlines()
            code = [(i, l) for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith("#")]
            uses = [i for i, l in code if "CLUSTER_SCRATCH" in l or "CONDA_ENVS" in l or '"$PROJECT_DIR"' in l or "$PROJECT_DIR/" in l]
            if not uses:
                continue
            marks = [i for i, l in enumerate(lines) if l.strip() == "# >>> secrets (load_secrets.sh)"]
            rel = os.path.relpath(p, ROOT)
            self.assertTrue(marks, f"{rel} uses a cluster variable but does not load secrets.env")
            self.assertLess(marks[0], min(uses), f"{rel} uses a cluster variable before it loads secrets.env")

    def test_no_launcher_changes_into_a_literal_absolute_folder(self):
        for p in self.LAUNCHERS:
            for l in open(p, encoding="utf-8").read().splitlines():
                if l.lstrip().startswith("cd /"):
                    self.fail(f"{os.path.relpath(p, ROOT)}: {l}")


class TestPythonDefaults(unittest.TestCase):
    CASES = [("reasoning_to_text", "SCRATCH_DIR", "R2T_SCRATCH_DIR"), ("ocr_to_text", "SCRATCH_DIR", "OCR2T_SCRATCH_DIR"), ("image_to_text", "SCRATCH_DIR", "IMG2T_SCRATCH_DIR"),
             ("reasoning_preflight", "SCRATCH", "R2T_SCRATCH_DIR"), ("text_to_text", "SCRATCH_DIR", "T2T_SCRATCH_DIR"), ("enc_pre", "SCRATCH_DIR", None)]

    def value(self, module, attr, env):
        full = {k: v for k, v in os.environ.items() if k not in {"CLUSTER_SCRATCH", "R2T_SCRATCH_DIR", "OCR2T_SCRATCH_DIR", "IMG2T_SCRATCH_DIR", "T2T_SCRATCH_DIR"}}
        full.update(env)
        code = f"import sys; sys.path[:0] = [{ROOT!r}, {os.path.join(ROOT, 'training_scripts')!r}]; import {module} as M; print(M.{attr})"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=full, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        return r.stdout.strip().splitlines()[-1]

    def test_the_default_scratch_follows_cluster_scratch_with_a_trailing_slash(self):
        for module, attr, _ in self.CASES:
            self.assertEqual(self.value(module, attr, {"CLUSTER_SCRATCH": "/x/y"}), "/x/y/", module)

    def test_without_any_variable_the_default_is_a_folder_of_the_project_and_not_a_cluster_path(self):
        for module, attr, _ in self.CASES[:2]:
            self.assertEqual(self.value(module, attr, {}), os.path.join(ROOT, "scratch") + "/", module)

    def test_the_stage_override_still_wins(self):
        for module, attr, override in self.CASES:
            if override:
                self.assertEqual(self.value(module, attr, {"CLUSTER_SCRATCH": "/x/y", override: "/o/"}), "/o/", module)


if __name__ == "__main__":
    unittest.main()
