"""Credentials live in secrets.env (untracked), never in a launcher; the launchers read them through load_secrets.sh (README, Logs/CLEANUP_LOG.md, 2026-11-30).
These tests never read the real secrets.env: they use fake values in a temporary project folder."""
import glob
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCHERS = sorted(glob.glob(os.path.join(ROOT, "*.sh")) + glob.glob(os.path.join(ROOT, "tools", "*.sh")) + glob.glob(os.path.join(ROOT, "training_scripts", "*.sh")))
TOKEN_SHAPE = re.compile(r"hf_[A-Za-z0-9]{30,}|\b[0-9a-f]{40}\b")
ASSIGN = re.compile(r"^\s*(HF_TOKEN|WANDB_API_KEY)=(.*?)\s*(#.*)?$")
BLOCK = re.compile(r"^# >>> secrets.*?^# <<< secrets$", re.M | re.S)


def rel(p):
    return os.path.relpath(p, ROOT)


class TestLaunchersHoldNoSecrets(unittest.TestCase):
    def test_there_are_launchers_to_check(self):
        self.assertGreater(len(LAUNCHERS), 20)

    def test_no_launcher_has_a_token_shaped_string_or_a_literal_credential(self):
        for p in LAUNCHERS:
            with open(p, encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    self.assertIsNone(TOKEN_SHAPE.search(line), f"{rel(p)}:{i} looks like a token")
                    m = ASSIGN.match(line)
                    if m:
                        value = m.group(2).strip().strip('"').strip("'")
                        self.assertTrue(value in ("", "_") or value.startswith("${"), f"{rel(p)}:{i} assigns a literal {m.group(1)}")

    def test_no_launcher_has_a_mail_user_directive(self):
        for p in LAUNCHERS:
            with open(p, encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    self.assertFalse(line.startswith("#SBATCH --mail-user"), f"{rel(p)}:{i}: the address comes from secrets.env (MAIL_USER)")

    def test_a_launcher_that_hands_the_token_on_sources_the_loader(self):
        for p in LAUNCHERS:
            with open(p, encoding="utf-8") as f:
                text = f.read()
            if re.search(r'--token "\$HF_TOKEN"|--wandb_key "\$WANDB_API_KEY"', text):
                self.assertIsNotNone(BLOCK.search(text), f"{rel(p)} uses HF_TOKEN / WANDB_API_KEY without the secrets block")

    def test_the_data_builders_and_the_arms_submitter_source_the_loader(self):
        for name in ("reasoning_prepare_data.sh", "ocr_prepare_data.sh", "image_prepare_data.sh", "reasoning_text_arms.sh"):
            with open(os.path.join(ROOT, name), encoding="utf-8") as f:
                self.assertIsNotNone(BLOCK.search(f.read()), name)

    def test_the_example_file_is_tracked_and_the_real_one_is_not(self):
        with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as f:
            ignore = f.read().splitlines()
        self.assertIn("*.env", ignore)
        self.assertIn("!secrets.env.example", ignore)
        with open(os.path.join(ROOT, "secrets.env.example"), encoding="utf-8") as f:
            example = f.read()
        for key in ("HF_TOKEN", "WANDB_API_KEY", "MAIL_USER"):
            self.assertRegex(example, r"(?m)^" + key + "=")
        self.assertNotRegex(example, TOKEN_SHAPE)


class TestTheLoader(unittest.TestCase):
    """The block as it stands in a real launcher, run in a temporary project folder with fake values and a stand-in sbatch."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="secrets_wiring_")
        shutil.copy(os.path.join(ROOT, "load_secrets.sh"), self.dir)
        with open(os.path.join(ROOT, "reasoning_to_text.sh"), encoding="utf-8") as f:
            self.block = BLOCK.search(f.read()).group(0)
        stub = os.path.join(self.dir, "sbatch")
        with open(stub, "w") as f:
            f.write('#!/bin/bash\necho "STUB-SBATCH $@"\n')
        os.chmod(stub, os.stat(stub).st_mode | stat.S_IXUSR)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_block(self, tail):
        env = {"PATH": self.dir + os.pathsep + os.environ["PATH"], "SLURM_SUBMIT_DIR": self.dir, "HOME": self.dir}
        script = self.block + "\n" + tail
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, cwd=self.dir).stdout.strip()

    def write_secrets(self):
        with open(os.path.join(self.dir, "secrets.env"), "w") as f:
            f.write("HF_TOKEN='fake_hf'\nWANDB_API_KEY='fake_wb'\nMAIL_USER='fake@example.org'\n")

    def test_the_values_reach_the_launcher_and_the_environment_of_its_children(self):
        self.write_secrets()
        out = self.run_block('echo "$HF_TOKEN $WANDB_API_KEY $MAIL_USER"; bash -c \'echo child:$HF_TOKEN\'')
        self.assertEqual(out.splitlines(), ["fake_hf fake_wb fake@example.org", "child:fake_hf"])

    def test_sbatch_carries_the_address_after_the_loader_ran(self):
        self.write_secrets()
        self.assertEqual(self.run_block("sbatch job.sh"), "STUB-SBATCH --mail-user=fake@example.org job.sh")

    def test_sbatch_is_untouched_when_there_is_no_secrets_file(self):
        self.assertEqual(self.run_block("sbatch job.sh"), "STUB-SBATCH job.sh")

    def test_without_a_secrets_file_the_real_launchers_see_no_token_and_the_placeholder_ones_keep_their_old_value(self):
        out = self.run_block('echo "[$HF_TOKEN]"; HF_TOKEN="${HF_TOKEN:-_}"; echo "[$HF_TOKEN]"')
        self.assertEqual(out.splitlines(), ["[]", "[_]"])

    def test_without_a_secrets_file_the_project_dir_is_the_folder_the_job_was_submitted_from(self):
        self.assertEqual(self.run_block('echo "$PROJECT_DIR"'), self.dir)

    def test_the_cluster_paths_come_from_the_secrets_file_and_win_over_the_fallback(self):
        with open(os.path.join(self.dir, "secrets.env"), "w") as f:
            f.write("PROJECT_DIR='/p/project'\nCONDA_ENVS='/p/envs'\nCLUSTER_SCRATCH='/p/scratch'\n")
        self.assertEqual(self.run_block('echo "$PROJECT_DIR $CONDA_ENVS $CLUSTER_SCRATCH"'), "/p/project /p/envs /p/scratch")

    def test_a_guarded_path_resolves_with_the_secrets_and_stops_the_launcher_without_them(self):
        with open(os.path.join(ROOT, "reasoning_prepare_data.sh"), encoding="utf-8") as f:
            line = next(l.strip() for l in f if l.startswith("export HF_HOME="))
        with open(os.path.join(self.dir, "secrets.env"), "w") as f:
            f.write("CLUSTER_SCRATCH='/p/scratch'\n")
        self.assertEqual(self.run_block(line + '; echo "$HF_HOME"'), "/p/scratch/reasoning_to_text_data/hf_cache")
        os.remove(os.path.join(self.dir, "secrets.env"))
        env = {"PATH": os.environ["PATH"], "SLURM_SUBMIT_DIR": self.dir, "HOME": self.dir}
        r = subprocess.run(["bash", "-c", self.block + "\n" + line + '; echo REACHED'], capture_output=True, text=True, env=env, cwd=self.dir)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("REACHED", r.stdout)
        self.assertIn("CLUSTER_SCRATCH is not set", r.stderr)

    def test_a_value_already_in_the_environment_wins_over_the_file(self):
        with open(os.path.join(self.dir, "secrets.env"), "w") as f:
            f.write("CLUSTER_SCRATCH='/from/file'\nHF_TOKEN='from_file'\nMAIL_USER='file@example.org'\n")
        env = {"PATH": self.dir + os.pathsep + os.environ["PATH"], "SLURM_SUBMIT_DIR": self.dir, "HOME": self.dir, "CLUSTER_SCRATCH": "/from/env", "HF_TOKEN": ""}
        r = subprocess.run(["bash", "-c", self.block + '\necho "$CLUSTER_SCRATCH [$HF_TOKEN] $MAIL_USER"'], capture_output=True, text=True, env=env, cwd=self.dir)
        self.assertEqual(r.stdout.strip(), "/from/env [] file@example.org")

    def test_the_loader_alone_resolves_the_secrets_file_next_to_itself(self):
        self.write_secrets()
        env = {"PATH": os.environ["PATH"], "HOME": self.dir}
        out = subprocess.run(["bash", "-c", '. "$1/load_secrets.sh"; echo "$HF_TOKEN"', "x", self.dir], capture_output=True, text=True, env=env).stdout.strip()
        self.assertEqual(out, "fake_hf")


if __name__ == "__main__":
    unittest.main()
