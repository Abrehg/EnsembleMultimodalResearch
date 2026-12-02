"""tools/pre_commit_guard.sh in a temporary git repository: a clean commit passes; a secret value, a cluster path, a token-shaped string, a weight file, a very large file and secrets.env itself are refused,
and the refusal never prints the secret."""
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUARD = os.path.join(ROOT, "tools", "pre_commit_guard.sh")
FAKE = "fake_secret_value_12345"


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="guard_repo_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.git("init", "-q")
        hook = os.path.join(self.dir, ".git", "hooks", "pre-commit")
        shutil.copy(GUARD, hook)
        os.chmod(hook, 0o755)
        with open(os.path.join(self.dir, "secrets.env"), "w") as f:
            f.write(f"HF_TOKEN='{FAKE}'\nMAIL_USER='someone@example.org'\n")
        with open(os.path.join(self.dir, ".gitignore"), "w") as f:
            f.write("secrets.env\n")
        self.git("add", ".gitignore")

    def git(self, *a, check=True):
        r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *a], cwd=self.dir, capture_output=True, text=True)
        if check and r.returncode != 0:
            self.fail(r.stderr)
        return r

    def commit_with(self, name, content, binary=False):
        p = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb" if binary else "w") as f:
            f.write(content)
        self.git("add", "-f", name)
        return self.git("commit", "-q", "-m", "t", check=False)

    def test_a_clean_commit_passes(self):
        r = self.commit_with("a.py", "print('hello')\n")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_the_value_of_a_secret_is_refused_and_never_printed(self):
        r = self.commit_with("notes.md", f"the token is {FAKE}\n")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("HF_TOKEN", r.stderr)
        self.assertNotIn(FAKE, r.stderr + r.stdout)

    def test_a_cluster_path_a_local_user_path_and_a_token_shape_are_refused(self):
        self.assertNotEqual(self.commit_with("a.sh", 'cd /gp' + 'fs/u/x/y\n').returncode, 0)
        self.git("reset", "-q")
        self.assertNotEqual(self.commit_with("b.md", "see /Us" + "ers/someone/notes\n").returncode, 0)
        self.git("reset", "-q")
        self.assertNotEqual(self.commit_with("c.sh", "T=hf_" + "A" * 34 + "\n").returncode, 0)

    def test_the_secrets_file_a_weight_file_and_a_large_file_are_refused(self):
        self.assertNotEqual(self.commit_with("secrets.env", "X=1\n").returncode, 0)
        self.git("reset", "-q")
        self.assertNotEqual(self.commit_with("w/model.pt", b"\0" * 10, binary=True).returncode, 0)
        self.git("reset", "-q")
        self.assertNotEqual(self.commit_with("big.bin", b"\0" * (6 * 1024 * 1024), binary=True).returncode, 0)

    def test_no_verify_bypasses_the_guard(self):
        p = os.path.join(self.dir, "z.md")
        open(p, "w").write("see /Us" + "ers/x/y\n")
        self.git("add", "z.md")
        self.assertEqual(self.git("commit", "-q", "--no-verify", "-m", "t", check=False).returncode, 0)


if __name__ == "__main__":
    unittest.main()
