"""
Tests for smoke_ocr_to_text.py and smoke_reasoning_to_text.py (CHANGELOG_ocr_to_text.md Round 2, CHANGELOG_reasoning_to_text.md Round 3).

Each smoke script is run end to end in a child process on the CPU with fixture inputs in place of the hub datasets (through the scripts' `hook`
argument), random encoders and no starting weights: the scripts' mechanics and every check are exercised, and a deliberately broken input
must be reported as a FAILED check with exit status 1. The real data, encoders and weights are covered by `sbatch smoke_*.sh` on the cluster.
    <environment with torch, PIL and datasets> test_smoke_ocr_reasoning.py -v
"""
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import random
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mock_runs as M  # noqa: E402  (fixture rows and the CSV writer of the mock harness)

SOURCES = ["logi_glue", "trivia_qa", "nq_open", "asqa", "deepmind_math", "minerva_math"]

OCR_CHILD = textwrap.dedent('''
    import sys
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import smoke_ocr_to_text as S
    from PIL import Image

    def hook(ocr):
        def fake(cap):
            rows = []
            for i in range(cap):
                img = Image.new("RGB", (160, 120), (i * 30 % 255, 100, 150))
                rows.append(ocr._mkrow("what is item %d?" % i, [str(i + 7)], "docvqa", img, doc={doc}))
            return rows
        ocr.load_docvqa = fake
    sys.exit(S.main({argv!r}, hook=hook))
''')

R2T_CHILD = textwrap.dedent('''
    import sys, random
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import smoke_reasoning_to_text as S
    import mock_runs as M
    from PIL import Image

    def hook(R):
        rng = random.Random(3)
        def rows_for(source, n):
            out = []
            for i in range(n):
                img = None
                if source in R.OCR_IMAGE_SOURCES:
                    img = R.render_page("Add %d and 2." % i, size=112, font_px=11, margin=8)
                elif source in R.IMAGE_SOURCES:
                    img = Image.new("RGB", (64, 64), (i * 20 % 255, 80, 120))
                out.append(R._mkrow("Add %d and 2. " % i + M._words(rng, 20), [str(i + 2)], source, image=img))
            return out
        for name in R.PHASE_CFG["sources"]:
            n = 0 if name in {drop!r} else 8
            R.SOURCE_LOADERS[name] = (lambda nn, nm: (lambda cfg: rows_for(nm, nn)))(n, name)
    sys.exit(S.main({argv!r}, hook=hook))
''')


def run_child(code, timeout=900):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=timeout,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""})


class TestOcrSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="smoke_ocr_test_")
        rng = random.Random(7)
        cls.csv_dir, cls.weights = os.path.join(cls.tmp, "t2t"), os.path.join(cls.tmp, "weights")
        os.makedirs(cls.weights)
        train = [r for s in SOURCES for r in M.fixture_rows(s, 12, rng)]
        val = [r for s in SOURCES for r in M.fixture_rows(s, 8, rng)]
        M.write_csv(os.path.join(cls.csv_dir, "train_long.csv"), train)
        M.write_csv(os.path.join(cls.csv_dir, "val_long.csv"), val)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def argv(self):
        return ["--device", "cpu", "--init-prefix", "none", "--n-docvqa", "6", "--n-text", "6", "--steps", "3", "--lr", "3e-4",
                "--t2t-data-dir", self.csv_dir, "--weights-dir", self.weights]

    def test_every_check_passes_on_good_inputs(self):
        r = run_child(OCR_CHILD.format(root=ROOT, argv=self.argv(), doc="'d%d' % (i // 2)"))
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-1500:])
        self.assertIn("ALL CHECKS OK", r.stdout)
        for line in ("the page changes the state", "gradients reach combine, router and the decoder", "no gradient reaches a frozen encoder",
                     "a replayed asqa answer keeps its long target", "nothing was written to the weights folder"):
            self.assertIn(f"[ok] {line}", r.stdout)

    def test_rows_without_a_document_id_are_reported_as_a_failed_check(self):
        r = run_child(OCR_CHILD.format(root=ROOT, argv=self.argv(), doc="None"))
        self.assertEqual(r.returncode, 1, r.stdout[-2000:])
        self.assertIn("[FAIL] the document ids are filled in", r.stdout)
        self.assertIn("FAILED: ['the document ids are filled in", r.stdout)


class TestReasoningSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="smoke_r2t_test_")
        cls.weights = os.path.join(cls.tmp, "weights")
        os.makedirs(cls.weights)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def argv(self, *extra):
        return ["--phase", "trm_text", "--device", "cpu", "--init-prefix", "none", "--allow-random-encoders", "--steps", "3", "--lr", "3e-4",
                "--weights-dir", self.weights, *extra]

    def test_the_learned_selector_phase_passes_every_check(self):
        r = run_child(R2T_CHILD.format(root=ROOT, argv=self.argv(), drop=set()))
        self.assertEqual(r.returncode, 0, r.stdout[-3500:] + r.stderr[-1500:])
        self.assertIn("ALL CHECKS OK", r.stdout)
        for line in ("the reasoning expert changes the state of every row that needs it", "learned minus fixed loss equals selection_coef x selection_loss",
                     "the trajectory term is a finite number", "the RL term returns a reward", "no gradient reaches a frozen encoder"):
            self.assertIn(f"[ok] {line}", r.stdout)

    def test_the_fixed_selector_passes_too(self):
        r = run_child(R2T_CHILD.format(root=ROOT, argv=self.argv("--selector", "fixed"), drop=set()))
        self.assertEqual(r.returncode, 0, r.stdout[-3500:] + r.stderr[-1500:])
        self.assertIn("selector fixed", r.stdout)
        self.assertIn("ALL CHECKS OK", r.stdout)

    def test_a_source_that_produced_no_rows_is_a_failed_check(self):
        r = run_child(R2T_CHILD.format(root=ROOT, argv=self.argv(), drop={"gsm8k", "truthfulqa"}))
        self.assertEqual(r.returncode, 1, r.stdout[-2500:] + r.stderr[-1500:])
        self.assertIn("[FAIL] every source of the phase produced rows", r.stdout)


if __name__ == "__main__":
    unittest.main()
