"""
Tests for eval_ocr_docvqa.py (CHANGELOG_ocr_to_text.md Round 9): the metrics (ANLS, exact match, answer kind, bootstrap), the row sampling and the page controls, the readings
written before the results, and a real run on the CPU in a child process over a fake validation folder and fabricated `cb` / `ocr2t` weights (a 64-wide model). Temporary folders
only; the project's real weights and progress files are compared before and after (the OCR files of a running job are not touched by these tests).
    <environment with torch, pillow, datasets> test_eval_ocr_docvqa.py -v
"""
import json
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
import eval_ocr_docvqa as E  # noqa: E402


def _real_state():
    out = []
    for sub in ("results", "gates"):
        w = os.path.join(ROOT, "Logs", sub)
        out.append(sorted(os.listdir(w)) if os.path.isdir(w) else [])
    return out


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test wrote into the project's Logs/results"


class TestMetrics(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(E.levenshtein("kitten", "sitting"), 3)
        self.assertEqual(E.levenshtein("", "abc"), 3)
        self.assertEqual(E.levenshtein("abc", "abc"), 0)
        self.assertEqual(E.levenshtein("flaw", "lawn"), 2)

    def test_anls(self):
        self.assertEqual(E.anls("Missouri", ["missouri"]), 1.0)                       # case-insensitive
        self.assertEqual(E.anls("  12  ", ["12"]), 1.0)
        self.assertAlmostEqual(E.anls("50.7", ["50.98"]), 1 - 2 / 5)                   # 2 edits of 5 characters: NL 0.4 < 0.5, scores 0.6
        self.assertAlmostEqual(E.anls("50.9", ["50.98"]), 1 - 1 / 5)
        self.assertEqual(E.anls("completely different", ["no"]), 0.0)
        self.assertEqual(E.anls("abc", ["xyz", "abd"]), 1 - 1 / 3)                     # the best of the golds
        self.assertEqual(E.anls("", [""]), 1.0)
        self.assertEqual(E.anls("", ["something"]), 0.0)

    def test_anls_threshold_cuts_at_half(self):
        self.assertEqual(E.anls("ab", ["abcd"]), 0.0)                                  # NL = 0.5: not below the threshold
        self.assertGreater(E.anls("abc", ["abcd"]), 0.0)

    def test_exact_match_normalises_articles_and_punctuation(self):
        self.assertEqual(E.exact_match("The Great Western Sugar Company.", ["great western sugar company"]), 1.0)
        self.assertEqual(E.exact_match("$1,000", ["1000"]), 1.0)                       # a $ and a comma are punctuation: both become "1000"
        self.assertEqual(E.exact_match("yes", ["no", "yes"]), 1.0)
        self.assertEqual(E.exact_match("", [""]), 0.0)

    def test_answer_kind(self):
        self.assertEqual(E.answer_kind(["002864"]), "numeric")
        self.assertEqual(E.answer_kind(["$3,150.00"]), "numeric")
        self.assertEqual(E.answer_kind(["Missouri"]), "text")
        self.assertEqual(E.answer_kind(["June 9, 2002"]), "text")
        self.assertEqual(E.answer_kind([]), "text")

    def test_bootstrap_ci_contains_the_mean_and_is_deterministic(self):
        vals = [0.0] * 50 + [1.0] * 50
        m, lo, hi = E.bootstrap_ci(vals)
        self.assertAlmostEqual(m, 0.5)
        self.assertTrue(lo < 0.5 < hi)
        self.assertLess(hi - lo, 0.25)
        self.assertEqual((m, lo, hi), E.bootstrap_ci(vals))
        self.assertTrue(E.bootstrap_ci([])[0] != E.bootstrap_ci([])[0])               # nan for an empty list

    def test_paired_difference(self):
        a, b = [1.0] * 40 + [0.0] * 60, [0.0] * 100
        m, lo, hi = E.paired_difference_ci(a, b)
        self.assertAlmostEqual(m, 0.4)
        self.assertGreater(lo, 0.25)


class TestSampling(unittest.TestCase):
    def rows(self):
        return [{"source": "docvqa", "doc": f"d{i // 3}"} for i in range(60)] + [{"source": "cord", "doc": f"c{i}"} for i in range(20)] + \
               [{"source": "rendered_x", "doc": f"r{i}"} for i in range(5)]

    def test_select_rows_counts_per_source_and_is_deterministic(self):
        rows = self.rows()
        a = E.select_rows(rows, 10, 8, seed=3)
        self.assertEqual(a, E.select_rows(rows, 10, 8, seed=3))
        self.assertNotEqual(a, E.select_rows(rows, 10, 8, seed=4))
        counts = {}
        for i in a:
            counts[rows[i]["source"]] = counts.get(rows[i]["source"], 0) + 1
        self.assertEqual(counts, {"docvqa": 10, "cord": 8, "rendered_x": 5})            # a smaller source is taken whole
        self.assertEqual(a, sorted(a))

    def test_shuffled_partners_have_another_page(self):
        docs = [("docvqa", f"d{i // 3}") for i in range(30)]
        for i, j in enumerate(E.shuffled_partners(docs, seed=1)):
            self.assertNotEqual(docs[i], docs[j])
        self.assertEqual(E.shuffled_partners([("a", "x")] * 3), [None, None, None])     # one page only: nothing to swap with

    def test_summarise(self):
        s = E.summarise([{"em": 1.0, "anls": 1.0, "ce": 1.0}, {"em": 0.0, "anls": 0.5, "ce": 3.0}])
        self.assertEqual((s["n"], s["em"], s["anls"], s["ce"]), (2, 0.5, 0.75, 2.0))
        self.assertEqual(E.summarise([])["n"], 0)


class TestVerdicts(unittest.TestCase):
    def recs(self, anls, ce, n=200):
        return [{"anls": a, "ce": c, "em": 0.0} for a, c in zip(anls, [ce] * n)]

    def test_reads_pages_passes_only_with_both_controls_and_the_ce_gap(self):
        rng = random.Random(0)
        real = [1.0 if rng.random() < 0.40 else 0.0 for _ in range(300)]
        blank = [1.0 if rng.random() < 0.05 else 0.0 for _ in range(300)]
        shuf = [1.0 if rng.random() < 0.06 else 0.0 for _ in range(300)]
        res = {("ocr2t_best", "real"): self.recs(real, 2.0, 300), ("ocr2t_best", "blank"): self.recs(blank, 3.0, 300), ("ocr2t_best", "shuffled"): self.recs(shuf, 3.1, 300)}
        v = E.verdicts(res)
        self.assertTrue(v["reads_pages"]["pass"])
        self.assertAlmostEqual(v["reads_pages"]["ce_blank_minus_real"], 1.0)
        # a model that does not use the page: real = blank = shuffled
        same = {("ocr2t_best", c): self.recs(blank, 3.0, 300) for c in ("real", "blank", "shuffled")}
        self.assertFalse(E.verdicts(same)["reads_pages"]["pass"])
        # the page helps the accuracy but not the cross-entropy: fails the third condition
        res2 = {("ocr2t_best", "real"): self.recs(real, 3.0, 300), ("ocr2t_best", "blank"): self.recs(blank, 3.05, 300), ("ocr2t_best", "shuffled"): self.recs(shuf, 3.05, 300)}
        self.assertFalse(E.verdicts(res2)["reads_pages"]["pass"])

    def test_the_other_readings(self):
        base = [1.0] * 30 + [0.0] * 70
        res = {("ocr2t_best", "real"): self.recs(base, 2.0, 100), ("cb", "real"): self.recs([0.0] * 100, 4.0, 100), ("ocr2t_latest", "real"): self.recs([1.0] * 29 + [0.0] * 71, 2.0, 100),
               ("ocr2t_best", "real_embed1"): self.recs([1.0] * 29 + [0.0] * 71, 2.0, 100), ("ocr2t_best", "real_embed2"): self.recs([1.0] * 33 + [0.0] * 67, 2.0, 100)}
        v = E.verdicts(res)
        self.assertTrue(v["ocr_training_helped"]["pass"])
        self.assertTrue(v["keep_best"]["pass"])
        self.assertFalse(v["embeddings_do_not_matter"]["pass"])                         # 0.29 .. 0.33: a spread of 0.04
        res[("ocr2t_latest", "real")] = self.recs([1.0] * 40 + [0.0] * 60, 2.0, 100)
        self.assertFalse(E.verdicts(res)["keep_best"]["pass"])                          # epoch 2 clearly better: keep latest


CHILD = textwrap.dedent('''
    import json, os, sys
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import torch
    import ocr_to_text as ocr
    import text_escape
    import eval_ocr_docvqa as E
    from datasets import Dataset, Features, Image, Value
    from PIL import Image as PILImage
    import io
    TMP = {tmp!r}
    ocr.HYPERPARAMS["global"]["image_size"] = 128
    # a fake validation folder: docvqa (4 pages x 3 questions), cord, a rendered source
    def png(color):
        b = io.BytesIO(); PILImage.new("RGB", (64, 48), color).save(b, format="PNG"); return {{"bytes": b.getvalue(), "path": None}}
    rows = []
    for p in range(4):
        for q in range(3):
            rows.append({{"input": f"What is item {{q}} of page {{p}}?", "target": f"a{{q}}", "source": "docvqa", "aux": f"a{{q}}|b{{q}}", "image": png((p * 50, 100, 20)), "doc": f"p{{p}}"}})
    for c in range(3):
        rows.append({{"input": "total?", "target": "9", "source": "cord", "aux": "9", "image": png((9, c * 60, 9)), "doc": f"c{{c}}"}})
    rows.append({{"input": "Question: x?", "target": "no", "source": "rendered_ruletaker", "aux": "no", "image": png((255, 255, 255)), "doc": "r0"}})
    feats = Features({{"input": Value("string"), "target": Value("string"), "source": Value("string"), "aux": Value("string"), "image": Image(), "doc": Value("string")}})
    val_dir = os.path.join(TMP, "val")
    Dataset.from_list(rows, features=feats).save_to_disk(val_dir)
    # fabricated weights of a 64-wide model under the two prefixes the evaluation loads, with their text-layer markers
    model = ocr.build_model("cpu", 64, False)
    for prefix, tag, val in (("t2t_stage2_wide-bal_cb", "best", 3.7737), ("ocr2t", "best", 4.1143), ("ocr2t", "latest", 4.1848)):
        for module, comp in ((model.combine, "combine"), (model.router, "router"), (model.expert_registry, "expert_registry")):
            module.store_weights(ocr.WEIGHTS_DIR, f"{{prefix}}_{{comp}}_{{tag}}_epoch_0001_complete_valLoss{{val:.4f}}.pt")
    for prefix in ("t2t_stage2_wide-bal_cb", "ocr2t"):
        text_escape.write_marker(ocr.WEIGHTS_DIR, prefix, text_escape.settings_record(False))
    out = os.path.join(TMP, "out.json")
    E.main(["--val-dir", val_dir, "--n-docvqa", "8", "--n-other", "2", "--d-model", "64", "--out", out, "--extra-embed-seeds", "1,zero"] + {extra!r})
    print("OUT:" + out)
''')


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="eval_ocr_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_child(self, extra=()):
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "R2T_", "IMG2T_", "T2T_"))}
        env.update({"OCR2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "OCR2T_STATE_DIR": os.path.join(self.tmp, "state"),
                    "OCR2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"), "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1",
                    "STAGE_GATE_DIR": os.path.join(self.tmp, "gates")})
        code = CHILD.format(root=ROOT, tmp=self.tmp, extra=list(extra))
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1500)

    def test_a_full_run_on_the_cpu(self):
        r = self.run_child()
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        with open(os.path.join(self.tmp, "out.json")) as f:
            out = json.load(f)
        keys = set(out["summary"])
        self.assertEqual(keys, {"cb/real", "cb/blank", "ocr2t_best/real", "ocr2t_best/blank", "ocr2t_best/shuffled", "ocr2t_latest/real", "ocr2t_best/real_embed1", "ocr2t_best/real_embedzero"})
        for k, s in out["summary"].items():
            self.assertEqual(s["n"], 8, k)                                                # 8 DocVQA questions of the 12
            self.assertTrue(0.0 <= s["anls"] <= 1.0 and 0.0 <= s["em"] <= 1.0 and s["ce"] > 0, k)
        self.assertEqual(set(out["by_source"]["ocr2t_best/real"]), {"docvqa", "cord", "rendered_ruletaker"})
        self.assertEqual(out["by_source"]["ocr2t_best/real"]["cord"]["n"], 2)
        self.assertEqual(out["by_source"]["ocr2t_best/real"]["rendered_ruletaker"]["n"], 1)
        self.assertEqual(set(out["verdicts"]), {"reads_pages", "ocr_training_helped", "keep_best", "embeddings_do_not_matter"})
        self.assertEqual(len(out["samples"]["ocr2t_best/real"]), 8)
        self.assertIn("=== readings", r.stdout)
        self.assertIn("ocr2t_best / shuffled", r.stdout)
        # the acceptance record of the stage: written next to nothing in the project (the tripwire), with the three files it judges; a random model does not read pages, so it FAILS
        rec = json.load(open(os.path.join(self.tmp, "gates", "ocr_stage.json")))
        self.assertEqual(rec["gate"], "ocr_stage")
        self.assertEqual(rec["passed"], bool(out["verdicts"]["reads_pages"]["pass"]) and bool(out["verdicts"]["ocr_training_helped"]["pass"]))
        self.assertEqual(sorted(s["file"].split("_epoch")[0] for s in rec["subjects"]), ["ocr2t_combine_best", "ocr2t_expert_registry_best", "ocr2t_router_best"])
        self.assertIn("[eval] gate 'ocr_stage'", r.stdout)

    def test_the_same_weights_and_seed_give_the_same_numbers_and_the_embedding_seed_changes_them(self):
        r = self.run_child()
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
        with open(os.path.join(self.tmp, "out.json")) as f:
            out = json.load(f)
        s = out["summary"]
        # ocr2t_best and ocr2t_latest hold the SAME fabricated weights and use the same embedding seed: identical results
        self.assertAlmostEqual(s["ocr2t_best/real"]["ce"], s["ocr2t_latest/real"]["ce"], places=4)
        # another embedding seed (or zeros) is another input: the cross-entropy moves
        self.assertNotAlmostEqual(s["ocr2t_best/real"]["ce"], s["ocr2t_best/real_embed1"]["ce"], places=5)
        # the blank page is another input than the real one
        self.assertNotAlmostEqual(s["ocr2t_best/real"]["ce"], s["ocr2t_best/blank"]["ce"], places=5)

    def test_unknown_model_is_refused(self):
        with self.assertRaises(SystemExit):
            E.parse_args(["--models", "cb,nope"])
        a = E.parse_args(["--models", "ocr2t_best", "--extra-embed-seeds", "3,zero"])
        self.assertEqual((a.models, a.extra_embed_seeds), (["ocr2t_best"], [3, None]))


if __name__ == "__main__":
    unittest.main()
