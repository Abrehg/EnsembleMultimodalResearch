"""
Tests for tools/probe_domain.py (CHANGELOG_enc_pre.md, Round 29): the synthetic chart / geometry images, the label-set builder, the ScienceQA loader
against recorded fixtures (no network), the gain table, and one end-to-end run of the real entry point on a random-init encoder on the CPU.
    ~/t2tenv/bin/python test_probe_domain.py -v
"""
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import probe_domain as P  # noqa: E402

REAL_STATE = [os.path.join(HERE, "enc_pre_progress.json"), os.path.join(HERE, "text_to_text_progress.json")]
_before = {}


def _read(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def setUpModule():
    for p in REAL_STATE:
        _before[p] = _read(p)


def tearDownModule():
    for p in REAL_STATE:
        assert _read(p) == _before[p], f"a test changed {p}"


def digest(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


class TestSyntheticImages(unittest.TestCase):

    def test_every_kind_renders_an_rgb_image_of_the_requested_size(self):
        for task, (kinds, render) in P.RENDERERS.items():
            for kind in kinds:
                img = render(kind, random.Random(1), size=128)
                self.assertEqual(img.size, (128, 128), msg=kind)
                self.assertEqual(img.mode, "RGB", msg=kind)

    def test_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            P.render_chart("donut", random.Random(0))
        with self.assertRaises(ValueError):
            P.render_geometry("heptagon", random.Random(0))

    def test_deterministic_for_a_seed_and_different_across_draws(self):
        a = P.render_chart("bar", random.Random(3))
        b = P.render_chart("bar", random.Random(3))
        self.assertEqual(digest(a), digest(b))
        rng = random.Random(3)
        self.assertNotEqual(digest(P.render_chart("bar", rng)), digest(P.render_chart("bar", rng)))

    def test_kinds_look_different(self):
        rng = random.Random(0)
        hashes = {k: digest(P.render_chart(k, random.Random(9))) for k in P.CHART_KINDS}
        self.assertEqual(len(set(hashes.values())), len(P.CHART_KINDS))
        hashes = {k: digest(P.render_geometry(k, random.Random(9))) for k in P.GEOMETRY_KINDS}
        self.assertEqual(len(set(hashes.values())), len(P.GEOMETRY_KINDS))

    def test_dataset_is_balanced_deterministic_and_train_test_disjoint(self):
        for task in P.RENDERERS:
            imgs, labels, names = P.make_synthetic(task, 5, seed=2)
            self.assertEqual(len(imgs), 5 * len(names))
            self.assertEqual(torch.bincount(labels).tolist(), [5] * len(names))
            imgs2, labels2, _ = P.make_synthetic(task, 5, seed=2)
            self.assertEqual([digest(i) for i in imgs], [digest(i) for i in imgs2])
            self.assertTrue(torch.equal(labels, labels2))
            pool = P.synthetic_pool(task, 12, 12, seed=2)
            self.assertFalse({digest(i) for i in pool.train_imgs} & {digest(i) for i in pool.test_imgs})
            itr, ytr, ite, yte, cls = pool.label_sets[task]
            self.assertEqual((len(itr), len(ite), len(cls)), (12, 12, 6))
            self.assertEqual(torch.bincount(ytr).tolist(), [2] * 6)


class TestLabelSets(unittest.TestCase):

    def test_min_support_filter_and_remap(self):
        train = ["a"] * 5 + ["b"] * 3 + ["c"] * 1 + ["a"] * 2
        test = ["a", "b", "c", "d", "a"]
        itr, ytr, ite, yte, names = P.build_label_set(train, test, min_support=3)
        self.assertEqual(names, ["a", "b"])
        self.assertEqual(len(itr), 10)                                     # the single 'c' row is dropped
        self.assertEqual(ytr.tolist().count(0), 7)
        self.assertEqual(ite, [0, 1, 4])                                   # the test rows of 'c' and the unseen 'd' are dropped
        self.assertEqual(yte.tolist(), [0, 1, 0])

    def test_everything_dropped_gives_empty_sets(self):
        itr, ytr, ite, yte, names = P.build_label_set(["a", "b"], ["a"], min_support=5)
        self.assertEqual((itr, ite, names), ([], [], []))

    def test_majority_accuracy(self):
        self.assertAlmostEqual(P.majority_accuracy(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1, 1])), 0.25)


class TestShots(unittest.TestCase):

    def test_subsample_takes_up_to_k_per_class_and_is_deterministic(self):
        y = torch.tensor([0] * 10 + [1] * 3 + [2] * 6)
        sel = P.subsample_per_class(y, 4, seed=1)
        self.assertEqual(sel, sorted(sel))
        counts = torch.bincount(y[sel]).tolist()
        self.assertEqual(counts, [4, 3, 4])                                 # a class with fewer than k keeps all it has
        self.assertEqual(sel, P.subsample_per_class(y, 4, seed=1))
        self.assertNotEqual(sel, P.subsample_per_class(y, 4, seed=2))

    def test_parse_shots(self):
        self.assertEqual(P.parse_shots(""), [])
        self.assertEqual(P.parse_shots("10, 50"), [10, 50])
        for bad in ("0", "-3", "x"):
            with self.assertRaises(ValueError, msg=bad):
                P.parse_shots(bad)


class TestReadoutsMatchProbeLinear(unittest.TestCase):
    """The device-aware kNN / linear readouts must be the same algorithm as probe_linear's (so the cifar10 rows still reproduce the earlier table)."""

    def test_same_numbers_as_probe_linear_on_the_cpu(self):
        import probe_linear as PL
        g = torch.Generator().manual_seed(3)
        xtr, xte = torch.randn(200, 24, generator=g), torch.randn(60, 24, generator=g)
        w = torch.randn(24, 5, generator=g)
        ytr, yte = (xtr @ w).argmax(1), (xte @ w).argmax(1)
        self.assertEqual(P.knn_acc(xtr, ytr, xte, yte, n_cls=5), PL.knn_acc(xtr, ytr, xte, yte, n_cls=5))
        self.assertAlmostEqual(P.linear_acc(xtr, ytr, xte, yte, n_cls=5), PL.linear_acc(xtr, ytr, xte, yte, n_cls=5), places=6)
        self.assertGreater(P.linear_acc(xtr, ytr, xte, yte, n_cls=5), 0.8)

    def test_preprocessing_cache_is_exactly_the_float_pipeline(self):
        import enc_pre
        from PIL import Image
        img = Image.new("RGB", (40, 30), (12, 200, 99))
        img.putpixel((3, 4), (255, 0, 17))
        pixels = P.preprocess([img], 32)
        self.assertEqual(pixels.dtype, torch.uint8)
        self.assertTrue(torch.equal(pixels[0].float() / 255.0, enc_pre._load_image_tensor(img, 32)))

    def test_extract_with_and_without_the_cache_agree(self):
        class Enc(torch.nn.Module):
            num_registers = 2

            def forward(self, x, crop_type="global", return_all_tokens=True):
                b = x.size(0)
                return torch.cat([x.mean((1, 2, 3)).view(b, 1, 1).expand(b, 1, 8), x.flatten(2).mean(2).unsqueeze(1).expand(b, 5, 3).repeat(1, 1, 3)[:, :, :8]], dim=1)
        enc = Enc().eval()
        imgs, _, _ = P.make_synthetic("charts", 2, seed=1)
        a = P.extract(enc, imgs, "cpu", 32)
        b = P.extract(enc, imgs, "cpu", 32, pixels=P.preprocess(imgs, 32))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


class TestSizesAndGains(unittest.TestCase):

    def test_parse_sizes(self):
        self.assertEqual(P.parse_sizes("128,224"), [128, 224])
        self.assertEqual(P.parse_sizes(" 64 "), [64])
        for bad in ("", "abc", "8", "4096", ","):
            with self.assertRaises(ValueError, msg=bad):
                P.parse_sizes(bad)

    def test_gain_table(self):
        res = {(224, "init", "charts"): {"cls_lin": 0.30, "patch_lin": 0.25},
               (224, "enc", "charts"): {"cls_lin": 0.55, "patch_lin": 0.40},
               (224, "init", "cifar10"): {"cls_lin": 0.40, "patch_lin": 0.40},
               (224, "enc", "cifar10"): {"cls_lin": 0.75, "patch_lin": 0.70},
               (128, "enc", "charts"): {"cls_lin": 0.5, "patch_lin": 0.5}}          # no init row at 128: skipped
        rows = {(s, e, t, c): g for s, e, t, c, v, g in P.summarize_gains(res)}
        self.assertAlmostEqual(rows[(224, "enc", "charts", "cls_lin")], 0.25)
        self.assertAlmostEqual(rows[(224, "enc", "cifar10", "patch_lin")], 0.30)
        self.assertNotIn((128, "enc", "charts", "cls_lin"), rows)
        self.assertEqual(len(rows), 4)


class FakeImage:
    def __init__(self, tag):
        self.tag = tag

    def convert(self, mode):
        return self


def fake_datasets_module(rows_by_split):
    mod = types.ModuleType("datasets")

    def load_dataset(name, split=None, streaming=False, **kw):
        assert name == P.SCIENCEQA_HF and streaming
        return iter(rows_by_split[split])
    mod.load_dataset = load_dataset
    return mod


class TestScienceQA(unittest.TestCase):

    def setUp(self):
        self._saved = sys.modules.get("datasets")
        rows = []
        for i in range(60):
            rows.append({"image": FakeImage(f"t{i}") if i % 4 else None, "subject": "natural science" if i % 2 else "social science",
                         "topic": ["physics", "geography", "biology"][i % 3], "category": f"cat{i % 5}", "question": "q"})
        test = [{"image": FakeImage(f"x{i}"), "subject": "natural science" if i % 2 else "social science",
                 "topic": ["physics", "geography", "biology"][i % 3], "category": f"cat{i % 5}"} for i in range(30)]
        sys.modules["datasets"] = fake_datasets_module({"train": rows, "test": test})

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = self._saved

    def test_only_rows_with_an_image_are_used_and_the_draw_is_deterministic(self):
        a = P.load_scienceqa_rows("train", 10, seed=1)
        b = P.load_scienceqa_rows("train", 10, seed=1)
        self.assertEqual(len(a), 10)
        self.assertEqual([r["image"].tag for r in a], [r["image"].tag for r in b])
        self.assertTrue(all(r["image"] is not None for r in a))
        c = P.load_scienceqa_rows("train", 10, seed=2)
        self.assertNotEqual([r["image"].tag for r in a], [r["image"].tag for r in c])

    def test_pool_has_the_three_label_sets(self):
        pool = P.scienceqa_pool(30, 20, seed=0, min_support=3)
        self.assertEqual(set(pool.label_sets), {"scienceqa_subject", "scienceqa_topic", "scienceqa_category"})
        itr, ytr, ite, yte, names = pool.label_sets["scienceqa_topic"]
        self.assertEqual(names, ["biology", "geography", "physics"])
        self.assertEqual(len(itr), len(ytr))
        self.assertEqual(len(pool.train_imgs), 30)


class TestCli(unittest.TestCase):

    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(HERE, "tools/probe_domain.py"), *args], capture_output=True, text=True, cwd=HERE)

    def test_unknown_task_and_bad_sizes_are_refused(self):
        r = self.run_cli("--tasks", "donuts", "init")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown task", r.stderr)
        r = self.run_cli("--tasks", "charts", "--sizes", "2", "init")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--sizes", r.stderr)
        r = self.run_cli("--tasks", "cifar10", "init")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--cifar", r.stderr)

    def test_end_to_end_on_a_random_encoder(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            r = self.run_cli("--tasks", "charts,geometry", "--sizes", "64", "--n-train", "24", "--n-test", "12", "--out", out, "init")
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertIn("charts: 24 train / 12 test images, 6 classes, chance 0.167", r.stdout)
            self.assertIn("geometry @ 64", r.stdout)
            blob = json.load(open(out))
            self.assertEqual(set(blob["results"]), {"64|init|charts", "64|init|geometry"})
            for v in blob["results"].values():
                self.assertEqual(set(v), {"cls_knn", "cls_lin", "patch_knn", "patch_lin"})
                self.assertTrue(all(0.0 <= x <= 1.0 for x in v.values()))
            self.assertIn("gain over init", r.stdout)                      # printed because an init row is present (no rows to show: init only)

    def test_max_minutes_writes_a_partial_result_and_prints_timings(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            r = self.run_cli("--tasks", "charts", "--sizes", "64", "--n-train", "12", "--n-test", "6", "--max-minutes", "0.00001", "--out", out, "init", "init")
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertIn("--max-minutes", r.stdout)
            blob = json.load(open(out))
            self.assertTrue(blob["partial"])
            self.assertEqual(blob["results"], {})
            out2 = os.path.join(d, "r2.json")
            r = self.run_cli("--tasks", "charts", "--sizes", "64", "--n-train", "12", "--n-test", "6", "--out", out2, "init")
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertIn("decoded and resized every image to 64 px once", r.stdout)
            self.assertIn("features", r.stdout)
            self.assertFalse(json.load(open(out2))["partial"])

    def test_few_shot_rows_are_added(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            r = self.run_cli("--tasks", "charts", "--sizes", "64", "--n-train", "24", "--n-test", "12", "--shots", "2", "--shot-draws", "2", "--out", out, "init")
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertIn("charts[2-shot] @ 64", r.stdout)
            blob = json.load(open(out))
            self.assertEqual(set(blob["results"]), {"64|init|charts", "64|init|charts[2-shot]"})
            r = self.run_cli("--tasks", "charts", "--shots", "0", "init")
            self.assertNotEqual(r.returncode, 0)


class TestLauncher(unittest.TestCase):
    """tools/probe_domain.sh in a sandbox with a stand-in python and `module`; nothing real is touched."""

    FAKE = "#!/bin/bash\necho \"ARGS=$*\" >> \"$FAKE_LOG\"\nexit ${FAKE_EXIT:-0}\n"

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pd_")
        self.proj, self.env_bin, self.stub = (os.path.join(self.tmp, n) for n in ("proj", "envbin", "stub"))
        for d in (os.path.join(self.proj, "weights"), self.env_bin, self.stub, os.path.join(self.tmp, "cifar")):
            os.makedirs(d)
        for name in ("vision_ssl_pretrain_encoder_latest_epoch_0000_batch_0100000.pt", "vision_gram_anchor_encoder_latest_epoch_0000_batch_0050000.pt",
                     "vision_hires_adapt_encoder_latest_epoch_0000_batch_0010000.pt", "image_encoder_best_epoch_0002_complete_valLoss1.4979.pt"):
            open(os.path.join(self.proj, "weights", name), "w").close()
        for path, text in ((os.path.join(self.env_bin, "python"), self.FAKE), (os.path.join(self.stub, "module"), "#!/bin/bash\nexit 0\n")):
            with open(path, "w") as f:
                f.write(text)
            os.chmod(path, 0o755)
        self.log = os.path.join(self.tmp, "fake.log")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_sh(self, args=(), **env_extra):
        env = {k: v for k, v in os.environ.items() if k not in ("SIZES", "PROBE_OUT", "CIFAR", "FAKE_EXIT")}
        env.update({"PATH": self.stub + os.pathsep + env["PATH"], "PROJECT_DIR": self.proj, "ENV_BIN": self.env_bin, "CLUSTER_SCRATCH": self.tmp, "CONDA_ENVS": self.tmp, "FAKE_LOG": self.log,
                    "CIFAR": os.path.join(self.tmp, "cifar")})
        env.update(env_extra)
        return subprocess.run(["bash", os.path.join(HERE, "tools/probe_domain.sh"), *args], cwd=self.tmp, env=env, capture_output=True, text=True)

    def calls(self):
        return open(self.log).read().splitlines() if os.path.exists(self.log) else []

    def test_default_encoders_and_options(self):
        r = self.run_sh()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        (line,) = self.calls()
        self.assertIn("-u tools/probe_domain.py --tasks charts,geometry,scienceqa,cifar10 --cifar", line)
        self.assertIn("--sizes 224,128 --shots 10,50 --device cuda --max-minutes 200", line)
        self.assertIn("--out probe_domain_results.json init weights/vision_ssl_pretrain_encoder_latest_epoch_0000_batch_0100000.pt "
                      "weights/vision_gram_anchor_encoder_latest_epoch_0000_batch_0050000.pt "
                      "weights/vision_hires_adapt_encoder_latest_epoch_0000_batch_0010000.pt "
                      "weights/image_encoder_best_epoch_0002_complete_valLoss1.4979.pt", line)

    def test_your_own_encoders_and_overrides(self):
        extra = os.path.join(self.proj, "weights", "mine.pt")
        open(extra, "w").close()
        r = self.run_sh([extra], SIZES="224", PROBE_OUT="b.json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        (line,) = self.calls()
        self.assertIn("--sizes 224", line)
        self.assertTrue(line.endswith(f"--out b.json init {extra}"), line)

    def test_missing_files_stop_it_before_anything_runs(self):
        os.remove(os.path.join(self.proj, "weights", "vision_gram_anchor_encoder_latest_epoch_0000_batch_0050000.pt"))
        r = self.run_sh()
        self.assertEqual(r.returncode, 2)
        self.assertIn("MISSING: weights/vision_gram_anchor_encoder", r.stdout)
        self.assertEqual(self.calls(), [])
        r = self.run_sh(CIFAR=os.path.join(self.tmp, "nope"))
        self.assertEqual(r.returncode, 2)

    def test_exit_status_is_the_probes(self):
        self.assertEqual(self.run_sh(FAKE_EXIT="3").returncode, 3)


if __name__ == "__main__":
    unittest.main()
