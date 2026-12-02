"""
Tests for the DINO head change (normalized prototypes) and the two environment
overrides used by the sharpness A/B (ENC_PRE_SHARPNESS_WEIGHT, ENC_PRE_RUN_DIR).

Pure torch, CPU only. Run locally with:
    python test_dino_head.py -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import enc_pre  # noqa: E402  (imports only torch at module level)


def _head(normalize, scale=1.0, out_dim=64, seed=0):
    torch.manual_seed(seed)
    return enc_pre.ProjectionHead(16, 32, 8, out_dim,
                                  normalize_prototypes=normalize, logit_scale=scale)


class TestNormalizedPrototypeHead(unittest.TestCase):

    def test_logits_bounded_by_scale(self):
        head = _head(True, scale=1.0)
        torch.manual_seed(1)
        logits = head(torch.randn(256, 16) * 50)  # large inputs must not blow up
        self.assertLessEqual(logits.abs().max().item(), 1.0 + 1e-5)

    def test_logit_scale_multiplies_bound(self):
        head = _head(True, scale=5.0)
        logits = head(torch.randn(256, 16))
        self.assertLessEqual(logits.abs().max().item(), 5.0 + 1e-5)

    def test_invariant_to_prototype_norm(self):
        head = _head(True)
        x = torch.randn(8, 16)
        before = head(x)
        with torch.no_grad():
            head.last_layer.weight.mul_(7.0)  # change every prototype's norm
        after = head(x)
        self.assertTrue(torch.allclose(before, after, atol=1e-5))

    def test_matches_cosine_definition(self):
        head = _head(True)
        x = torch.randn(4, 16)
        feat = F.normalize(head.mlp(x), dim=-1)
        expected = feat @ F.normalize(head.last_layer.weight, dim=-1).t()
        self.assertTrue(torch.allclose(head(x), expected, atol=1e-5))

    def test_gradient_reaches_prototypes(self):
        head = _head(True)
        head(torch.randn(4, 16)).sum().backward()
        self.assertIsNotNone(head.last_layer.weight.grad)
        self.assertGreater(head.last_layer.weight.grad.norm().item(), 0.0)


class TestRawHeadUnchanged(unittest.TestCase):
    """iBOT's head (normalize_prototypes=False) must behave exactly as before."""

    def test_raw_head_is_plain_linear(self):
        head = _head(False)
        x = torch.randn(4, 16)
        feat = F.normalize(head.mlp(x), dim=-1)
        self.assertTrue(torch.allclose(head(x), head.last_layer(feat), atol=1e-6))

    def test_raw_head_is_not_bounded(self):
        head = _head(False)
        with torch.no_grad():
            head.last_layer.weight.mul_(10.0)
        self.assertGreater(head(torch.randn(64, 16)).abs().max().item(), 1.0)


class TestBatchPairwiseCosine(unittest.TestCase):

    def test_identical_rows_give_one(self):
        x = torch.randn(1, 32).repeat(16, 1)
        self.assertAlmostEqual(enc_pre.batch_pairwise_cosine(x).item(), 1.0, places=5)

    def test_independent_rows_give_near_zero(self):
        torch.manual_seed(0)
        x = torch.randn(256, 512)
        self.assertLess(abs(enc_pre.batch_pairwise_cosine(x).item()), 0.01)

    def test_matches_brute_force(self):
        torch.manual_seed(1)
        x = torch.randn(6, 8)
        f = F.normalize(x, dim=-1)
        vals = [(f[i] @ f[j]).item() for i in range(6) for j in range(6) if i != j]
        self.assertAlmostEqual(enc_pre.batch_pairwise_cosine(x).item(), sum(vals) / len(vals), places=5)

    def test_single_row_is_zero(self):
        self.assertEqual(enc_pre.batch_pairwise_cosine(torch.randn(1, 8)).item(), 0.0)


class TestEMATeacherBufferSync(unittest.TestCase):
    """The teacher must see the student's BatchNorm running statistics. Before this fix
    update() only averaged parameters(), so the teacher's stats stayed at (mean 0, var 1)."""

    def setUp(self):
        self._saved = os.environ.pop("ENC_PRE_TEACHER_BN_SYNC", None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("ENC_PRE_TEACHER_BN_SYNC", None)
        else:
            os.environ["ENC_PRE_TEACHER_BN_SYNC"] = self._saved

    @staticmethod
    def _modules():
        torch.manual_seed(0)
        enc = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8, momentum=1.0))
        return enc, torch.nn.Linear(8, 4), torch.nn.Linear(8, 4)

    def _teacher(self, enc, dh, ih, momentum=0.9):
        return enc_pre.EMATeacher(enc, dh, ih, momentum)

    def test_buffers_copied_from_student_on_update(self):
        enc, dh, ih = self._modules()
        t = self._teacher(enc, dh, ih)
        enc.train()
        enc(torch.randn(256, 8) * 3 + 5)          # moves the student's running stats
        self.assertFalse(torch.allclose(enc[1].running_mean, torch.zeros(8)))
        t.update(enc, dh, ih)
        self.assertTrue(torch.allclose(t.encoder[1].running_mean, enc[1].running_mean))
        self.assertTrue(torch.allclose(t.encoder[1].running_var, enc[1].running_var))
        self.assertEqual(t.encoder[1].num_batches_tracked.item(), enc[1].num_batches_tracked.item())

    def test_parameters_still_follow_the_ema(self):
        enc, dh, ih = self._modules()
        t = self._teacher(enc, dh, ih, momentum=0.9)
        before = t.encoder[0].weight.detach().clone()
        with torch.no_grad():
            enc[0].weight.add_(1.0)
        t.update(enc, dh, ih)
        expected = 0.9 * before + 0.1 * enc[0].weight.detach()
        self.assertTrue(torch.allclose(t.encoder[0].weight, expected, atol=1e-6))

    def test_switch_off_restores_old_behavior(self):
        os.environ["ENC_PRE_TEACHER_BN_SYNC"] = "0"
        enc, dh, ih = self._modules()
        t = self._teacher(enc, dh, ih)
        enc.train()
        enc(torch.randn(256, 8) * 3 + 5)
        t.update(enc, dh, ih)
        self.assertTrue(torch.allclose(t.encoder[1].running_mean, torch.zeros(8)))

    def test_teacher_eval_output_matches_student_train_output_after_sync(self):
        enc, dh, ih = self._modules()
        t = self._teacher(enc, dh, ih, momentum=0.0)   # momentum 0: teacher parameters become the student's
        x = torch.randn(4096, 8) * 2 + 7
        enc.train()
        student_out = enc(x).detach()                  # BN momentum 1.0: running stats = this batch's
        t.update(enc, dh, ih)
        with torch.no_grad():
            teacher_out = t.encoder(x)
        self.assertTrue(torch.allclose(student_out, teacher_out, atol=1e-2))

    def test_without_sync_teacher_output_differs_from_student(self):
        os.environ["ENC_PRE_TEACHER_BN_SYNC"] = "0"
        enc, dh, ih = self._modules()
        t = self._teacher(enc, dh, ih, momentum=0.0)
        x = torch.randn(4096, 8) * 2 + 7
        enc.train()
        student_out = enc(x).detach()
        t.update(enc, dh, ih)
        with torch.no_grad():
            teacher_out = t.encoder(x)
        self.assertGreater((student_out - teacher_out).abs().max().item(), 0.5)


class TestConfigDefaults(unittest.TestCase):

    def test_dino_head_is_normalized_by_default(self):
        self.assertTrue(enc_pre.HYPERPARAMS["ssl"]["dino_normalize_prototypes"])
        self.assertEqual(enc_pre.HYPERPARAMS["ssl"]["dino_logit_scale"], 1.0)

    def test_sharpness_default_is_zero(self):
        # Changed from 0.5 in Round 17: with the teacher BatchNorm fix, 0.5 stalls learning.
        self.assertEqual(enc_pre.HYPERPARAMS["ssl"]["sharpness_weight"], 0.0)


def _run_enc_pre_probe(env_overrides, snippet):
    """Import enc_pre in a fresh interpreter with the given environment and run
    `snippet` (which may read enc_pre's module globals). Returns stdout."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ENC_PRE_")}
    env.update(env_overrides)
    code = "import enc_pre\n" + snippet
    out = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


class TestEnvOverrides(unittest.TestCase):

    def test_sharpness_weight_override(self):
        out = _run_enc_pre_probe({"ENC_PRE_SHARPNESS_WEIGHT": "0.0"},
                                 "print(enc_pre.HYPERPARAMS['ssl']['sharpness_weight'])")
        self.assertEqual(float(out.splitlines()[-1]), 0.0)

    def test_run_dir_isolates_weights_and_progress(self):
        with tempfile.TemporaryDirectory() as run_dir:
            out = _run_enc_pre_probe(
                {"ENC_PRE_RUN_DIR": run_dir},
                "print(enc_pre.WEIGHTS_DIR); print(enc_pre.PROGRESS_PATH); "
                "print(enc_pre.SSL_PROGRESS_PATH)")
            weights, progress, ssl_progress = out.splitlines()[-3:]
            self.assertEqual(os.path.realpath(weights), os.path.realpath(os.path.join(run_dir, "weights")))
            self.assertEqual(os.path.realpath(progress), os.path.realpath(os.path.join(run_dir, "enc_pre_progress.json")))
            self.assertEqual(os.path.realpath(ssl_progress), os.path.realpath(os.path.join(run_dir, "vision_ssl_progress.json")))
            # Nothing under the main project's weights dir may be touched by an arm.
            self.assertFalse(os.path.realpath(weights).startswith(os.path.realpath(os.path.join(HERE, "weights"))))

    def test_run_dir_seeds_progress_from_main(self):
        main = os.path.join(HERE, "enc_pre_progress.json")
        if not os.path.isfile(main):
            self.skipTest("no main enc_pre_progress.json in this checkout")
        with tempfile.TemporaryDirectory() as run_dir:
            _run_enc_pre_probe({"ENC_PRE_RUN_DIR": run_dir}, "pass")
            seeded = os.path.join(run_dir, "enc_pre_progress.json")
            with open(main) as f1, open(seeded) as f2:
                self.assertEqual(json.load(f1), json.load(f2))

    def test_sinkhorn_eps_override(self):
        out = _run_enc_pre_probe({"ENC_PRE_SINKHORN_EPS": "0.02"},
                                 "print(enc_pre.HYPERPARAMS['ssl']['sinkhorn_epsilon'])")
        self.assertEqual(float(out.splitlines()[-1]), 0.02)

    def test_sinkhorn_eps_default(self):
        self.assertEqual(enc_pre.HYPERPARAMS["ssl"]["sinkhorn_epsilon"], 0.05)

    def test_no_run_dir_keeps_main_paths(self):
        out = _run_enc_pre_probe({}, "print(enc_pre.WEIGHTS_DIR); print(enc_pre.SSL_PROGRESS_PATH)")
        weights, ssl_progress = out.splitlines()[-2:]
        self.assertEqual(os.path.realpath(weights), os.path.realpath(os.path.join(HERE, "weights")))
        self.assertEqual(os.path.realpath(ssl_progress), os.path.realpath(os.path.join(HERE, "vision_ssl_progress.json")))


if __name__ == "__main__":
    unittest.main()
