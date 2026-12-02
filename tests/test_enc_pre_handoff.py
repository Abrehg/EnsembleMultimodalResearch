"""
Tests for the SSL phase handoff in enc_pre.py (CHANGELOG_enc_pre.md, Round 26).

Chain_1 of 2026-10-17 (job 4874501) finished the 100,000-iteration pretraining, deleted the pretraining's resumable wrapper, and only then
started Gram anchoring, which looked for that wrapper, printed a warning and trained for 45 hours from random weights; high-resolution
adaptation did the same to the Gram-anchoring wrapper. These tests check that each phase now starts from its predecessor, that a missing
predecessor is an error, and that a wrapper is deleted only after its successor has finished.
Everything runs in temporary folders (enc_pre.WEIGHTS_DIR is patched); the project's weights/ is compared before and after.
    <environment with torch> test_enc_pre_handoff.py -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import enc_pre  # noqa: E402


def _real_weights():
    w = os.path.join(HERE, "weights")
    return sorted(os.listdir(w)) if os.path.isdir(w) else []


_BEFORE = _real_weights()


def tearDownModule():
    assert _real_weights() == _BEFORE, "a test changed the project's weights/"


class TinyEncoder(nn.Module):
    """Stands in for the vision encoder: same interface save_ssl_checkpoint needs (store_weights)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def store_weights(self, directory, filename):
        torch.save(self.state_dict(), os.path.join(directory, filename))


class TinyStudent(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = TinyEncoder()
        self.dino_head = nn.Linear(4, 3)
        self.ibot_head = nn.Linear(4, 3)


def make_pair(seed):
    student = TinyStudent(seed)
    return student, enc_pre.EMATeacher(student.encoder, student.dino_head, student.ibot_head, 0.9)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


class WeightsDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="enc_handoff_")
        p = mock.patch.object(enc_pre, "WEIGHTS_DIR", self.tmp)
        p.start()
        self.addCleanup(p.stop)
        self._saved_env = os.environ.pop("ENC_PRE_ALLOW_RANDOM_INIT", None)
        self.addCleanup(lambda: os.environ.__setitem__("ENC_PRE_ALLOW_RANDOM_INIT", self._saved_env) if self._saved_env is not None
                        else os.environ.pop("ENC_PRE_ALLOW_RANDOM_INIT", None))

    def files(self):
        return sorted(os.listdir(self.tmp))

    def has(self, fragment):
        return any(fragment in f for f in self.files())

    def save_phase(self, prefix, seed, iteration):
        student, teacher = make_pair(seed)
        opt = torch.optim.SGD(student.parameters(), lr=0.1)
        enc_pre.save_ssl_checkpoint(prefix, student, teacher, opt, iteration, float("inf"))
        return student, teacher


class TestInitFromPredecessor(WeightsDirCase):
    def test_gram_anchor_starts_from_the_pretraining_checkpoint(self):
        trained_student, trained_teacher = self.save_phase("vision_ssl_pretrain", seed=1, iteration=100000)
        student, teacher = make_pair(seed=2)
        self.assertFalse(same(student, trained_student))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            loaded = enc_pre.init_ssl_phase_from_predecessor("vision_gram_anchor", student, teacher, "cpu", main=True)
        self.assertTrue(loaded)
        self.assertTrue(same(student, trained_student))
        self.assertTrue(same(teacher.encoder, trained_teacher.encoder))
        self.assertIn("initialised from 'vision_ssl_pretrain'", out.getvalue())

    def test_the_first_phase_has_no_predecessor(self):
        student, teacher = make_pair(seed=3)
        self.assertFalse(enc_pre.init_ssl_phase_from_predecessor("vision_ssl_pretrain", student, teacher, "cpu", main=True))
        self.assertEqual(self.files(), [])

    def test_a_missing_predecessor_is_an_error(self):
        student, teacher = make_pair(seed=4)
        for phase, prev in (("vision_gram_anchor", "vision_ssl_pretrain"), ("vision_hires_adapt", "vision_gram_anchor")):
            with self.assertRaises(RuntimeError) as cm:
                enc_pre.init_ssl_phase_from_predecessor(phase, student, teacher, "cpu", main=True)
            self.assertIn(prev, str(cm.exception))
            self.assertIn("ENC_PRE_ALLOW_RANDOM_INIT", str(cm.exception))

    def test_an_encoder_only_file_is_not_enough(self):
        self.save_phase("vision_ssl_pretrain", seed=5, iteration=100000)
        for f in self.files():
            if "_wrapper_" in f:
                os.remove(os.path.join(self.tmp, f))
        self.assertTrue(self.has("vision_ssl_pretrain_encoder_latest"))
        student, teacher = make_pair(seed=6)
        with self.assertRaises(RuntimeError):
            enc_pre.init_ssl_phase_from_predecessor("vision_gram_anchor", student, teacher, "cpu", main=True)

    def test_random_start_is_possible_on_request_and_says_so(self):
        os.environ["ENC_PRE_ALLOW_RANDOM_INIT"] = "1"
        student, teacher = make_pair(seed=7)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            loaded = enc_pre.init_ssl_phase_from_predecessor("vision_gram_anchor", student, teacher, "cpu", main=True)
        self.assertFalse(loaded)
        self.assertIn("WARNING", out.getvalue())
        self.assertIn("random-init", out.getvalue())


class TestWrapperLifetime(WeightsDirCase):
    """A wrapper is deleted only after the phase that starts from it has finished."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(enc_pre.HYPERPARAMS["ssl"], {"proceed_to_gram_anchoring": True})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.seen = {}

        def fake_run_ssl_training(device, phase_name, target_iters, use_gram=False, global_size_choices=None, local_size_choices=None,
                                  gram_update_every=None, rank=0, world_size=1):
            student, teacher = make_pair(seed={"vision_ssl_pretrain": 11, "vision_gram_anchor": 12, "vision_hires_adapt": 13}[phase_name])
            with contextlib.redirect_stdout(io.StringIO()):
                self.seen[phase_name] = enc_pre.init_ssl_phase_from_predecessor(phase_name, student, teacher, device, main=True)
            opt = torch.optim.SGD(student.parameters(), lr=0.1)
            enc_pre.save_ssl_checkpoint(phase_name, student, teacher, opt, target_iters, float("inf"))

        p = mock.patch.object(enc_pre, "run_ssl_training", fake_run_ssl_training)
        p.start()
        self.addCleanup(p.stop)

    def run_phase(self, fn):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn("cpu", rank=0, world_size=1)

    def test_pretraining_leaves_its_wrapper_for_gram_anchoring(self):
        self.assertTrue(self.run_phase(enc_pre.run_ssl_pretrain_phase))
        self.assertTrue(self.has("vision_ssl_pretrain_wrapper_latest"))
        self.assertTrue(self.has("vision_ssl_pretrain_encoder_latest"))

    def test_the_whole_pipeline_hands_over_phase_by_phase(self):
        self.run_phase(enc_pre.run_ssl_pretrain_phase)
        self.run_phase(enc_pre.run_gram_anchoring_phase)
        self.assertEqual(self.seen["vision_gram_anchor"], True, "Gram anchoring did not start from the pretraining checkpoint")
        self.assertFalse(self.has("vision_ssl_pretrain_wrapper"), "consumed wrapper should go once Gram anchoring has finished")
        self.assertTrue(self.has("vision_gram_anchor_wrapper_latest"), "high-res adaptation still needs it")
        self.run_phase(enc_pre.run_hires_adaptation_phase)
        self.assertEqual(self.seen["vision_hires_adapt"], True, "high-res adaptation did not start from the Gram-anchoring checkpoint")
        self.assertFalse(self.has("_wrapper_"), "no wrapper is left after the last phase")
        for enc in ("vision_ssl_pretrain_encoder_latest", "vision_gram_anchor_encoder_latest", "vision_hires_adapt_encoder_latest"):
            self.assertTrue(self.has(enc), f"{enc} (the reusable result) must survive")

    def test_pretraining_alone_still_pauses_without_deleting(self):
        with mock.patch.dict(enc_pre.HYPERPARAMS["ssl"], {"proceed_to_gram_anchoring": False}):
            self.assertFalse(self.run_phase(enc_pre.run_ssl_pretrain_phase))
        self.assertTrue(self.has("vision_ssl_pretrain_wrapper_latest"))

    def test_gram_anchoring_without_the_pretraining_wrapper_stops(self):
        with self.assertRaises(RuntimeError):
            self.run_phase(enc_pre.run_gram_anchoring_phase)


if __name__ == "__main__":
    unittest.main()
