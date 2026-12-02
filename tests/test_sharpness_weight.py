"""
Unit tests for dino_sharpness_loss (enc_pre.py) -- the intra-sample entropy
term weighted by HYPERPARAMS["ssl"]["sharpness_weight"].

Pure torch, CPU only, no dataset or checkpoint needed. Run locally with:
    python test_sharpness_weight.py -v

What these pin down:
- the degenerate uniform point reports log(K), the same ceiling `dino` sat at
  (enc_pre_slurm-4795027), so a plateau at that value is detectable here;
- a confidently peaked student reports near-zero entropy (the target state);
- the gradient at the uniform point is nonzero and one descent step lowers the
  loss, so the term can escape the degenerate point rather than stall on it;
- student_temp is applied before the softmax, matching dino_loss;
- crops are averaged, not summed, so sharpness_weight keeps its scale.

Whether sharpness_weight=0.5 is the right value is NOT decided here. That is
the cluster A/B in test_sharpness_weight.sh (resume from batch 92000,
sharpness_weight 0 vs 0.5).
"""
import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import enc_pre  # noqa: E402  (imports only torch at module level)

K = 8192
CFG = {"student_temp": 0.1}


class TestDinoSharpnessLoss(unittest.TestCase):

    def test_uniform_logits_hit_log_k_ceiling(self):
        logits = torch.zeros(16, K)
        loss = enc_pre.dino_sharpness_loss([logits], CFG)
        self.assertAlmostEqual(loss.item(), math.log(K), places=3)

    def test_peaked_logits_are_near_zero_entropy(self):
        logits = torch.zeros(16, K)
        logits[:, 0] = 50.0  # one dominant prototype per sample
        loss = enc_pre.dino_sharpness_loss([logits], CFG)
        self.assertLess(loss.item(), 1e-3)

    def test_matches_direct_entropy_at_student_temp(self):
        torch.manual_seed(0)
        logits = torch.randn(8, K)
        loss = enc_pre.dino_sharpness_loss([logits], CFG)
        p = F.softmax(logits / CFG["student_temp"], dim=-1)
        expected = -(p * p.log()).sum(dim=-1).mean()
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)

    def test_gradient_nonzero_at_uniform_point(self):
        logits = (torch.zeros(16, K) + 1e-3 * torch.randn(16, K)).requires_grad_(True)
        enc_pre.dino_sharpness_loss([logits], CFG).backward()
        gnorm = logits.grad.norm().item()
        self.assertGreater(gnorm, 0.0)

    def test_one_descent_step_lowers_loss_from_uniform(self):
        # float64 and a larger step: at std 1e-3 the per-step drop (~1e-7) is
        # below float32 resolution of a value near 9.01, so the float32 version
        # of this check reads rounding noise. std 1e-2 with lr 100 gives a drop
        # of ~8e-4, measurable in float64.
        torch.manual_seed(1)
        logits = (1e-2 * torch.randn(16, K, dtype=torch.float64)).requires_grad_(True)
        before = enc_pre.dino_sharpness_loss([logits], CFG)
        before.backward()
        with torch.no_grad():
            logits -= 100.0 * logits.grad
        after = enc_pre.dino_sharpness_loss([logits.detach()], CFG)
        self.assertLess(after.item(), before.item() - 1e-4)

    def test_crops_are_averaged_not_summed(self):
        torch.manual_seed(2)
        a = torch.randn(8, K)
        b = torch.zeros(8, K)
        one = enc_pre.dino_sharpness_loss([a], CFG).item()
        two = enc_pre.dino_sharpness_loss([a, b], CFG).item()
        ent_b = enc_pre.dino_sharpness_loss([b], CFG).item()
        self.assertAlmostEqual(two, (one + ent_b) / 2, places=5)

    def test_zero_weight_removes_term_from_total(self):
        # ssl_train_step combines terms as: loss = ... + sharpness_weight * l_sharp.
        # This checks the arithmetic the training loop relies on: with weight 0 the
        # gradient reaching the logits from the sharpness term is exactly zero.
        logits = (1e-3 * torch.randn(8, K)).requires_grad_(True)
        l_sharp = enc_pre.dino_sharpness_loss([logits], CFG)
        (0.0 * l_sharp).backward()
        self.assertTrue(torch.all(logits.grad == 0).item())


if __name__ == "__main__":
    unittest.main()
