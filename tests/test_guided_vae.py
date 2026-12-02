"""
Tests for the guided VAE of arm B (CHANGELOG_reasoning_to_text.md Round 10): the ReGuLaR-style prior N(g(f_k), I) from the frozen text-encoder feature of the k-th segment of the worked
solution, in models/Experts/Reasoning.py. The unguided VAE must be exactly what it was (the original N(0, I) KL, the same parameters), the guided KL must equal its formula, a step
without a segment must have no KL, the guide lives for one call only, and the prior adapter must receive gradient. Small CPU models.
    <environment with torch> test_guided_vae.py -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from models.Experts.Reasoning import ReasoningExpert, ReasoningVAE  # noqa: E402

D = 32


class TestVae(unittest.TestCase):
    def test_the_unguided_vae_is_unchanged(self):
        torch.manual_seed(0)
        v = ReasoningVAE(D)
        self.assertFalse(v.guided)
        self.assertFalse(any("prior_adapter" in k for k in v.state_dict()))
        h = torch.randn(2, 5, D)
        v.eval()
        feat, kl = v(h)
        mu = v.mu_proj(v.encoder(h.mean(1)))
        logvar = v.logvar_proj(v.encoder(h.mean(1))).clamp(-10, 10)
        expected = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
        self.assertAlmostEqual(float(kl), float(expected), places=5)
        self.assertEqual(tuple(feat.shape), (2, 1, D))
        # a prior given to an unguided VAE is ignored
        _, kl2 = v(h, prior_feat=torch.randn(2, D), kl_mode="guided")
        self.assertAlmostEqual(float(kl2), float(expected), places=5)

    def test_the_guided_kl_is_the_formula_and_none_is_zero(self):
        torch.manual_seed(1)
        v = ReasoningVAE(D, guided=True).eval()
        h, f = torch.randn(1, 4, D), torch.randn(1, D)
        _, kl = v(h, prior_feat=f, kl_mode="guided")
        enc = v.encoder(h.mean(1))
        mu, logvar = v.mu_proj(enc), v.logvar_proj(enc).clamp(-10, 10)
        zhat = v.prior_adapter(f)
        manual = 0.5 * (logvar.exp() + (mu - zhat) ** 2 - 1 - logvar).sum(-1).mean()
        self.assertAlmostEqual(float(kl), float(manual), places=4)
        _, kl_std = v(h)                                                   # no prior given: the standard KL
        self.assertNotAlmostEqual(float(kl), float(kl_std), places=3)
        _, kl_none = v(h, kl_mode="none")
        self.assertEqual(float(kl_none), 0.0)
        # the KL is zero when the posterior is the prior (mu = zhat, sigma = 1)
        with torch.no_grad():
            v.mu_proj.weight.zero_(); v.mu_proj.bias.copy_(zhat[0])
            v.logvar_proj.weight.zero_(); v.logvar_proj.bias.zero_()
        _, kl0 = v(h, prior_feat=f, kl_mode="guided")
        self.assertAlmostEqual(float(kl0), 0.0, places=4)

    def test_the_adapter_and_the_posterior_receive_gradient_from_the_guided_kl(self):
        torch.manual_seed(2)
        v = ReasoningVAE(D, guided=True).train()
        h, f = torch.randn(1, 4, D, requires_grad=True), torch.randn(1, D)
        _, kl = v(h, prior_feat=f, kl_mode="guided")
        kl.backward()
        self.assertGreater(float(v.prior_adapter[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(v.mu_proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(h.grad.abs().sum()), 0.0)


class TestExpert(unittest.TestCase):
    def make(self, guided=True, steps=4):
        torch.manual_seed(3)
        e = ReasoningExpert(d_model=D, nhead=4, dim_feedforward=64, dropout=0.0, max_steps=steps)
        e.set_vae(ReasoningVAE(D, guided=guided))
        e.train()
        return e

    def test_steps_with_a_segment_use_the_guided_kl_and_steps_beyond_it_have_none(self):
        e = self.make(steps=4)
        modes = []
        orig = e.vae.forward

        def spy(h, prior_feat=None, kl_mode="std"):
            modes.append((kl_mode, None if prior_feat is None else tuple(prior_feat.shape)))
            return orig(h, prior_feat=prior_feat, kl_mode=kl_mode)
        e.vae.forward = spy
        state = torch.randn(1, 6, D)
        e.act.epsilon = -1.0                                               # never halt early: all 4 steps run
        e.set_guide(torch.randn(1, 2, D))                                  # a solution of 2 segments
        e(state)
        self.assertEqual([m[0] for m in modes], ["guided", "guided", "none", "none"])
        self.assertEqual(modes[0][1], (1, D))
        self.assertIsNotNone(e.last_kl_loss_raw)

    def test_the_guide_is_for_one_call_only_when_cleared_and_no_guide_means_the_standard_kl(self):
        e = self.make(steps=3)
        modes = []
        orig = e.vae.forward
        e.vae.forward = lambda h, prior_feat=None, kl_mode="std": (modes.append(kl_mode), orig(h, prior_feat=prior_feat, kl_mode=kl_mode))[1]
        e.act.epsilon = -1.0
        e.set_guide(torch.randn(1, 3, D))
        e(torch.randn(1, 6, D))
        e.set_guide(None)
        e(torch.randn(1, 6, D))                                            # inference or a row without a solution
        self.assertEqual(modes, ["guided"] * 3 + ["std"] * 3)

    def test_an_unguided_vae_ignores_a_guide_and_the_original_call_is_unchanged(self):
        e = self.make(guided=False, steps=2)
        calls = []
        orig = e.vae.forward
        e.vae.forward = lambda h, *a, **k: (calls.append((a, k)), orig(h))[1]
        e.act.epsilon = -1.0
        e.set_guide(torch.randn(1, 2, D))
        e(torch.randn(1, 6, D))
        self.assertTrue(all(a == () and k == {} for a, k in calls))        # called exactly as before: vae(h)

    def test_the_guided_kl_trains_the_posterior_toward_the_segments(self):
        """A few steps on the guided KL alone move the posterior mean toward the adapter's prior mean: the mean squared distance falls."""
        e = self.make(steps=2)
        e.act.epsilon = -1.0
        f = torch.randn(1, 2, D)
        state = torch.randn(1, 6, D)
        opt = torch.optim.Adam(e.parameters(), lr=3e-3)

        def dist():
            with torch.no_grad():
                h = state
                v = e.vae
                enc = v.encoder(h.mean(1))
                return float(((v.mu_proj(enc) - v.prior_adapter(f[:, 0])) ** 2).mean())
        before = dist()
        for _ in range(150):
            e.set_guide(f)
            opt.zero_grad()
            e(state)
            e.last_kl_loss_raw.backward()
            opt.step()
        self.assertLess(dist(), before * 0.5)


class TestScript(unittest.TestCase):
    """split_segments lives in reasoning_to_text.py, which reads its environment at import: a child process would be needed for the whole module; the function itself is pure, so its
    source is exec'd here."""

    @classmethod
    def setUpClass(cls):
        import re
        src = open(os.path.join(ROOT, "reasoning_to_text.py"), encoding="utf-8").read()
        i = src.index("def split_segments(text, k):")
        j = src.index("@torch.no_grad()\ndef segment_features", i)
        ns = {"re": re}
        exec(src[i:j], ns)
        cls.split = staticmethod(ns["split_segments"])

    def test_segments(self):
        text = "First we add 3 and 4. That gives 7.\nThen we multiply by 2: 14. So the answer is 14. Check: 14 / 2 = 7. Done."
        segs = self.split(text, 3)
        self.assertEqual(len(segs), 3)
        self.assertEqual(" ".join(segs).replace("  ", " "), " ".join(text.replace("\n", " ").split()))      # nothing lost, order kept
        self.assertEqual(self.split("One sentence only.", 4), ["One sentence only."])
        self.assertEqual(self.split("", 4), [])
        self.assertEqual(self.split("A. B. C.", 4), ["A.", "B.", "C."])
        self.assertLessEqual(len(self.split("x. " * 40, 4)), 4)


if __name__ == "__main__":
    unittest.main()
