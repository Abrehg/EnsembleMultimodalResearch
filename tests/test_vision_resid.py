"""Tests for the context residual scale in models/Encoders/VisionEncoder.py
(ENC_PRE_CONTEXT_RESID_SCALE, see CHANGELOG_VisionEncoder.md).

Run: python -m unittest tests.test_vision_resid -v
"""
import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "models"))
from models.Encoders.VisionEncoder import RoPETransformerEncoder  # noqa: E402


def _enc(resid_scale=None):
    torch.manual_seed(0)
    return RoPETransformerEncoder(d_model=32, nhead=4, dim_feedforward=64, num_layers=2,
                                  resid_scale=resid_scale).eval()


class TestResidScale(unittest.TestCase):

    def setUp(self):
        self._saved = os.environ.pop("ENC_PRE_CONTEXT_RESID_SCALE", None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("ENC_PRE_CONTEXT_RESID_SCALE", None)
        else:
            os.environ["ENC_PRE_CONTEXT_RESID_SCALE"] = self._saved

    def test_default_is_one(self):
        self.assertEqual(_enc().resid_scale, 1.0)

    def test_env_read_when_unset_argument(self):
        os.environ["ENC_PRE_CONTEXT_RESID_SCALE"] = "0.25"
        self.assertEqual(_enc().resid_scale, 0.25)

    def test_explicit_argument_overrides_env(self):
        os.environ["ENC_PRE_CONTEXT_RESID_SCALE"] = "0.25"
        self.assertEqual(_enc(resid_scale=0.5).resid_scale, 0.5)

    def test_state_dict_keys_unchanged(self):
        keys = set(_enc(resid_scale=1.0).state_dict().keys())
        keys_zero = set(_enc(resid_scale=0.0).state_dict().keys())
        self.assertEqual(keys, keys_zero)  # the scale is a float, not a parameter

    def test_zero_scale_is_identity(self):
        enc = _enc(resid_scale=0.0)
        x = torch.randn(2, 10, 32)
        coords = torch.zeros(10, 2)
        with torch.no_grad():
            out = enc(x, coords)
        self.assertTrue(torch.allclose(out, x, atol=1e-6))

    def test_one_matches_unscaled_formula(self):
        # scale 1.0 must reproduce the original block exactly: x + attn(norm1(x)), then x + mlp(norm2(x)).
        enc = _enc(resid_scale=1.0)
        x = torch.randn(2, 10, 32)
        coords = torch.zeros(10, 2)
        with torch.no_grad():
            ref = x
            for layer in enc.layers:
                ref = ref + layer.attn(layer.norm1(ref), coords)
                ref = ref + layer.mlp(layer.norm2(ref))
            out = enc(x, coords)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))

    def test_smaller_scale_moves_less(self):
        x = torch.randn(2, 10, 32)
        coords = torch.zeros(10, 2)
        with torch.no_grad():
            full = (_enc(resid_scale=1.0)(x, coords) - x).norm()
            small = (_enc(resid_scale=0.1)(x, coords) - x).norm()
        self.assertLess(small.item(), full.item())


if __name__ == "__main__":
    unittest.main()
