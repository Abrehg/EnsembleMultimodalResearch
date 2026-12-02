"""
Tests for the opt-in lr decay and appearance augmentation of the vision SSL phase (CHANGELOG_enc_pre.md, Round 19).

Pure torch + PIL, CPU only. Run locally with:
    ~/t2tenv/bin/python test_enc_pre_flags.py -v
"""
import json
import math
import os
import random
import subprocess
import sys
import unittest
from unittest import mock

import torch
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import enc_pre  # noqa: E402  (imports only torch at module level)

CFG = {"n_global_crops": 2, "n_local_crops": 3, "global_crop_size": 32, "local_crop_size": 16,
       "global_crop_scale": (0.32, 1.0), "local_crop_scale": (0.05, 0.32)}


def _image(size=48, seed=0):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size))
    img.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(size * size)])
    return img


def _old_scale(step, w):       # the constant schedule every run so far used
    return (step + 1) / w if w > 0 and step < w else 1.0


class TestLrScale(unittest.TestCase):

    def test_default_is_exactly_the_old_constant_schedule(self):
        for w in (0, 100, 10_000):
            for step in (0, 5, 99, 100, 9_999, 10_000, 44_000, 100_000):
                self.assertEqual(enc_pre.ssl_lr_scale(step, w), _old_scale(step, w))

    def test_cosine_is_flat_until_start_so_a_resume_has_no_jump(self):
        for step in (10_000, 30_000, 44_000):
            self.assertEqual(enc_pre.ssl_lr_scale(step, 10_000, "cosine", 44_000, 100_000, 0.025), 1.0)

    def test_cosine_shape(self):
        f = lambda s: enc_pre.ssl_lr_scale(s, 10_000, "cosine", 44_000, 100_000, 0.025)
        self.assertAlmostEqual(f(72_000), (1 + 0.025) / 2, places=9)               # midpoint
        self.assertAlmostEqual(f(100_000), 0.025, places=9)                         # floor at the end
        self.assertAlmostEqual(f(150_000), 0.025, places=9)                         # held afterwards
        values = [f(s) for s in range(44_000, 100_001, 4_000)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))            # monotone
        self.assertLess(f(44_001), 1.0)

    def test_warmup_and_decay_multiply(self):
        self.assertAlmostEqual(enc_pre.ssl_lr_scale(50, 100, "cosine", 0, 1_000, 0.0),
                               (51 / 100) * (0.5 * (1 + math.cos(math.pi * 50 / 1_000))), places=9)

    def test_check_lr_decay(self):
        enc_pre.check_lr_decay("none", -1, 0)
        enc_pre.check_lr_decay("cosine", 44_000, 100_000)
        with self.assertRaises(ValueError):
            enc_pre.check_lr_decay("cosine", -1, 100_000)           # start is required
        with self.assertRaises(ValueError):
            enc_pre.check_lr_decay("cosine", 100_000, 100_000)      # end must follow start
        with self.assertRaises(ValueError):
            enc_pre.check_lr_decay("linear", 0, 10)


class TestAugmentView(unittest.TestCase):

    def test_crop_mode_returns_the_view_and_draws_no_random_numbers(self):
        img = _image()
        random.seed(123)
        expected = random.random()
        random.seed(123)
        self.assertIs(enc_pre.augment_view(img, "crop", "global1"), img)
        self.assertEqual(random.random(), expected)

    def test_every_mode_and_slot_keeps_size_and_mode(self):
        img = _image()
        for mode in ("light", "dino"):
            for slot in ("global1", "global2", "local"):
                for seed in range(8):
                    random.seed(seed)
                    out = enc_pre.augment_view(img, mode, slot)
                    self.assertEqual((out.size, out.mode), (img.size, "RGB"))

    def test_nothing_fires_when_every_probability_check_fails(self):
        img = _image()
        with mock.patch.object(enc_pre.random, "random", return_value=0.999):
            for slot in ("global2", "local"):       # global1's blur has p=1.0, so it is checked separately
                for mode in ("light", "dino"):
                    out = enc_pre.augment_view(img, mode, slot)
                    self.assertEqual(list(out.getdata()), list(img.getdata()))

    def test_first_global_view_is_always_blurred_in_dino_mode_only(self):
        img = _image()
        with mock.patch.object(enc_pre.random, "random", return_value=0.999), \
                mock.patch.object(enc_pre.random, "uniform", return_value=2.0):      # blur radius 2.0 on noise cannot be a no-op
            self.assertNotEqual(list(enc_pre.augment_view(img, "dino", "global1").getdata()), list(img.getdata()))
            self.assertEqual(list(enc_pre.augment_view(img, "light", "global1").getdata()), list(img.getdata()))

    def test_every_branch_fires_when_probabilities_pass(self):
        img = _image()
        with mock.patch.object(enc_pre.random, "random", return_value=0.0):
            random.seed(1)
            light = enc_pre.augment_view(img, "light", "global2")
            random.seed(1)
            full = enc_pre.augment_view(img, "dino", "global2")
        # random grayscale fires in both: all three channels equal at every pixel
        for out in (light, full):
            self.assertTrue(all(r == g == b for r, g, b in out.getdata()))
        self.assertNotEqual(list(full.getdata()), list(light.getdata()))      # blur and solarize changed it further

    def test_solarize_only_on_the_second_global_view(self):
        import PIL.ImageOps as image_ops
        img = _image()
        with mock.patch.object(enc_pre.random, "random", return_value=0.15):   # < 0.2: solarize fires; blur p=0.1 on global2 does not matter here
            with mock.patch.object(image_ops, "solarize", wraps=image_ops.solarize) as sol:
                enc_pre.augment_view(img, "dino", "local")
                enc_pre.augment_view(img, "dino", "global1")
                self.assertEqual(sol.call_count, 0)
                enc_pre.augment_view(img, "dino", "global2")
                self.assertEqual(sol.call_count, 1)
                enc_pre.augment_view(img, "light", "global2")                  # light mode never solarizes
                self.assertEqual(sol.call_count, 1)

    def test_hue_shift_keeps_gray_pixels_gray_and_changes_colour(self):
        gray = Image.new("RGB", (8, 8), (120, 120, 120))
        self.assertEqual(list(enc_pre._shift_hue(gray, 0.1).getdata()), list(gray.getdata()))
        red = Image.new("RGB", (8, 8), (200, 30, 30))
        self.assertNotEqual(list(enc_pre._shift_hue(red, 0.1).getdata()), list(red.getdata()))

    def test_seeded_runs_are_reproducible(self):
        img = _image()
        random.seed(5)
        a = list(enc_pre.augment_view(img, "dino", "local").getdata())
        random.seed(5)
        b = list(enc_pre.augment_view(img, "dino", "local").getdata())
        self.assertEqual(a, b)


class TestMulticropBatch(unittest.TestCase):

    def test_default_config_is_identical_to_explicit_crop_mode(self):
        images = [_image(seed=i) for i in range(3)]
        random.seed(7)
        g0, l0 = enc_pre.make_multicrop_batch(images, CFG)                      # no "augment" key at all: the old behaviour
        random.seed(7)
        g1, l1 = enc_pre.make_multicrop_batch(images, dict(CFG, augment="crop"))
        random.seed(7)
        g2, l2 = enc_pre.make_multicrop_batch(images, dict(CFG, augment="dino"), augment="crop")   # explicit argument wins
        for a, b, c in zip(g0 + l0, g1 + l1, g2 + l2):
            self.assertTrue(torch.equal(a, b) and torch.equal(a, c))

    def test_shapes_do_not_change_with_augmentation(self):
        images = [_image(seed=i) for i in range(3)]
        for mode in ("light", "dino"):
            random.seed(1)
            g, l = enc_pre.make_multicrop_batch(images, dict(CFG, augment=mode))
            self.assertEqual([tuple(t.shape) for t in g], [(3, 3, 32, 32)] * 2)
            self.assertEqual([tuple(t.shape) for t in l], [(3, 3, 16, 16)] * 3)
            self.assertTrue(all(0.0 <= float(t.min()) and float(t.max()) <= 1.0 for t in g + l))

    def test_augmentation_changes_pixels(self):
        images = [_image(seed=i) for i in range(4)]
        random.seed(3)
        plain, _ = enc_pre.make_multicrop_batch(images, CFG)
        random.seed(3)
        aug, _ = enc_pre.make_multicrop_batch(images, dict(CFG, augment="dino"))
        self.assertFalse(torch.equal(plain[0], aug[0]))


class TestStopAfter(unittest.TestCase):
    """ENC_PRE_STOP_AFTER: stop once a named stage is complete (CHANGELOG_enc_pre.md, Round 21)."""

    DONE_TO_HIRES = ["text_tune", "text_train", "ocr_tune", "ocr_train", "vision_ssl_pretrain", "vision_gram_anchor", "vision_hires_adapt"]

    def test_unset_never_stops(self):
        for stage in enc_pre.STAGES:
            self.assertFalse(enc_pre.stop_before_stage(stage, None, self.DONE_TO_HIRES))
            self.assertFalse(enc_pre.stop_before_stage(stage, "", self.DONE_TO_HIRES))

    def test_stops_before_the_stage_after_a_completed_one(self):
        self.assertTrue(enc_pre.stop_before_stage("image_tune", "vision_hires_adapt", self.DONE_TO_HIRES))
        self.assertTrue(enc_pre.stop_before_stage("image_train", "vision_hires_adapt", self.DONE_TO_HIRES))

    def test_does_not_stop_while_the_named_stage_is_unfinished_or_for_earlier_stages(self):
        unfinished = self.DONE_TO_HIRES[:-1]                                     # hires not complete yet
        self.assertFalse(enc_pre.stop_before_stage("image_tune", "vision_hires_adapt", unfinished))
        self.assertFalse(enc_pre.stop_before_stage("vision_hires_adapt", "vision_hires_adapt", unfinished))   # the stage itself still runs
        self.assertFalse(enc_pre.stop_before_stage("vision_gram_anchor", "vision_hires_adapt", self.DONE_TO_HIRES))

    def test_an_unknown_stage_name_is_refused(self):
        with self.assertRaises(ValueError):
            enc_pre.stop_before_stage("image_tune", "hires", self.DONE_TO_HIRES)


class TestEnvironmentWiring(unittest.TestCase):

    def _hp(self, keys=None, **env):
        keys = keys or ["lr_decay", "lr_decay_start", "lr_decay_end", "lr_min_scale", "augment"]
        code = ("import json, enc_pre; print('JSON' + json.dumps({k: enc_pre.HYPERPARAMS['ssl'][k] for k in %r}))" % (keys,))
        full = {k: v for k, v in os.environ.items() if not k.startswith("ENC_PRE_")}
        full.update(env)
        out = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=full, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        return json.loads(out.stdout.split("JSON", 1)[1])

    def test_defaults_are_off(self):
        self.assertEqual(self._hp(), {"lr_decay": "none", "lr_decay_start": -1, "lr_decay_end": 0, "lr_min_scale": 0.025,
                                      "augment": "crop"})

    GRAM_KEYS = ["proceed_to_gram_anchoring", "gram_anchor_iters", "hires_iters", "target_iters"]

    def test_gram_and_hires_switches_default_to_the_old_behaviour(self):
        self.assertEqual(self._hp(self.GRAM_KEYS), {"proceed_to_gram_anchoring": False, "gram_anchor_iters": 50000,
                                                    "hires_iters": 10000, "target_iters": 200000})

    def test_gram_and_hires_switches_read_the_environment(self):
        hp = self._hp(self.GRAM_KEYS, ENC_PRE_PROCEED_GRAM="1", ENC_PRE_GRAM_ITERS="300", ENC_PRE_HIRES_ITERS="200",
                      ENC_PRE_TARGET_ITERS="100000")
        self.assertEqual(hp, {"proceed_to_gram_anchoring": True, "gram_anchor_iters": 300, "hires_iters": 200, "target_iters": 100000})
        # only the literal "1" turns the gate on
        self.assertFalse(self._hp(["proceed_to_gram_anchoring"], ENC_PRE_PROCEED_GRAM="true")["proceed_to_gram_anchoring"])
        self.assertFalse(self._hp(["proceed_to_gram_anchoring"], ENC_PRE_PROCEED_GRAM="0")["proceed_to_gram_anchoring"])

    def test_env_overrides(self):
        hp = self._hp(ENC_PRE_LR_DECAY="cosine", ENC_PRE_LR_DECAY_START="44000", ENC_PRE_LR_DECAY_END="100000",
                      ENC_PRE_LR_MIN_SCALE="0.05", ENC_PRE_AUGMENT="dino")
        self.assertEqual(hp, {"lr_decay": "cosine", "lr_decay_start": 44000, "lr_decay_end": 100000, "lr_min_scale": 0.05,
                              "augment": "dino"})


if __name__ == "__main__":
    unittest.main()
