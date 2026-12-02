"""
Tests for the label handling of the image tasks of enc_pre.py (CHANGELOG_enc_pre.md, Round 28).

image_tune (job 4884329, 2026-10-22) died in its first trial with a CUDA device-side assertion `t >= 0 && t < n_classes`. Cause, found by reading
the cached ADE20K annotations: the segmentation task shrank the label image with the default (bicubic) resize, which interpolates class ids,
so boundary pixels got ids that name no region and some went past 150 (12 of 3,200 checked rows, up to 160) for a 151-class head. The fix is a
nearest-neighbour resize plus a CPU-side range check in the three classification tasks.
    <environment with torch and PIL> test_enc_pre_image_tasks.py -v
"""
import os
import sys
import unittest

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.pop("ENC_PRE_RUN_DIR", None)
import enc_pre  # noqa: E402


def rgb(n=64):
    return Image.fromarray(np.random.RandomState(0).randint(0, 255, (n, n, 3), dtype="uint8"))


def annotation_with_a_hard_edge(top=150, bottom=0, size=256):
    """A label map with a sharp boundary between the highest class id and the background: the case where interpolation overshoots."""
    a = np.full((size, size), bottom, dtype="uint8")
    a[: size // 2 + 3] = top                       # the boundary does not fall on a block boundary of the 8 x 8 grid
    a[size // 2 - 40: size // 2 - 36] = 149        # a thin stripe of the neighbouring id
    return Image.fromarray(a, mode="L")


class TestCheckLabels(unittest.TestCase):
    def test_in_range_passes_and_is_returned_unchanged(self):
        t = torch.tensor([0, 5, 150])
        self.assertIs(enc_pre.check_labels("t", t, 151), t)

    def test_out_of_range_raises_a_clear_error_on_the_cpu(self):
        for bad in ([151], [-1], [0, 160]):
            with self.assertRaises(ValueError) as cm:
                enc_pre.check_labels("semseg", torch.tensor(bad), 151)
            self.assertIn("semseg", str(cm.exception))
            self.assertIn("outside [0, 151)", str(cm.exception))

    def test_an_ignored_value_is_allowed(self):
        enc_pre.check_labels("t", torch.tensor([0, 255]), 151, ignore=255)


class TestSemSegCollate(unittest.TestCase):
    ctx = {"cfg": {"image_size": 128}, "device": "cpu"}

    def collate(self, annotations):
        rows = [{"image": rgb(), "annotation": a} for a in annotations]
        return enc_pre.SemSegTask().collate(rows, self.ctx)

    def test_labels_stay_inside_the_class_range_and_are_original_ids(self):
        ann = annotation_with_a_hard_edge()
        batch = self.collate([ann])
        seg = batch["seg"]
        self.assertEqual(tuple(seg.shape), (1, 64))
        self.assertLessEqual(int(seg.max()), 150)
        self.assertGreaterEqual(int(seg.min()), 0)
        self.assertTrue(set(seg.unique().tolist()) <= {0, 149, 150}, "only ids that occur in the annotation, no blended ids")

    def test_the_old_default_resize_really_produced_out_of_range_ids(self):
        """Documents the bug: the default resample of this PIL for mode L. If a PIL version stops overshooting, the fix is still correct."""
        ann = annotation_with_a_hard_edge()
        smoothed = np.asarray(ann.resize((8, 8)), dtype="int64")
        if smoothed.max() <= 150 and set(np.unique(smoothed).tolist()) <= {0, 149, 150}:
            self.skipTest("this PIL's default resize does not interpolate mode L images")
        self.assertTrue(smoothed.max() > 150 or not set(np.unique(smoothed).tolist()) <= {0, 149, 150})

    def test_an_annotation_with_an_impossible_id_fails_on_the_cpu_not_in_the_loss(self):
        bad = Image.fromarray(np.full((32, 32), 200, dtype="uint8"), mode="L")
        with self.assertRaises(ValueError):
            self.collate([bad])


class TestOtherTasks(unittest.TestCase):
    ctx = {"cfg": {"image_size": 64}, "device": "cpu"}

    def test_instance_labels_are_checked(self):
        task = enc_pre.InstanceTask()
        ok = task.collate([{"image": rgb(), "label": 999}], self.ctx)
        self.assertEqual(ok["labels"].tolist(), [999])
        with self.assertRaises(ValueError):
            task.collate([{"image": rgb(), "label": 1000}], self.ctx)
        with self.assertRaises(ValueError):
            task.collate([{"image": rgb(), "label": -1}], self.ctx)

    def test_vrd_labels_are_checked(self):
        task = enc_pre.VRDTask()
        row = {"image": rgb(), "subject": "a", "object": "b", "pred_id": 3}
        self.assertEqual(task.collate([row], self.ctx)["labels"].tolist(), [3])
        with self.assertRaises(ValueError):
            task.collate([{**row, "pred_id": enc_pre.NUM_GQA_ANSWERS}], self.ctx)


if __name__ == "__main__":
    unittest.main()
