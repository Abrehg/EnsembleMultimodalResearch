"""Local test for the iNaturalist pool build: the intermediate Arrow cache must go to
HF_CACHE (scratch on the cluster), not to the default ~/.cache, and cleanup must remove
it after the pool is saved. Uses a tiny synthetic tree; no network, no cluster paths.

Run: ~/t2tenv/bin/python test_inat_pool_cache.py -v
"""
import glob
import os
import sys
import tempfile
import unittest

from PIL import Image as PIL

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import enc_pre  # noqa: E402

DEFAULT_GEN = os.path.expanduser("~/.cache/huggingface/datasets/generator")


def _default_gen_entries():
    return set(os.listdir(DEFAULT_GEN)) if os.path.isdir(DEFAULT_GEN) else set()


class TestInatPoolCache(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.root, "enc_pre_data")
        self.hf_cache = os.path.join(self.data_dir, "hf_cache")
        src = os.path.join(self.root, "train_mini")
        for sp in range(3):
            d = os.path.join(src, f"species_{sp}")
            os.makedirs(d)
            for i in range(12):
                PIL.new("RGB", (16, 16), (sp * 40, i * 10, 0)).save(os.path.join(d, f"img_{i}.jpg"), "JPEG")
        self._saved = (enc_pre.DATA_DIR, enc_pre.HF_CACHE, enc_pre.INATURALIST_ROOT)
        enc_pre.DATA_DIR = self.data_dir
        enc_pre.HF_CACHE = self.hf_cache
        enc_pre.INATURALIST_ROOT = src

    def tearDown(self):
        enc_pre.DATA_DIR, enc_pre.HF_CACHE, enc_pre.INATURALIST_ROOT = self._saved

    def test_pool_built_with_expected_rows(self):
        ds = enc_pre._materialize_inaturalist_pool(30, "ssl_pool_inaturalist_test", retries=1)
        self.assertEqual(len(ds), 30)
        img = ds[0]["image"]
        self.assertEqual(img.mode, "RGB")

    def test_intermediate_cache_goes_to_hf_cache_and_is_removed(self):
        before_default = _default_gen_entries()
        enc_pre._materialize_inaturalist_pool(30, "ssl_pool_inaturalist_test", retries=1)
        # After cleanup, no generator Arrow files remain under HF_CACHE.
        leftovers = glob.glob(os.path.join(self.hf_cache, "**", "*.arrow"), recursive=True)
        leftover_gen = [p for p in leftovers if "generator" in p]
        self.assertEqual(leftover_gen, [], f"intermediate cache not cleaned: {leftover_gen}")
        # The default ~/.cache generator directory must not gain entries (the quota bug).
        self.assertEqual(_default_gen_entries() - before_default, set(),
                         "a new entry appeared in the default ~/.cache generator cache")

    def test_pool_directory_is_under_data_dir(self):
        enc_pre._materialize_inaturalist_pool(30, "ssl_pool_inaturalist_test", retries=1)
        self.assertTrue(os.path.isfile(os.path.join(self.data_dir, "ssl_pool_inaturalist_test", "dataset_info.json")))


class TestQuotaStopsRetries(unittest.TestCase):

    def test_quota_error_is_not_retried(self):
        calls = {"n": 0}
        real = enc_pre.Dataset if hasattr(enc_pre, "Dataset") else None

        def boom(*a, **k):
            calls["n"] += 1
            raise OSError("[Errno 122] Disk quota exceeded")

        import datasets
        orig = datasets.Dataset.from_generator
        datasets.Dataset.from_generator = staticmethod(boom)
        try:
            root = tempfile.mkdtemp()
            src = os.path.join(root, "train_mini", "s0")
            os.makedirs(src)
            PIL.new("RGB", (8, 8)).save(os.path.join(src, "a.jpg"), "JPEG")
            saved = (enc_pre.DATA_DIR, enc_pre.HF_CACHE, enc_pre.INATURALIST_ROOT)
            enc_pre.DATA_DIR = os.path.join(root, "d")
            enc_pre.HF_CACHE = os.path.join(root, "d", "hf")
            enc_pre.INATURALIST_ROOT = os.path.join(root, "train_mini")
            try:
                with self.assertRaises(RuntimeError) as cm:
                    enc_pre._materialize_inaturalist_pool(1, "x", retries=3, backoff_seconds=0)
            finally:
                enc_pre.DATA_DIR, enc_pre.HF_CACHE, enc_pre.INATURALIST_ROOT = saved
            self.assertIn("quota", str(cm.exception).lower())
            self.assertEqual(calls["n"], 1, "quota error was retried")
        finally:
            datasets.Dataset.from_generator = orig


if __name__ == "__main__":
    unittest.main()
