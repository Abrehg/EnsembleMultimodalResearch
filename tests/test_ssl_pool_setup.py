"""
Guard-path tests for the SSL pool setup in enc_pre.py (rank-0-builds /
other-ranks-cache-only, quiet non-zero ranks, and the iNaturalist generator).

The `datasets` package is stubbed here: in the MLenv env its import is broken
(numpy/pandas ABI, see CHANGELOG notes), and these tests only exercise paths
that must return or raise BEFORE any dataset call. The generator test uses the
real `datasets` in a separate env, see test_ssl_pool_setup's __main__ note.

Run locally with:
    python test_ssl_pool_setup.py -v
"""
import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

_stub = types.ModuleType("datasets")


def _no_network(*a, **k):
    raise AssertionError("network/dataset call made where none was allowed")


_stub.load_dataset = _no_network
_stub.load_from_disk = _no_network
_stub.Dataset = _no_network
_stub.Features = _no_network
_stub.Image = _no_network
sys.modules.setdefault("datasets", _stub)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import enc_pre  # noqa: E402


class TestCacheOnlyGuards(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._patch = mock.patch.object(enc_pre, "DATA_DIR", self._tmp)
        self._patch.start()

    def tearDown(self):
        self._patch.stop()

    def test_image_pool_cache_only_raises_without_downloading(self):
        with self.assertRaises(RuntimeError) as cm:
            enc_pre._materialize_image_pool("some/hf-id", 10, "ssl_pool_test",
                                            retries=1, cache_only=True)
        self.assertIn("cache_only=True", str(cm.exception))
        self.assertIn("not re-downloading", str(cm.exception))

    def test_inaturalist_pool_cache_only_raises_before_root_check(self):
        with self.assertRaises(RuntimeError) as cm:
            enc_pre._materialize_inaturalist_pool(10, "ssl_pool_test", retries=1,
                                                  cache_only=True)
        self.assertIn("cache_only=True", str(cm.exception))

    def test_cache_hit_returns_before_cache_only_check(self):
        pool = os.path.join(self._tmp, "ssl_pool_test")
        os.makedirs(pool)
        with open(os.path.join(pool, "marker"), "w") as f:
            f.write("x")
        sentinel = object()
        # _materialize_image_pool does `from datasets import load_from_disk` at call
        # time, so patching the stub module's attribute is what it will pick up.
        with mock.patch.object(_stub, "load_from_disk", return_value=sentinel):
            out = enc_pre._materialize_image_pool("some/hf-id", 10, "ssl_pool_test",
                                                  retries=1, cache_only=True)
        self.assertIs(out, sentinel)


class TestQuietPrints(unittest.TestCase):

    def tearDown(self):
        enc_pre._SSL_DATA_QUIET = False

    def test_loud_by_default(self):
        enc_pre._SSL_DATA_QUIET = False
        buf = io.StringIO()
        with redirect_stdout(buf):
            enc_pre._ssl_data_print("[ssl-data] hello", flush=True)
        self.assertIn("[ssl-data] hello", buf.getvalue())

    def test_silent_when_quiet(self):
        enc_pre._SSL_DATA_QUIET = True
        buf = io.StringIO()
        with redirect_stdout(buf):
            enc_pre._ssl_data_print("[ssl-data] hello", flush=True)
        self.assertEqual(buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
