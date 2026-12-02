"""
Tests for img2t_data.py, the extended data options of image_to_text.py (CHANGELOG_img2t_data.md, Round 1): option parsing, the cap (by image group, with
the 75 % ceiling), the one-copy-per-image store, every source's builder against fake Hub shards / fake local releases, the resumable build, the downloader.
No network and no torch; everything is written to temporary folders, and the project's real weights/ and progress files are compared before and after.
    <environment with pillow, pyarrow, requests> test_img2t_data.py -v
"""
import functools
import http.server
import io
import json
import os
import random
import sys
import tempfile
import threading
import unittest
import zipfile
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import img2t_data as D  # noqa: E402


def _real_state():
    """The project's real files these tests could possibly touch: the image stage's and the reasoning stage's weights and progress files. (The whole weights
    folder is not compared: a cluster job of another stage may be writing there while the tests run.)"""
    w = os.path.join(ROOT, "weights")
    files = sorted(f for f in os.listdir(w) if f.startswith(("img2t_", "reasoning_"))) if os.path.isdir(w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith(("image_to_text_progress", "reasoning_to_text_progress")) and n.endswith(".json")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real weights or progress files"


# ------------------------------------------------------------------------------------------------------------------------------------ fixtures
def image_bytes(size=(40, 30), color=(200, 30, 30), fmt="PNG"):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def color_of(i):
    return ((i * 37) % 255, (i * 91) % 255, (i * 53) % 255)


def write_parquet(path, table):
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(table, path)


# pixel sizes of the fake images per source (the mock of the image stage raises them to the real datasets' sizes to exercise full-size input)
SIZES = {"clevr": (48, 32), "geoqa": (30, 30), "textvqa": (64, 48), "gqa": (40, 40), "vqav2": (50, 40), "chartqa": (60, 40)}


def img_type():
    import pyarrow as pa
    return pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def img_col(blobs):
    import pyarrow as pa
    return pa.array([{"bytes": b, "path": None} for b in blobs], type=img_type())


class FakeHub:
    """Shard lists and files of the repositories, on disk; records what was fetched."""

    def __init__(self, root):
        self.root, self.files, self.fetched = root, {}, []

    def add(self, repo, name, table):
        write_parquet(os.path.join(self.root, repo.replace("/", "__"), name), table)
        self.files.setdefault(repo, []).append(name)

    def add_file(self, repo, name, path):
        self.files.setdefault(repo, []).append(name)
        self.local = getattr(self, "local", {})
        self.local[(repo, name)] = path

    def list_shards(self, repo, folder, split):
        names = sorted(n for n in self.files.get(repo, []) if n.startswith(folder) and os.path.basename(n).startswith(split + "-") and n.endswith(".parquet"))
        if not names:
            raise RuntimeError(f"{repo}: no '{split}-*.parquet' files under '{folder}'")
        return names

    def fetch(self, repo, name):
        self.fetched.append((repo, name))
        if (repo, name) in getattr(self, "local", {}):
            return self.local[(repo, name)]
        return os.path.join(self.root, repo.replace("/", "__"), name)


def make_clevr(root, n_train_images=12, n_val_images=4, q_per_image=5, skip_images=(), size=None):
    size = size or SIZES["clevr"]
    """A tiny extracted CLEVR release: questions/CLEVR_<split>_questions.json and images/<split>/CLEVR_<split>_<n>.png"""
    for split, n_img in (("train", n_train_images), ("val", n_val_images)):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "questions"), exist_ok=True)
        qs = []
        for i in range(n_img):
            fn = f"CLEVR_{split}_{i:06d}.png"
            if fn not in skip_images:
                with open(os.path.join(root, "images", split, fn), "wb") as f:
                    f.write(image_bytes(size, color_of(i + (100 if split == "val" else 0))))
            for j in range(q_per_image):
                qs.append({"image_filename": fn, "question": f"How many things {split} {i} {j} * 2?", "answer": str((i + j) % 5), "program": [{"function": "scene"}]})
        with open(os.path.join(root, "questions", f"CLEVR_{split}_questions.json"), "w") as f:
            json.dump({"questions": qs}, f)
    return root


def make_clevr_math_zip(path, n_train_images=12, n_val_images=4, q_per_image=3):
    with zipfile.ZipFile(path, "w") as z:
        for split, n_img in (("train", n_train_images), ("val", n_val_images), ("test", 2)):
            qs = [{"split": split, "image_filename": f"CLEVR_{split}_{i:06d}.png", "image_index": str(i), "image": f"CLEVR_{split}_{i:06d}",
                   "question": f"Subtract all red balls. Subtract all {j} blocks. How many are left?", "answer": (i + j) % 4, "program": []}
                  for i in range(n_img) for j in range(q_per_image)]
            z.writestr(f"clevr-math-{split}.json", json.dumps({"info": {}, "questions": qs}))
    return path


def make_geometry(root, n_train=3, n_val=2):
    for split, n in (("train", n_train), ("val", n_val), ("test", 1)):
        for i in range(n):
            d = os.path.join(root, split, str(i))
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "data.json"), "w") as f:
                json.dump({"problem_text": f"Find x in {split} {i}.", "choices": ["1", "2", "3", "4"], "answer": "ABCD"[i % 4]}, f)
            with open(os.path.join(d, "img_diagram.png"), "wb") as f:
                f.write(image_bytes(SIZES["geoqa"], color_of(i + 7)))
    return root


def make_textvqa(root, n_train_images=6, n_val_images=3, q_per_image=2):
    os.makedirs(root, exist_ok=True)
    paths = {"train_json": os.path.join(root, "TextVQA_0.5.1_train.json"), "val_json": os.path.join(root, "TextVQA_0.5.1_val.json"),
             "images_zip": os.path.join(root, "train_val_images.zip")}
    with zipfile.ZipFile(paths["images_zip"], "w") as z:
        for split, n_img in (("train", n_train_images), ("val", n_val_images)):
            data = []
            for i in range(n_img):
                iid = f"{split}img{i:03d}"
                z.writestr(f"train_images/{iid}.jpg", image_bytes(SIZES["textvqa"], color_of(i + 3), "JPEG"))
                for j in range(q_per_image):
                    data.append({"question": f"what is written {split} {i} {j}?", "image_id": iid, "question_id": i * 10 + j, "set_name": split,
                                 "answers": ["stop"] * 4 + ["halt", ""] + ["stop sign"] * 3 + ["halt"]})
            with open(paths[split + "_json"], "w") as f:
                json.dump({"dataset_type": split, "data": data}, f)
    return paths


def gqa_tables(hub, n_train_images=9, n_val_images=3, q_per_image=4, image_shards=3):
    import pyarrow as pa
    def instr(split, n_img, base):
        rows = [(f"{split}{i}_{j}", str(base + i), f"What color is object {j} in {split} image {i}?", ["red", "blue", "green"][j % 3])
                for i in range(n_img) for j in range(q_per_image)]
        return pa.table({"id": [r[0] for r in rows], "imageId": [r[1] for r in rows], "question": [r[2] for r in rows], "answer": [r[3] for r in rows],
                         "fullAnswer": ["x"] * len(rows)})
    hub.add(D.GQA_REPO, "train_balanced_instructions/train-00000-of-00001.parquet", instr("train", n_train_images, 1000))
    hub.add(D.GQA_REPO, "val_balanced_instructions/val-00000-of-00001.parquet", instr("val", n_val_images, 5000))
    per = n_train_images // image_shards
    for s in range(image_shards):
        ids = [str(1000 + i) for i in range(s * per, (s + 1) * per)]
        hub.add(D.GQA_REPO, f"train_balanced_images/train-{s:05d}-of-{image_shards:05d}.parquet",
                pa.table({"id": ids, "image": img_col([image_bytes(SIZES["gqa"], color_of(int(i))) for i in ids])}))
    ids = [str(5000 + i) for i in range(n_val_images)]
    hub.add(D.GQA_REPO, "val_balanced_images/val-00000-of-00001.parquet", pa.table({"id": ids, "image": img_col([image_bytes(SIZES["gqa"], color_of(int(i))) for i in ids])}))


def vqav2_tables(hub, n_train_shards=4, rows_per_shard=6, q_per_image=3, n_val_shards=2):
    import pyarrow as pa
    def shard(split, s, base):
        n = rows_per_shard
        ids = [base + s * 100 + (k // q_per_image) for k in range(n)]
        return pa.table({"question_type": ["what"] * n, "multiple_choice_answer": ["yes", "no", "two"] * (n // 3),
                         "answers": pa.array([[{"answer": a, "answer_confidence": "yes", "answer_id": 1} for a in ["yes"] * 6 + ["no"] * 4]] * n),
                         "image_id": pa.array(ids, type=pa.int64()), "answer_type": ["other"] * n,
                         "question_id": pa.array([i * 10 + k for k, i in enumerate(ids)], type=pa.int64()),
                         "question": [f"{split} {s} question {k}?" for k in range(n)], "image": img_col([image_bytes(SIZES["vqav2"], color_of(i)) for i in ids])})
    for s in range(n_train_shards):
        hub.add(D.VQAV2_REPO, f"data/train-{s:05d}-of-{n_train_shards:05d}.parquet", shard("train", s, 1000))
    for s in range(n_val_shards):
        hub.add(D.VQAV2_REPO, f"data/validation-{s:05d}-of-{n_val_shards:05d}.parquet", shard("val", s, 9000))
    hub.add(D.VQAV2_REPO, "data/test-00000-of-00001.parquet", shard("test", 0, 20000))       # must never be listed for train / validation


def chartqa_tables(hub, n_train_shards=2, n_val=4):
    import pyarrow as pa
    def shard(tag, n, base):
        # two questions per chart image: the parquet holds the image bytes once per question
        blobs = [image_bytes(SIZES["chartqa"], color_of(base + k // 2)) for k in range(n)]
        return pa.table({"image": img_col(blobs), "query": [f"{tag} chart question {k}?" for k in range(n)],
                         "label": pa.array([[str(k)] if k % 2 else [str(k), f"{k}.0"] for k in range(n)], type=pa.list_(pa.string())),
                         "human_or_machine": pa.array([0] * n, type=pa.int64())})
    for s in range(n_train_shards):
        hub.add(D.CHARTQA_REPO, f"data/train-{s:05d}-of-{n_train_shards:05d}-abc.parquet", shard(f"train{s}", 8, 10 + s * 50))
    hub.add(D.CHARTQA_REPO, "data/val-00000-of-00001-def.parquet", shard("val", n_val, 400))
    hub.add(D.CHARTQA_REPO, "data/test-00000-of-00001-ghi.parquet", shard("test", 4, 900))


class World:
    """Fake Hub + fake local releases in a temporary folder, and a Context over them."""

    def __init__(self, root, sources=None, cap=None, val_cap=None, max_side=1024, extra=None, **kw):
        self.root = root
        self.hub = FakeHub(os.path.join(root, "hub"))
        self.clevr = make_clevr(os.path.join(root, "clevr"), **kw.get("clevr", {}))
        self.geometry = make_geometry(os.path.join(root, "geometry"))
        self.tvqa = make_textvqa(os.path.join(root, "textvqa_raw"))
        gqa_tables(self.hub)
        vqav2_tables(self.hub)
        chartqa_tables(self.hub)
        zpath = make_clevr_math_zip(os.path.join(root, "hub", "clevr-math.zip"))
        self.hub.add_file(D.CLEVR_MATH_REPO, D.CLEVR_MATH_ZIP, zpath)
        env = {"IMG2T_SOURCES": ",".join(sources or D.SOURCES)}
        if cap is not None:
            env["IMG2T_CAP"] = str(cap)
        if val_cap is not None:
            env["IMG2T_VAL_CAP"] = str(val_cap)
        env["IMG2T_MAX_SIDE"] = str(max_side)
        if extra is not None:
            env["IMG2T_EXTRA"] = str(extra)
        self.mode = D.parse_mode(env, 42)
        self.ext_dir = os.path.join(root, "data", D.data_slug(self.mode))
        self.ctx = D.Context(self.mode, self.ext_dir, max_words=96, fetch=self.hub.fetch, list_shards=self.hub.list_shards,
                             clevr_dir=lambda: self.clevr, geometry_dir=lambda: self.geometry, textvqa=lambda: self.tvqa,
                             format_mcq=lambda q, c: q + "\n" + "\n".join("ABCD"[i] + ") " + x for i, x in enumerate(c)) + "\nAnswer with the option's letter.",
                             mcq_letter=lambda a, c: a if a in "ABCD"[:len(c)] else None, log=lambda m: None)

    def build(self):
        return D.build_extended_dataset(self.ctx)


class TmpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="img2t_data_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------------------------------------------ options
class TestOptions(unittest.TestCase):
    def test_sources_unset_is_none_and_list_is_sorted(self):
        self.assertIsNone(D.parse_sources(None))
        self.assertIsNone(D.parse_sources("  "))
        self.assertEqual(D.parse_sources("vqav2, clevr,gqa"), ["clevr", "gqa", "vqav2"])

    def test_sources_typos_duplicates_and_unavailable_raise(self):
        for bad in ("clevr,,gqa", "clevr,nope", "clevr,clevr", "clevr,"):
            with self.assertRaises(ValueError, msg=bad):
                D.parse_sources(bad)
        for name in ("ai2d", "scienceqa"):
            with self.assertRaisesRegex(ValueError, "licence"):
                D.parse_sources(f"clevr,{name}")

    def test_mode_none_without_sources_and_stray_options_raise(self):
        self.assertIsNone(D.parse_mode({}, 42))
        for var in ("IMG2T_CAP", "IMG2T_VAL_CAP", "IMG2T_MAX_SIDE"):
            with self.assertRaisesRegex(ValueError, var):
                D.parse_mode({var: "5"}, 42)

    def test_mode_defaults_and_values(self):
        m = D.parse_mode({"IMG2T_SOURCES": "gqa,clevr"}, 42)
        self.assertEqual(m, {"sources": ["clevr", "gqa"], "cap": None, "cap_max_fraction": 0.75, "val_cap": 2000, "max_side": 1024, "seed": 42, "format": 1, "extra": None})
        m = D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "150000", "IMG2T_VAL_CAP": "0", "IMG2T_MAX_SIDE": "512"}, 7)
        self.assertEqual((m["cap"], m["val_cap"], m["max_side"], m["seed"]), (150000, None, 512, 7))
        self.assertIsNone(D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "0"}, 1)["cap"])

    def test_mode_bad_numbers_raise(self):
        for var, bad in (("IMG2T_CAP", "-1"), ("IMG2T_CAP", "1.5"), ("IMG2T_CAP", "lots"), ("IMG2T_VAL_CAP", "x"), ("IMG2T_MAX_SIDE", "10"),
                         ("IMG2T_MAX_SIDE", "0"), ("IMG2T_MAX_SIDE", "-5")):
            with self.assertRaises(ValueError, msg=f"{var}={bad}"):
                D.parse_mode({"IMG2T_SOURCES": "gqa", var: bad}, 42)

    def test_slug_is_per_option_set(self):
        base = D.parse_mode({"IMG2T_SOURCES": "gqa,clevr", "IMG2T_CAP": "100"}, 42)
        same = D.parse_mode({"IMG2T_SOURCES": "clevr,gqa", "IMG2T_CAP": "100"}, 42)
        self.assertEqual(D.data_slug(base), D.data_slug(same))
        for env, seed in (({"IMG2T_SOURCES": "gqa,clevr", "IMG2T_CAP": "101"}, 42), ({"IMG2T_SOURCES": "gqa,clevr"}, 42),
                          ({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "100"}, 42), ({"IMG2T_SOURCES": "gqa,clevr", "IMG2T_CAP": "100", "IMG2T_MAX_SIDE": "512"}, 42),
                          ({"IMG2T_SOURCES": "gqa,clevr", "IMG2T_CAP": "100", "IMG2T_VAL_CAP": "5"}, 42), ({"IMG2T_SOURCES": "gqa,clevr", "IMG2T_CAP": "100"}, 43)):
            self.assertNotEqual(D.data_slug(base), D.data_slug(D.parse_mode(env, seed)), (env, seed))

    def test_extra_option(self):
        m = D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "100", "IMG2T_EXTRA": "30"}, 42)
        self.assertEqual((m["cap"], m["extra"]), (100, 30))
        self.assertIn("_extra30", D.data_slug(m))
        self.assertNotIn("extra", D.data_slug(D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "100"}, 42)))
        with self.assertRaisesRegex(ValueError, "IMG2T_EXTRA needs IMG2T_CAP"):
            D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_EXTRA": "30"}, 42)
        with self.assertRaisesRegex(ValueError, "IMG2T_EXTRA"):
            D.parse_mode({"IMG2T_EXTRA": "30"}, 42)                                  # without IMG2T_SOURCES

    def test_limits_table(self):
        mode = D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "150000", "IMG2T_EXTRA": "50000"}, 42)
        self.assertEqual(D.limits(699_989, mode), (150_000, 200_000))
        self.assertEqual(D.limits(443_757, mode), (150_000, 200_000))
        self.assertEqual(D.limits(34_602, mode), (34_602, 34_602))                  # below the cap: whole, no extra
        self.assertEqual(D.limits(180_000, mode), (135_000, 135_000))               # above the cap: the 75 % ceiling already binds the base
        self.assertEqual(D.limits(200_000, mode), (150_000, 150_000))
        self.assertEqual(D.limits(230_000, mode), (150_000, 172_500))               # the extra is cut by the ceiling too
        none = D.parse_mode({"IMG2T_SOURCES": "gqa", "IMG2T_CAP": "150000"}, 42)
        self.assertEqual(D.limits(699_989, none), (150_000, 150_000))

    def test_effective_cap_table(self):
        e = D.effective_cap
        self.assertEqual(e(100, None), 100)                  # no cap: all
        self.assertEqual(e(100, 150), 100)                   # below the cap: whole
        self.assertEqual(e(100, 100), 100)                   # at the cap: whole
        self.assertEqual(e(101, 100), 75)                    # just above: the 75 % ceiling wins
        self.assertEqual(e(699_989, 150_000), 150_000)       # the big sources
        self.assertEqual(e(200_000, 150_000), 150_000)       # exactly 75 %
        self.assertEqual(e(190_000, 150_000), 142_500)
        self.assertEqual(e(2, 1), 1)                         # never zero
        for n in (50, 500, 5000, 443_757):
            for cap in (10, 100, 1000, 150_000):
                got = e(n, cap)
                self.assertGreaterEqual(got, 1)
                self.assertTrue(got == n or (got <= cap and got <= 0.75 * n), (n, cap, got))


# ------------------------------------------------------------------------------------------------------------------------------------ selection and rows
class TestSelection(unittest.TestCase):
    def rows(self, n_groups=10, per=5):
        return [{"image_key": f"g{g}", "n": g * per + k} for g in range(n_groups) for k in range(per)]

    def test_whole_groups_exact_count_and_last_group_cut(self):
        rows = self.rows()
        got = D.select_by_group(rows, 12, rng=random.Random(1))
        self.assertEqual(len(got), 12)
        by = {}
        for r in got:
            by.setdefault(r["image_key"], []).append(r)
        sizes = sorted(len(v) for v in by.values())
        self.assertEqual(sizes, [2, 5, 5])                   # two whole groups, the last one cut to fit
        self.assertEqual(len(set(r["n"] for r in got)), 12)  # no row twice

    def test_deterministic_and_seed_dependent(self):
        rows = self.rows()
        a = D.select_by_group(rows, 15, rng=random.Random(3))
        self.assertEqual(a, D.select_by_group(rows, 15, rng=random.Random(3)))
        self.assertNotEqual({r["image_key"] for r in a}, {r["image_key"] for r in D.select_by_group(rows, 15, rng=random.Random(4))})

    def test_no_limit_or_limit_above_size_keeps_everything_in_order(self):
        rows = self.rows()
        self.assertEqual(D.select_by_group(rows, None), rows)
        self.assertEqual(D.select_by_group(rows, len(rows)), rows)
        self.assertEqual(D.select_by_group(rows, len(rows) + 10), rows)

    def test_limit_smaller_than_one_group(self):
        got = D.select_by_group(self.rows(), 3, rng=random.Random(0))
        self.assertEqual(len(got), 3)
        self.assertEqual(len({r["image_key"] for r in got}), 1)


class FakeCtx:
    max_words = 5


class TestRows(unittest.TestCase):
    def test_make_row_basic_and_dedupe(self):
        r = D.make_row(FakeCtx, "  how many?  ", "2", ["2", "two", "2"], "clevr", "clevr/a.png")
        self.assertEqual(r, {"input": "how many?", "target": "2", "source": "clevr", "aux": "2|two", "image_key": "clevr/a.png", "tier": "base"})

    def test_make_row_keeps_counts_for_vqa(self):
        r = D.make_row(FakeCtx, "q?", "yes", ["yes", "yes", "no", "yes"], "vqav2", "vqav2/1", keep_counts=True)
        self.assertEqual(r["aux"], "yes|yes|no|yes")

    def test_make_row_truncates_words_but_keeps_newlines_when_short(self):
        self.assertEqual(D.make_row(FakeCtx, "a b c d e f g", "x", ["x"], "s", "k")["input"], "a b c d e")
        mcq = "Which?\nA) one\nB) two"
        self.assertEqual(D.make_row(FakeCtx, mcq, "A", ["A"], "geoqa", "k")["input"], mcq if len(mcq.split()) <= 5 else "Which? A) one B)")
        short = "Q?\nA) x"
        self.assertEqual(D.make_row(FakeCtx, short, "A", ["A"], "geoqa", "k")["input"], short)

    def test_make_row_replaces_pipe_and_drops_empty(self):
        self.assertEqual(D.make_row(FakeCtx, "q?", "a|b", ["a|b"], "s", "k")["target"], "a b")
        self.assertEqual(D.make_row(FakeCtx, "q?", "a|b", ["a|b", "c"], "s", "k")["aux"].split("|"), ["a b", "c"])
        self.assertIsNone(D.make_row(FakeCtx, "", "a", ["a"], "s", "k"))
        self.assertIsNone(D.make_row(FakeCtx, "q?", "", [""], "s", "k"))
        self.assertIsNone(D.make_row(FakeCtx, "q?", None, [], "s", "k"))

    def test_majority_answer(self):
        self.assertEqual(D.majority_answer(["a", "b", "b", "a", ""]), "a")        # tie: the earliest
        self.assertEqual(D.majority_answer(["x", "y", "y"]), "y")
        self.assertEqual(D.majority_answer(["", ""]), "")
        self.assertEqual(D.majority_answer([]), "")


class TestImages(TmpTest):
    def test_small_image_is_stored_byte_for_byte(self):
        raw = image_bytes((100, 60))
        self.assertEqual(D.prepare_image_bytes(raw, 1024), raw)
        jpg = image_bytes((100, 60), fmt="JPEG")
        self.assertEqual(D.prepare_image_bytes(jpg, 100), jpg)                    # exactly at the limit: untouched

    def test_large_images_are_resized_keeping_aspect_and_format(self):
        from PIL import Image
        for fmt in ("PNG", "JPEG"):
            out = D.prepare_image_bytes(image_bytes((400, 200), fmt=fmt), 100)
            im = Image.open(io.BytesIO(out))
            self.assertEqual(im.size, (100, 50))
            self.assertEqual(im.format, fmt)
        tall = Image.open(io.BytesIO(D.prepare_image_bytes(image_bytes((50, 300)), 150)))
        self.assertEqual(tall.size, (25, 150))

    def test_corrupt_image_raises(self):
        with self.assertRaises(Exception):
            D.prepare_image_bytes(b"this is not an image", 1024)
        with self.assertRaises(Exception):
            D.prepare_image_bytes(image_bytes((50, 50))[:60], 1024)                # truncated

    def test_writer_roundtrip_dedupe_and_row_guard(self):
        w = D.SourceWriter(os.path.join(self.tmp, "src"), 1024, log=lambda m: None)
        a, b = image_bytes((20, 20), (1, 2, 3)), image_bytes((30, 20), (9, 9, 9))
        self.assertTrue(w.image("s/a", a))
        self.assertTrue(w.image("s/a", b))                                          # same key: stored once, the first bytes win
        self.assertTrue(w.image("s/b", b))
        self.assertFalse(w.image("s/bad", b"garbage"))
        self.assertEqual(w.counts["images"], 2)
        self.assertEqual(w.counts["skipped_images"], 1)
        w.row("train", {"input": "q", "target": "t", "source": "s", "aux": "t", "image_key": "s/a"})
        with self.assertRaises(AssertionError):
            w.row("val", {"input": "q", "target": "t", "source": "s", "aux": "t", "image_key": "s/never"})
        done = w.close({"source": "s"})
        self.assertTrue(os.path.isdir(os.path.join(self.tmp, "src")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "src.partial")))
        self.assertEqual(done["counts"]["train"], 1)
        store = D.ImageStore([os.path.join(self.tmp, "src")])
        self.assertEqual(store.raw("s/a"), a)
        self.assertEqual(store.raw("s/b"), b)
        self.assertEqual(store.pil("s/b").size, (30, 20))

    def test_store_detects_truncation_and_duplicate_keys(self):
        w = D.SourceWriter(os.path.join(self.tmp, "src"), 1024, log=lambda m: None)
        w.image("s/a", image_bytes((20, 20)))
        w.close({"source": "s"})
        with open(os.path.join(self.tmp, "src", "images.bin"), "r+b") as f:
            f.truncate(10)
        with self.assertRaisesRegex(IOError, "truncated"):
            D.ImageStore([os.path.join(self.tmp, "src")]).raw("s/a")
        w2 = D.SourceWriter(os.path.join(self.tmp, "src2"), 1024, log=lambda m: None)
        w2.image("s/a", image_bytes((20, 20)))
        w2.close({"source": "s"})
        with self.assertRaisesRegex(RuntimeError, "two sources"):
            D.ImageStore([os.path.join(self.tmp, "src2"), os.path.join(self.tmp, "src2")])


# ------------------------------------------------------------------------------------------------------------------------------------ builders
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class TestBuilders(TmpTest):
    def src(self, w, name, split):
        return read_jsonl(os.path.join(w.ext_dir, name, split + ".jsonl"))

    def test_clevr_cap_by_image_group_and_official_splits(self):
        w = World(self.tmp, sources=["clevr"], cap=20, val_cap=10)
        counts = w.build()["clevr"]
        self.assertEqual((counts["train"], counts["val"]), (20, 10))
        train, val = self.src(w, "clevr", "train"), self.src(w, "clevr", "val")
        self.assertEqual(len({r["image_key"] for r in train}), 4)                       # 20 questions = 4 whole images of 5
        self.assertEqual(len({r["image_key"] for r in val}), 2)
        self.assertTrue(all("CLEVR_train_" in r["image_key"] for r in train))
        self.assertTrue(all("CLEVR_val_" in r["image_key"] for r in val))
        self.assertEqual(counts["images"], 6)                                           # only the chosen images are stored
        self.assertTrue(all(r["source"] == "clevr" and r["aux"] == r["target"] for r in train))

    def test_clevr_ceiling_applies_when_cap_is_just_below_size(self):
        w = World(self.tmp, sources=["clevr"], cap=50, val_cap=0)       # 60 train questions, cap 50 -> the 75 % ceiling = 45
        counts = w.build()["clevr"]
        self.assertEqual(counts["train"], 45)
        self.assertEqual(counts["val"], 20)                              # val_cap 0 = the whole validation split

    def test_clevr_no_cap_keeps_everything(self):
        w = World(self.tmp, sources=["clevr"], val_cap=0)
        c = w.build()["clevr"]
        self.assertEqual((c["train"], c["val"], c["images"]), (60, 20, 16))

    def test_extra_slice_is_tagged_and_load_rows_reads_base_by_default(self):
        w = World(self.tmp, sources=["clevr"], cap=20, val_cap=10, extra=10)
        c = w.build()["clevr"]
        self.assertEqual(c["train"], 30)
        train = self.src(w, "clevr", "train")
        self.assertEqual(sum(r["tier"] == "base" for r in train), 20)
        self.assertEqual(sum(r["tier"] == "extra" for r in train), 10)
        self.assertTrue(all(r["tier"] == "base" for r in self.src(w, "clevr", "val")))
        self.assertEqual(len(D.load_rows(w.ext_dir, w.mode, "train")), 20)                             # the image stage: base only
        self.assertEqual(len(D.load_rows(w.ext_dir, w.mode, "train", tiers=("base", "extra"))), 30)    # the reasoning stage's vae_image
        self.assertEqual(len(D.load_rows(w.ext_dir, w.mode, "val", tiers=("base", "extra"))), 10)

    def test_extra_is_cut_by_the_ceiling(self):
        w = World(self.tmp, sources=["clevr"], cap=40, val_cap=0, extra=30)                           # 60 train questions: base 40, total min(70, 45) = 45
        c = w.build()["clevr"]
        self.assertEqual(c["train"], 45)
        self.assertEqual(sum(r["tier"] == "extra" for r in self.src(w, "clevr", "train")), 5)

    def test_extra_in_the_streaming_builders(self):
        w = World(self.tmp, sources=["gqa", "vqav2"], cap=8, val_cap=0, extra=4)
        c = w.build()
        self.assertEqual(c["gqa"]["train"], 12)                                                        # 3 images of 4 questions: 2 base, 1 extra
        g = self.src(w, "gqa", "train")
        self.assertEqual((sum(r["tier"] == "base" for r in g), sum(r["tier"] == "extra" for r in g)), (8, 4))
        self.assertEqual(c["vqav2"]["train"], 12)
        v = self.src(w, "vqav2", "train")
        self.assertEqual((sum(r["tier"] == "base" for r in v), sum(r["tier"] == "extra" for r in v)), (8, 4))

    def test_text_rows_without_an_image_are_accepted_by_the_writer(self):
        wr = D.SourceWriter(os.path.join(self.tmp, "t"), 1024, log=lambda m: None)
        wr.row("train", {"input": "q", "target": "t", "source": "s", "aux": "t", "image_key": None})
        wr.close({"source": "s"})
        self.assertEqual(read_jsonl(os.path.join(self.tmp, "t", "train.jsonl"))[0]["image_key"], None)

    def test_unreadable_image_drops_its_questions(self):
        w = World(self.tmp, sources=["clevr"], val_cap=0, clevr={"skip_images": ("CLEVR_train_000003.png",)})
        c = w.build()["clevr"]
        self.assertEqual(c["train"], 55)
        self.assertEqual(c["skipped_images"], 5)

    def test_clevr_math_uses_the_clevr_images_and_skips_test(self):
        w = World(self.tmp, sources=["clevr_math"], cap=12, val_cap=6)
        c = w.build()["clevr_math"]
        self.assertEqual((c["train"], c["val"]), (12, 6))
        train = self.src(w, "clevr_math", "train")
        self.assertEqual(len({r["image_key"] for r in train}), 4)                        # 3 questions per image
        self.assertTrue(all(r["source"] == "clevr_math" and r["target"].isdigit() for r in train))
        self.assertFalse(any("_test_" in r["image_key"] for r in train + self.src(w, "clevr_math", "val")))
        self.assertIn(("dali-does/clevr-math", "data/clevr-math.zip"), w.hub.fetched)

    def test_textvqa_majority_target_and_repeats_in_aux(self):
        w = World(self.tmp, sources=["textvqa"], val_cap=0)
        c = w.build()["textvqa"]
        self.assertEqual((c["train"], c["val"], c["images"]), (12, 6, 9))
        r = self.src(w, "textvqa", "train")[0]
        self.assertEqual(r["target"], "stop")                                            # 4 x stop, 3 x stop sign, 2 x halt (the empty answer is ignored)
        self.assertEqual(r["aux"].split("|").count("stop"), 4)
        self.assertEqual(len(r["aux"].split("|")), 9)

    def test_geoqa_mcq_rows_official_splits(self):
        w = World(self.tmp, sources=["geoqa"], val_cap=0)
        c = w.build()["geoqa"]
        self.assertEqual((c["train"], c["val"]), (3, 2))                                 # the test split is not used
        r = self.src(w, "geoqa", "train")[0]
        self.assertIn("Answer with the option's letter.", r["input"])
        self.assertIn(r["target"], "ABCD")

    def test_gqa_cap_samples_image_shards_and_keeps_all_questions_of_an_image(self):
        w = World(self.tmp, sources=["gqa"], cap=8, val_cap=0)
        c = w.build()["gqa"]
        self.assertEqual(c["train"], 8)                                                  # 2 images x 4 questions
        train = self.src(w, "gqa", "train")
        per_image = {}
        for r in train:
            per_image.setdefault(r["image_key"], []).append(r)
        self.assertEqual(sorted(len(v) for v in per_image.values()), [4, 4])
        image_shards = [n for r, n in w.hub.fetched if "train_balanced_images" in n]
        self.assertLess(len(set(image_shards)), 3, "a small cap must not download every image shard")
        self.assertEqual(c["val"], 12)

    def test_gqa_without_cap_reads_every_image_shard(self):
        w = World(self.tmp, sources=["gqa"], val_cap=0)
        c = w.build()["gqa"]
        self.assertEqual((c["train"], c["val"], c["images"]), (36, 12, 12))
        self.assertEqual(len({n for r, n in w.hub.fetched if "train_balanced_images" in n}), 3)

    def test_vqav2_cap_visits_random_shards_val_from_validation_split(self):
        w = World(self.tmp, sources=["vqav2"], cap=10, val_cap=5)
        c = w.build()["vqav2"]
        self.assertEqual((c["train"], c["val"]), (10, 5))
        fetched = {n for r, n in w.hub.fetched if r == D.VQAV2_REPO}
        self.assertFalse(any("test-" in n for n in fetched))
        train = self.src(w, "vqav2", "train")
        val = self.src(w, "vqav2", "val")
        self.assertTrue(all(1000 <= int(r["image_key"].split("/")[1]) < 9000 for r in train))
        self.assertTrue(all(int(r["image_key"].split("/")[1]) >= 9000 for r in val))
        self.assertEqual(len({n for n in fetched if "/train-" in n}), 2)                 # 6 rows per shard: 10 rows need two of the four shards
        r = train[0]
        self.assertEqual(len(r["aux"].split("|")), 10)                                   # ten human answers with repeats
        self.assertEqual(r["aux"].split("|").count("yes"), 6)

    def test_vqav2_without_cap_reads_everything(self):
        w = World(self.tmp, sources=["vqav2"], val_cap=0)
        c = w.build()["vqav2"]
        self.assertEqual((c["train"], c["val"]), (24, 12))

    def test_chartqa_dedupes_images_by_hash_and_keeps_labels(self):
        w = World(self.tmp, sources=["chartqa"], val_cap=0)
        c = w.build()["chartqa"]
        self.assertEqual((c["train"], c["val"]), (16, 4))
        self.assertEqual(c["images"], 8 + 2)                                             # two questions per image; train 2 shards x 4 images + val 2
        row = [r for r in self.src(w, "chartqa", "train") if r["input"].startswith("train0 chart question 0")][0]
        self.assertEqual(row["target"], "0")
        self.assertEqual(row["aux"], "0|0.0")

    def test_chartqa_cap(self):
        w = World(self.tmp, sources=["chartqa"], cap=6, val_cap=2)
        c = w.build()["chartqa"]
        self.assertEqual((c["train"], c["val"]), (6, 2))

    def test_empty_split_is_a_failed_build(self):
        w = World(self.tmp, sources=["geoqa"])
        shutil.rmtree(os.path.join(w.geometry, "val"))
        os.makedirs(os.path.join(w.geometry, "val"))
        with self.assertRaisesRegex(RuntimeError, "empty split"):
            w.build()
        self.assertFalse(os.path.exists(os.path.join(w.ext_dir, "DONE.json")))


# ------------------------------------------------------------------------------------------------------------------------------------ whole build
class TestBuild(TmpTest):
    def test_all_sources_build_and_load(self):
        w = World(self.tmp, cap=20, val_cap=6)
        counts = w.build()
        self.assertEqual(sorted(counts), sorted(D.SOURCES))
        self.assertTrue(D.ext_done(w.ext_dir, w.mode))
        train, val = D.load_rows(w.ext_dir, w.mode, "train"), D.load_rows(w.ext_dir, w.mode, "val")
        self.assertEqual(len(train), sum(c["train"] for c in counts.values()))
        self.assertEqual(len(val), sum(c["val"] for c in counts.values()))
        self.assertEqual({r["source"] for r in train}, set(D.SOURCES))
        self.assertGreater(len({r["source"] for r in train[:30]}), 3, "sources are interleaved, not blocked")
        for r in train[:40] + val[:40]:
            self.assertIsInstance(r["image"], D.ImageRef)
            self.assertEqual(sorted(r), ["aux", "image", "input", "source", "target", "tier"])
            self.assertGreater(r["image"].pil().convert("RGB").size[0], 0)
        # image-disjoint train / validation inside every source
        for name in D.SOURCES:
            tk = {r["image"].key for r in train if r["source"] == name}
            vk = {r["image"].key for r in val if r["source"] == name}
            self.assertFalse(tk & vk, name)

    def test_load_is_deterministic(self):
        w = World(self.tmp, cap=12, val_cap=4, sources=["clevr", "gqa"])
        w.build()
        a = [(r["source"], r["input"]) for r in D.load_rows(w.ext_dir, w.mode, "train")]
        b = [(r["source"], r["input"]) for r in D.load_rows(w.ext_dir, w.mode, "train")]
        self.assertEqual(a, b)

    def test_second_build_does_nothing_and_a_missing_source_is_rebuilt_alone(self):
        w = World(self.tmp, cap=12, val_cap=4, sources=["clevr", "gqa", "geoqa"])
        w.build()
        n = len(w.hub.fetched)
        w.build()
        self.assertEqual(len(w.hub.fetched), n, "a finished build must not touch the Hub again")
        shutil.rmtree(os.path.join(w.ext_dir, "gqa"))
        self.assertFalse(D.ext_done(w.ext_dir, w.mode))
        clevr_marker = os.path.join(w.ext_dir, "clevr", "DONE.json")
        before = os.path.getmtime(clevr_marker)
        w.build()
        self.assertEqual(os.path.getmtime(clevr_marker), before, "a finished source must be kept")
        self.assertTrue(D.ext_done(w.ext_dir, w.mode))
        self.assertGreater(len(w.hub.fetched), n)

    def test_crash_mid_source_leaves_no_done_and_resumes(self):
        w = World(self.tmp, cap=12, val_cap=4, sources=["clevr", "gqa"])
        real = w.hub.fetch
        calls = {"n": 0}

        def flaky(repo, name):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("network went away")
            return real(repo, name)
        w.ctx.fetch = flaky
        with self.assertRaisesRegex(RuntimeError, "network went away"):
            w.build()
        self.assertFalse(D.ext_done(w.ext_dir, w.mode))
        self.assertTrue(D.source_done(os.path.join(w.ext_dir, "clevr"), D.source_record(w.mode, "clevr")), "the finished source is kept")
        self.assertFalse(os.path.isdir(os.path.join(w.ext_dir, "gqa")))
        w.ctx.fetch = real
        w.build()
        self.assertTrue(D.ext_done(w.ext_dir, w.mode))

    def test_load_refuses_an_unfinished_build_and_a_dangling_key(self):
        w = World(self.tmp, cap=12, val_cap=4, sources=["geoqa"])
        with self.assertRaisesRegex(RuntimeError, "no finished"):
            D.load_rows(w.ext_dir, w.mode, "train")
        w.build()
        p = os.path.join(w.ext_dir, "geoqa", "train.jsonl")
        rows = read_jsonl(p)
        rows[0]["image_key"] = "geoqa/not-there"
        with open(p, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        D._STORES.clear()
        with self.assertRaisesRegex(RuntimeError, "does not hold"):
            D.load_rows(w.ext_dir, w.mode, "train")

    def test_changed_option_is_another_folder_and_stale_marker_is_not_trusted(self):
        w = World(self.tmp, cap=12, val_cap=4, sources=["geoqa"])
        w.build()
        w2 = World(self.tmp, cap=11, val_cap=4, sources=["geoqa"])
        self.assertNotEqual(w.ext_dir, w2.ext_dir)
        self.assertFalse(D.ext_done(w2.ext_dir, w2.mode))
        # the same folder with a marker of another mode is not "done"
        with open(os.path.join(w.ext_dir, "DONE.json")) as f:
            done = json.load(f)
        done["mode"]["max_side"] = 5
        with open(os.path.join(w.ext_dir, "DONE.json"), "w") as f:
            json.dump(done, f)
        self.assertFalse(D.ext_done(w.ext_dir, w.mode))

    def test_max_side_shrinks_the_stored_images(self):
        from PIL import Image
        w = World(self.tmp, cap=6, val_cap=2, sources=["clevr"], max_side=64, clevr={"size": (128, 64)})
        w.build()
        row = D.load_rows(w.ext_dir, w.mode, "train")[0]
        self.assertEqual(row["image"].pil().size, (64, 32))
        w2 = World(os.path.join(self.tmp, "b"), cap=6, val_cap=2, sources=["clevr"], max_side=1024, clevr={"size": (128, 64)})
        w2.build()
        self.assertEqual(D.load_rows(w2.ext_dir, w2.mode, "train")[0]["image"].pil().size, (128, 64))

    def test_every_source_is_below_the_ceiling_of_its_split(self):
        w = World(self.tmp, cap=20, val_cap=6)
        counts = w.build()
        sizes = {"clevr": 60, "clevr_math": 36, "gqa": 36, "vqav2": D.KNOWN_TRAIN_QUESTIONS["vqav2"], "textvqa": 12, "chartqa": 16, "geoqa": 3}
        for name, c in counts.items():
            self.assertTrue(c["train"] == sizes[name] or (c["train"] <= 20 and c["train"] <= 0.75 * sizes[name]), (name, c["train"], sizes[name]))


# ------------------------------------------------------------------------------------------------------------------------------------ downloads
class RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""
    ignore_range = False
    fail_after = None            # bytes after which the connection is cut once
    cut_done = False

    def log_message(self, *a):
        pass

    def do_GET(self):
        data, start = self.payload, 0
        rng = self.headers.get("Range")
        if rng and not self.ignore_range:
            start = int(rng.split("=")[1].split("-")[0])
            if start >= len(data):
                self.send_response(416)
                self.end_headers()
                return
            self.send_response(206)
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        cls = type(self)
        if cls.fail_after is not None and not cls.cut_done and start == 0:
            cls.cut_done = True
            self.wfile.write(body[:cls.fail_after])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class TestDownload(TmpTest):
    def serve(self, payload, **attrs):
        handler = type("H", (RangeHandler,), {"payload": payload, **attrs})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/file.bin"

    def test_download_complete_and_existing_file_is_not_fetched_again(self):
        payload = os.urandom(3 * 1024 * 1024 + 17)
        url = self.serve(payload)
        dest = os.path.join(self.tmp, "sub", "f.bin")
        D.download_file(url, dest, log=lambda m: None)
        self.assertEqual(read_bytes(dest), payload)
        self.assertFalse(os.path.exists(dest + ".part"))
        size = os.path.getsize(dest)
        D.download_file("http://127.0.0.1:1/never", dest, log=lambda m: None)          # would fail if it tried
        self.assertEqual(os.path.getsize(dest), size)

    def test_download_resumes_from_a_part_file(self):
        payload = os.urandom(2 * 1024 * 1024 + 5)
        url = self.serve(payload)
        dest = os.path.join(self.tmp, "f.bin")
        with open(dest + ".part", "wb") as f:
            f.write(payload[:1000003])
        D.download_file(url, dest, log=lambda m: None)
        self.assertEqual(read_bytes(dest), payload)

    def test_download_resumes_after_a_cut_connection(self):
        payload = os.urandom(2 * 1024 * 1024)
        url = self.serve(payload, fail_after=300000)
        dest = os.path.join(self.tmp, "f.bin")
        with unittest.mock.patch("time.sleep"):
            D.download_file(url, dest, log=lambda m: None)
        self.assertEqual(read_bytes(dest), payload)

    def test_server_ignoring_range_restarts_cleanly(self):
        payload = os.urandom(1024 * 1024 + 3)
        url = self.serve(payload, ignore_range=True)
        dest = os.path.join(self.tmp, "f.bin")
        with open(dest + ".part", "wb") as f:
            f.write(b"stale bytes")
        D.download_file(url, dest, log=lambda m: None)
        self.assertEqual(read_bytes(dest), payload)

    def test_textvqa_files_uses_a_manual_copy(self):
        d = os.path.join(self.tmp, "raw")
        os.makedirs(d)
        for url in D.TEXTVQA_URLS.values():
            with open(os.path.join(d, os.path.basename(url)), "wb") as f:
                f.write(b"x")
        paths = D.textvqa_files(d, log=lambda m: None)                                  # nothing is downloaded: the files are there
        self.assertEqual(sorted(paths), ["images_zip", "train_json", "val_json"])


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
