"""
Tests for the opt-in options of image_to_text.py (CHANGELOG_image_to_text.md, Round 2): IMG2T_INIT_PREFIX (start from the weights of an earlier stage),
the text layer, the stage-0 decoder configuration, the VQA reward, the extended data path through the script's own entry points (ensure_dataset_ready,
load_rows, the progress guard), and a tiny end-to-end train on the CPU that starts from fabricated `ocr2t_*` weights. Defaults are checked too: with
no option set the script must behave as before.
Everything runs in temporary folders (WEIGHTS_DIR, PROGRESS_PATH, STUDY_DIR, DATA_DIR are patched); the project's real weights/ and progress files are
compared before and after.
    <environment with torch, pillow, pyarrow, sentencepiece> test_image_to_text_ext.py -v
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for k in list(os.environ):
    if k.startswith("IMG2T_"):
        del os.environ[k]

import image_to_text as it  # noqa: E402
import img2t_data as D  # noqa: E402
import text_escape  # noqa: E402
import test_img2t_data as TD  # noqa: E402  (the fake Hub and releases)
TD.Image = __import__("PIL.Image", fromlist=["Image"])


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


class Tmp(unittest.TestCase):
    """A temporary weights folder, progress file, study folder and data folder patched into the module; the text layer cache is reset around each test."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="img2t_ext_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.weights = os.path.join(self.tmp, "weights")
        os.makedirs(self.weights)
        for name, val in (("WEIGHTS_DIR", self.weights), ("PROGRESS_PATH", os.path.join(self.tmp, "progress.json")),
                          ("STUDY_DIR", os.path.join(self.tmp, "study")), ("DATA_DIR", os.path.join(self.tmp, "data"))):
            p = mock.patch.object(it, name, val)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(it, "INIT_PREFIX", None)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ)
        p.start()
        self.addCleanup(p.stop)
        for var in ("IMG2T_TEXT_ESCAPE", "IMG2T_TEXT_ESCAPE_DIGITS", "IMG2T_IGNORE_STAGE0_CONFIG"):
            os.environ.pop(var, None)
        it.reset_text_layer()
        self.addCleanup(it.reset_text_layer)

    def touch_weights(self, name):
        with open(os.path.join(self.weights, name), "wb") as f:
            f.write(b"x")


# ------------------------------------------------------------------------------------------------------------------------------------ defaults
class TestDefaults(unittest.TestCase):
    def test_nothing_set_means_the_original_path(self):
        self.assertFalse(it.EXT_MODE)
        self.assertIsNone(it.DATA_MODE)
        self.assertIsNone(it.INIT_PREFIX)
        self.assertEqual(os.path.basename(it.TRAIN_DIR), "train")
        self.assertEqual(os.path.dirname(it.TRAIN_DIR), it.DATA_DIR.rstrip(os.sep))
        self.assertEqual(it.HYPERPARAMS["global"]["image_size"], 224, "the model input size is not part of this change")
        self.assertFalse(it.FULL_RES)
        self.assertEqual(it.FULL_RES_MAX_SIDE, 1024)
        self.assertEqual(tuple(it._load_image_tensor(TD.Image.new("RGB", (50, 30)), 24).shape), (1, 3, 24, 24), "the default is still the square squash")
        self.assertEqual(it.HYPERPARAMS["epochs"], 3)
        self.assertEqual(list(it.SOURCE_LOADERS), ["chartqa", "geoqa", "clevr", "ai2d", "scienceqa"])

    def test_old_rewards_unchanged(self):
        self.assertEqual(it.compute_reward_metric("clevr", "2", "2", "2"), 1.0)
        self.assertEqual(it.compute_reward_metric("clevr", "3", "2", "2"), 0.0)
        self.assertEqual(it.compute_reward_metric("chartqa", "41.9", "42", "42"), 1.0)          # relaxed accuracy, 5 %
        self.assertEqual(it.compute_reward_metric("geoqa", "B", "B", "B"), 1.0)
        self.assertEqual(it.compute_reward_metric("ai2d", "A", "B", "B"), 0.0)

    def run_import(self, env, code="print('OK', it.EXT_MODE, os.path.basename(it.EXT_DIR) if it.EXT_MODE else '-')"):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("IMG2T_")}
        clean.update(env)
        return subprocess.run([sys.executable, "-c", f"import os, sys; sys.path[:0] = [{ROOT!r}, {ROOT!r}+'/tests', {ROOT!r}+'/tools', {ROOT!r}+'/training_scripts']; import image_to_text as it; {code}"],
                              capture_output=True, text=True, env=clean, timeout=300)

    def test_import_time_option_errors(self):
        r = self.run_import({"IMG2T_CAP": "5"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("IMG2T_CAP set without IMG2T_SOURCES", r.stderr)
        r = self.run_import({"IMG2T_SOURCES": "clevr,ai2d"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("licence", r.stderr)
        r = self.run_import({"IMG2T_SOURCES": "clevr,gqa", "IMG2T_CAP": "-3"})
        self.assertNotEqual(r.returncode, 0)

    def test_import_time_full_res_options(self):
        r = self.run_import({"IMG2T_FULL_RES": "yes"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("IMG2T_FULL_RES must be 0 or 1", r.stderr)
        r = self.run_import({"IMG2T_FULL_RES_MAX_SIDE": "800"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("without IMG2T_FULL_RES=1", r.stderr)
        r = self.run_import({"IMG2T_FULL_RES": "1", "IMG2T_FULL_RES_MAX_SIDE": "10"})
        self.assertNotEqual(r.returncode, 0)
        r = self.run_import({"IMG2T_FULL_RES": "1", "IMG2T_FULL_RES_MAX_SIDE": "800"}, "print('OK', it.FULL_RES, it.FULL_RES_MAX_SIDE)")
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("OK True 800", r.stdout)

    def test_import_time_extended_mode(self):
        r = self.run_import({"IMG2T_SOURCES": "gqa,clevr", "IMG2T_CAP": "150000", "IMG2T_INIT_PREFIX": "ocr2t"},
                            "print('OK', it.EXT_MODE, os.path.basename(it.EXT_DIR), os.path.basename(it.TRAIN_DIR), os.path.basename(it.VAL_DIR), it.INIT_PREFIX)")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertIn("OK True ext_clevr+gqa_cap150000_val2000_side1024_s42 train val ocr2t", r.stdout)


# ------------------------------------------------------------------------------------------------------------------------------------ reward
class TestReward(Tmp):
    def test_vqa_accuracy(self):
        humans = ["yes"] * 6 + ["no"] * 3 + ["maybe"]
        self.assertEqual(it.vqa_accuracy("yes", humans), 1.0)
        self.assertEqual(it.vqa_accuracy("Yes.", humans), 1.0)                                 # normalised
        self.assertEqual(it.vqa_accuracy("no", humans), 1.0)                                   # three humans said it
        self.assertAlmostEqual(it.vqa_accuracy("maybe", humans), 1 / 3)
        self.assertEqual(it.vqa_accuracy("blue", humans), 0.0)
        self.assertEqual(it.vqa_accuracy("", humans), 0.0)
        self.assertEqual(it.vqa_accuracy("the stop", ["stop", "stop", "stop"]), 1.0)           # articles are dropped

    def test_vqa_sources_use_the_repeats_in_aux(self):
        aux = "|".join(["red"] * 2 + ["blue"] * 8)
        for src in ("vqav2", "textvqa"):
            self.assertAlmostEqual(it.compute_reward_metric(src, "red", "blue", aux), 2 / 3)
            self.assertEqual(it.compute_reward_metric(src, "blue", "blue", aux), 1.0)
        self.assertEqual(it.compute_reward_metric("clevr_math", "3", "3", "3"), 1.0)
        self.assertEqual(it.compute_reward_metric("gqa", "Red", "red", "red"), 1.0)

    def test_reward_is_judged_on_plain_text_when_the_layer_is_on(self):
        it._LAYER["layer"] = text_escape.settings_record(False)
        esc = text_escape.escape("x*y")
        self.assertNotEqual(esc, "x*y")
        self.assertEqual(it.compute_reward_metric("gqa", esc, esc, esc), 1.0)
        self.assertEqual(it.compute_reward_metric("gqa", esc, "x@sz", "x@sz"), 0.0)
        aux = "|".join([text_escape.escape("a*b")] * 3)
        self.assertEqual(it.compute_reward_metric("vqav2", text_escape.escape("a*b"), text_escape.escape("a*b"), aux), 1.0)


# ------------------------------------------------------------------------------------------------------------------------------------ text layer
class TestLayer(Tmp):
    def test_off_without_marker_or_prefix(self):
        self.assertIsNone(it.text_layer())
        self.assertEqual(it.display_text("a@sb"), "a@sb")

    def test_follows_the_marker_of_the_init_weights(self):
        text_escape.write_marker(self.weights, "ocr2t", text_escape.settings_record(False))
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            self.assertEqual(it.text_layer(), {"version": "v1", "digits": False})
            self.assertEqual(it.display_text("a@sb"), "a*b")

    def test_unmarked_init_weights_mean_off(self):
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            self.assertIsNone(it.text_layer())

    def test_explicit_value_contradicting_the_init_weights_raises(self):
        text_escape.write_marker(self.weights, "ocr2t", text_escape.settings_record(False))
        os.environ["IMG2T_TEXT_ESCAPE"] = "0"
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            with self.assertRaisesRegex(ValueError, "IMG2T_TEXT_ESCAPE"):
                it.text_layer()
        it.reset_text_layer()
        os.environ["IMG2T_TEXT_ESCAPE"] = "1"
        with mock.patch.object(it, "INIT_PREFIX", None):
            with self.assertRaisesRegex(ValueError, "IMG2T_TEXT_ESCAPE"):
                it.text_layer()                                  # asks for the layer, but a fresh start has none: the two disagree

    def test_own_weights_win_over_the_init_prefix(self):
        text_escape.write_marker(self.weights, "ocr2t", text_escape.settings_record(False))
        self.touch_weights("img2t_expert_registry_latest_epoch_0000_batch_0000005.pt")
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            self.assertIsNone(it.text_layer(), "img2t_* weights exist and have no marker: they were trained without the layer")
        it.reset_text_layer()
        text_escape.write_marker(self.weights, "img2t", text_escape.settings_record(True))
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            self.assertEqual(it.text_layer(), {"version": "v1", "digits": True})

    def test_rows_to_layer_converts_text_and_shares_images(self):
        rows = [{"input": "what is 2*3?", "target": "6", "aux": "6|six*", "source": "gqa", "image": object()}]
        self.assertIs(it.rows_to_layer(rows), rows)              # off: untouched
        it._LAYER["layer"] = text_escape.settings_record(False)
        out = it.rows_to_layer(rows)
        self.assertEqual(out[0]["input"], text_escape.escape("what is 2*3?"))
        self.assertEqual(out[0]["aux"], "6|" + text_escape.escape("six*"))
        self.assertIs(out[0]["image"], rows[0]["image"])
        self.assertEqual(rows[0]["input"], "what is 2*3?", "the original row is not modified")


# ------------------------------------------------------------------------------------------------------------------------------------ images
class TestImageTensor(Tmp):
    def test_pil_dict_and_ref(self):
        from PIL import Image
        raw = TD.image_bytes((50, 30), (10, 200, 30))
        pil = Image.open(io.BytesIO(raw))
        a = it._load_image_tensor(pil, 16)
        b = it._load_image_tensor({"bytes": raw, "path": None}, 16)
        w = D.SourceWriter(os.path.join(self.tmp, "src"), 1024, log=lambda m: None)
        w.image("s/a", raw)
        w.close({"source": "s"})
        store = D.ImageStore([os.path.join(self.tmp, "src")])
        c = it._load_image_tensor(D.ImageRef(store, "s/a"), 16)
        for t in (a, b, c):
            self.assertEqual(tuple(t.shape), (1, 3, 16, 16))
            self.assertTrue(0.0 <= float(t.min()) and float(t.max()) <= 1.0)
        self.assertTrue(torch.equal(a, b) and torch.equal(a, c))
        self.assertAlmostEqual(float(c[0, 1].mean()), 200 / 255, places=2)


class TestFullRes(Tmp):
    """IMG2T_FULL_RES=1: the model gets every image at its own size and aspect ratio (bounded by FULL_RES_MAX_SIDE)."""

    def img(self, w, h):
        return TD.Image.new("RGB", (w, h), (10, 120, 200))

    def test_native_size_and_aspect_kept(self):
        with mock.patch.object(it, "FULL_RES", True):
            for (w, h) in ((50, 30), (30, 50), (7, 9), (640, 480), (1024, 1024)):
                t = it._load_image_tensor(self.img(w, h), 224)
                self.assertEqual(tuple(t.shape), (1, 3, h, w), (w, h))
            self.assertAlmostEqual(float(t[0, 2].mean()), 200 / 255, places=2)

    def test_larger_than_the_bound_is_scaled_down_keeping_aspect(self):
        with mock.patch.object(it, "FULL_RES", True), mock.patch.object(it, "FULL_RES_MAX_SIDE", 64):
            self.assertEqual(tuple(it._load_image_tensor(self.img(400, 200), 224).shape), (1, 3, 32, 64))
            self.assertEqual(tuple(it._load_image_tensor(self.img(100, 300), 224).shape), (1, 3, 64, 21))
            self.assertEqual(tuple(it._load_image_tensor(self.img(64, 64), 224).shape), (1, 3, 64, 64))     # at the bound: untouched

    def test_image_size_is_ignored_when_on_and_used_when_off(self):
        im = self.img(50, 30)
        with mock.patch.object(it, "FULL_RES", True):
            self.assertEqual(tuple(it._load_image_tensor(im, 16).shape), (1, 3, 30, 50))
        self.assertEqual(tuple(it._load_image_tensor(im, 16).shape), (1, 3, 16, 16))

    def test_the_model_takes_native_sizes_of_any_aspect(self):
        m = it.build_model("cpu", D_MODEL, False)
        m.eval()
        with mock.patch.object(it, "FULL_RES", True), torch.no_grad():
            for (w, h) in ((40, 24), (96, 160), (200, 37)):
                x = it._load_image_tensor(self.img(w, h), 224)
                state = it.encode_to_state(m, x, "what is this?")
                self.assertEqual(state.dim(), 3)
                self.assertEqual(state.shape[-1], D_MODEL)
                self.assertTrue(bool(torch.isfinite(state).all()))


# ------------------------------------------------------------------------------------------------------------------------------------ stage-0 config
class TestStage0(Tmp):
    def test_applies_config_env_and_respects_ignore(self):
        path = os.path.join(self.tmp, "stage0_winner.json")
        with open(path, "w") as f:
            json.dump({"config_env": {"T2T_X": 3, "T2T_Y": None, "T2T_Z": "gate"}}, f)
        env = {}
        self.assertIsNotNone(it.apply_stage0_winner_env(path, env))
        self.assertEqual(env, {"T2T_X": "3", "T2T_Z": "gate"})
        env = {"IMG2T_IGNORE_STAGE0_CONFIG": "1"}
        self.assertIsNone(it.apply_stage0_winner_env(path, env))
        self.assertEqual(env, {"IMG2T_IGNORE_STAGE0_CONFIG": "1"})
        self.assertIsNone(it.apply_stage0_winner_env(os.path.join(self.tmp, "missing.json"), {}))

    def test_tolerant_load(self):
        class Strict:
            calls = []

            def load_weights(self, path, map_location=None, strict=True):
                Strict.calls.append(strict)
                if strict:
                    raise RuntimeError("Error(s) in loading state_dict: Missing key(s) in state_dict: x")
                return "loaded"

        self.assertEqual(it._load_tolerant(Strict(), "/w/x.pt", "cpu"), "loaded")
        self.assertEqual(Strict.calls, [True, False])

        class Broken:
            def load_weights(self, path, map_location=None, strict=True):
                raise ValueError("boom")

        with self.assertRaisesRegex(ValueError, "boom"):
            it._load_tolerant(Broken(), "/w/x.pt", "cpu")


# ------------------------------------------------------------------------------------------------------------------------------------ warm start
D_MODEL = 64


def first_param(module):
    return next(iter(module.parameters()))


def fingerprint(model):
    return {"combine": float(sum(p.double().sum() for p in model.combine.parameters())),
            "router": float(sum(p.double().sum() for p in model.router.parameters())),
            "experts": float(sum(p.double().sum() for p in model.expert_registry.parameters()))}


def store(model, directory, prefix, tag="best", epoch=3, val=1.5):
    name = f"_{tag}_epoch_{epoch:04d}_complete_valLoss{val:.4f}.pt"
    model.combine.store_weights(directory, f"{prefix}_combine{name}")
    model.router.store_weights(directory, f"{prefix}_router{name}")
    model.expert_registry.store_weights(directory, f"{prefix}_expert_registry{name}")


def make_stage_weights(directory, prefix, fill, **kw):
    """Weights of a built model with every trainable parameter set to `fill`, stored under `prefix`; returns their fingerprint."""
    m = it.build_model("cpu", D_MODEL, False)
    with torch.no_grad():
        for mod in (m.combine, m.router, m.expert_registry):
            for p in mod.parameters():
                p.fill_(fill)
    store(m, directory, prefix, **kw)
    return fingerprint(m)


class TestWarmStart(Tmp):
    def test_init_prefix_loads_combine_router_and_decoder(self):
        ref = make_stage_weights(self.weights, "ocr2t", 0.25)
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            fp = fingerprint(it.build_model("cpu", D_MODEL, False))
        self.assertEqual(fp, ref)

    def test_without_init_prefix_the_start_is_random(self):
        ref = make_stage_weights(self.weights, "ocr2t", 0.25)
        fp = fingerprint(it.build_model("cpu", D_MODEL, False))
        for k in ref:
            self.assertNotEqual(fp[k], ref[k], k)

    def test_own_weights_win_over_the_init_prefix(self):
        init = make_stage_weights(self.weights, "ocr2t", 0.25)
        own = make_stage_weights(self.weights, "img2t", 0.5)
        self.assertNotEqual(init, own)
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            fp = fingerprint(it.build_model("cpu", D_MODEL, False))
        self.assertEqual(fp, own)

    def test_best_is_preferred_then_latest(self):
        make_stage_weights(self.weights, "ocr2t", 0.25, tag="latest", epoch=5, val=2.0)
        best = make_stage_weights(self.weights, "ocr2t", 0.75, tag="best", epoch=3, val=1.0)
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            self.assertEqual(fingerprint(it.build_model("cpu", D_MODEL, False)), best)

    def test_missing_init_weights_stop_the_run(self):
        with mock.patch.object(it, "INIT_PREFIX", "nope"):
            with self.assertRaisesRegex(RuntimeError, "IMG2T_INIT_PREFIX='nope'"):
                it.build_model("cpu", D_MODEL, False)

    def test_init_weights_are_never_deleted(self):
        make_stage_weights(self.weights, "ocr2t", 0.25)
        before = sorted(os.listdir(self.weights))
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            it.build_model("cpu", D_MODEL, False)
        self.assertEqual(sorted(os.listdir(self.weights)), before)


# ------------------------------------------------------------------------------------------------------------------------------------ extended data through the script
class ExtTmp(Tmp):
    def setUp(self):
        super().setUp()
        self.world = TD.World(os.path.join(self.tmp, "world"), sources=["clevr", "gqa", "textvqa", "geoqa"], cap=4, val_cap=2)
        for name, val in (("EXT_MODE", True), ("DATA_MODE", self.world.mode), ("EXT_DIR", self.world.ext_dir),
                          ("TRAIN_DIR", os.path.join(self.world.ext_dir, "train")), ("VAL_DIR", os.path.join(self.world.ext_dir, "val")),
                          ("make_data_context", lambda: self.world.ctx)):
            p = mock.patch.object(it, name, val)
            p.start()
            self.addCleanup(p.stop)


class TestExtThroughTheScript(ExtTmp):
    def test_ensure_and_load(self):
        it.ensure_dataset_ready()
        self.assertTrue(D.ext_done(it.EXT_DIR, it.DATA_MODE))
        train, val = it.load_rows(it.TRAIN_DIR), it.load_rows(it.VAL_DIR)
        self.assertEqual({r["source"] for r in train}, {"clevr", "gqa", "textvqa", "geoqa"})
        self.assertGreater(len(val), 0)
        r = train[0]
        t = it._load_image_tensor(r["image"], 32)
        self.assertEqual(tuple(t.shape), (1, 3, 32, 32))
        n = len(self.world.hub.fetched)
        it.ensure_dataset_ready()
        self.assertEqual(len(self.world.hub.fetched), n)

    def test_load_applies_the_text_layer(self):
        it.ensure_dataset_ready()
        plain = [r for r in it.load_rows(it.TRAIN_DIR) if r["source"] == "clevr"]
        self.assertTrue(all("*" in r["input"] for r in plain))
        it._LAYER["layer"] = text_escape.settings_record(False)
        layered = [r for r in it.load_rows(it.TRAIN_DIR) if r["source"] == "clevr"]
        self.assertTrue(all("*" not in r["input"] and "@s" in r["input"] for r in layered))
        self.assertEqual(sorted(text_escape.unescape(r["input"]) for r in layered), sorted(r["input"] for r in plain))

    def test_progress_guard(self):
        it.check_data_mode(write=True)
        self.assertEqual(it.load_progress()["data_mode"], self.world.mode)
        it.check_data_mode(write=True)                                                      # the same options: fine
        other = dict(self.world.mode, cap=5)
        with mock.patch.object(it, "DATA_MODE", other):
            with self.assertRaisesRegex(RuntimeError, "records the extended data options"):
                it.check_data_mode()
        with mock.patch.object(it, "DATA_MODE", None):
            with self.assertRaisesRegex(RuntimeError, "IMG2T_SOURCES is not set"):
                it.check_data_mode()
        it.save_progress({"completed": []})                                                  # --reset_progress
        it.check_data_mode(write=False)
        self.assertNotIn("data_mode", it.load_progress())

    def test_guard_refuses_a_mix_on_a_finished_five_source_run(self):
        it.save_progress({"completed": ["tune"]})
        with self.assertRaisesRegex(RuntimeError, "five-source dataset"):
            it.check_data_mode()

    def test_guard_is_silent_without_options_and_a_clean_progress_file(self):
        with mock.patch.object(it, "DATA_MODE", None):
            it.check_data_mode()
            self.assertEqual(it.load_progress(), {"completed": []})


# ------------------------------------------------------------------------------------------------------------------------------------ end to end
class TestEndToEnd(ExtTmp):
    """A real train() on the CPU: a 64-wide model, 1 epoch over a handful of rows, starting from fabricated `ocr2t_*` weights with the text layer on."""

    def patches(self):
        hp = {"epochs": 1}
        g = {"d_model": D_MODEL, "image_size": 32, "half_precision_encoder": False, "eval_every_batches": 2, "checkpoint_every_batches": 1}
        for target, vals in ((it.HYPERPARAMS, hp), (it.HYPERPARAMS["global"], g)):
            p = mock.patch.dict(target, vals)
            p.start()
            self.addCleanup(p.stop)
        os.makedirs(it.STUDY_DIR, exist_ok=True)
        with open(os.path.join(it.STUDY_DIR, "image_to_text_best_hparams.json"), "w") as f:
            json.dump({"batch_size": 2, "learning_rate": 1e-3, "weight_decay": 0.01, "warmup_steps": 0, "label_smoothing": 0.0}, f)

    def test_train_from_init_weights_with_layer(self):
        self.patches()
        init = make_stage_weights(self.weights, "ocr2t", 0.01)
        text_escape.write_marker(self.weights, "ocr2t", text_escape.settings_record(False))
        it.ensure_dataset_ready()
        train_rows = it.load_rows(it.TRAIN_DIR)
        self.assertGreater(len(train_rows), 4)
        it.reset_text_layer()
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            self.assertEqual(it.text_layer(), {"version": "v1", "digits": False})
            with mock.patch("builtins.print") as pr:
                it.train("cpu")
            out = "\n".join(" ".join(str(a) for a in c.args) for c in pr.call_args_list)
        self.assertIn("text layer: {'version': 'v1', 'digits': False}", out)
        self.assertIn("initialised from ocr2t_combine_best_epoch_0003_complete_valLoss1.5000.pt", out)
        self.assertIn("initialised from ocr2t_expert_registry_best_epoch_0003_complete_valLoss1.5000.pt", out)
        self.assertIn("[reward-sample]", out)
        files = os.listdir(self.weights)
        for comp in ("combine", "router", "expert_registry", "text_output"):
            self.assertTrue(any(f.startswith(f"img2t_{comp}_latest") for f in files), comp)
            self.assertTrue(any(f.startswith(f"img2t_{comp}_best") for f in files), comp)
        self.assertTrue(os.path.isfile(os.path.join(self.weights, "img2t_text_escape.json")), "the stage hands its character space on")
        with open(os.path.join(self.weights, "img2t_text_escape.json")) as f:
            self.assertEqual(json.load(f), text_escape.settings_record(False))
        # the init weights are still there, untouched, and the trained weights moved away from them
        self.assertTrue(any(f.startswith("ocr2t_combine_best") for f in files))
        it.reset_text_layer()
        trained = it.build_model("cpu", D_MODEL, False)
        self.assertNotEqual(fingerprint(trained)["experts"], init["experts"])

    def test_full_res_with_cadence_knobs_trains_and_reports_speed(self):
        self.patches()
        it.ensure_dataset_ready()
        it.reset_text_layer()
        with mock.patch.dict(os.environ, {"IMG2T_CKPT_EVERY": "3", "IMG2T_EVAL_EVERY": "4"}), mock.patch.object(it, "FULL_RES", True), mock.patch("builtins.print") as pr:
            it.train("cpu")
        out = "\n".join(" ".join(str(a) for a in c.args) for c in pr.call_args_list)
        self.assertIn("image input: full size (longest side at most 1024 px", out)
        self.assertIn("checkpoint every 3 step(s), evaluation every 4 step(s)", out)
        self.assertRegex(out, r"\[epoch 0\] trained \d+ rows per rank in [\d.]+ min \([\d.]+ rows/s per rank")
        self.assertTrue(any(f.startswith("img2t_expert_registry_latest") for f in os.listdir(self.weights)))

    def test_cadence_knob_rejects_garbage(self):
        self.patches()
        it.ensure_dataset_ready()
        it.reset_text_layer()
        with mock.patch.dict(os.environ, {"IMG2T_CKPT_EVERY": "often"}):
            with self.assertRaisesRegex(ValueError, "IMG2T_CKPT_EVERY"):
                it.train("cpu")

    def test_train_without_init_prefix_is_the_unchanged_random_start(self):
        self.patches()
        it.ensure_dataset_ready()
        it.reset_text_layer()
        with mock.patch("builtins.print") as pr:
            it.train("cpu")
        out = "\n".join(" ".join(str(a) for a in c.args) for c in pr.call_args_list)
        self.assertIn("no combine checkpoint found; using a fresh", out)
        self.assertIn("text layer: off", out)
        self.assertIn("no IMG2T_INIT_PREFIX", out)
        self.assertFalse(os.path.exists(os.path.join(self.weights, "img2t_text_escape.json")), "no marker when the layer is off")

    def test_resume_uses_own_weights_not_the_init_prefix(self):
        self.patches()
        make_stage_weights(self.weights, "ocr2t", 0.01)
        it.ensure_dataset_ready()
        it.reset_text_layer()
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"), mock.patch("builtins.print"):
            it.train("cpu")
        trained = fingerprint(it.build_model("cpu", D_MODEL, False))          # no INIT_PREFIX here: only the img2t_* files can explain a non-random start
        it.reset_text_layer()
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"):
            again = fingerprint(it.build_model("cpu", D_MODEL, False))
        self.assertEqual(trained["experts"], again["experts"], "with img2t_* weights present the init prefix is not used")


@unittest.skipUnless(__import__("importlib.util").util.find_spec("optuna"), "optuna is not installed here (it is on the cluster)")
class TestTuneRange(ExtTmp):
    def test_learning_rate_is_searched_in_the_warm_start_range(self):
        hp = {"tune_trials": 2, "tune_budget_batches": 2}
        g = {"d_model": D_MODEL, "image_size": 32, "half_precision_encoder": False, "tune_train_subset": 6, "tune_val_subset": 3}
        for target, vals in ((it.HYPERPARAMS, hp), (it.HYPERPARAMS["global"], g), (it.HYPERPARAMS["search_space"], {"batch_size": [2]})):
            p = mock.patch.dict(target, vals)
            p.start()
            self.addCleanup(p.stop)
        make_stage_weights(self.weights, "ocr2t", 0.01)
        it.ensure_dataset_ready()
        with mock.patch.object(it, "INIT_PREFIX", "ocr2t"), mock.patch("builtins.print") as pr:
            best = it.tune("cpu")
        out = "\n".join(" ".join(str(a) for a in c.args) for c in pr.call_args_list)
        self.assertIn("IMG2T_INIT_PREFIX is set: learning rate searched in (2e-05, 0.0003)", out)
        lo, hi = it.WARM_START_LR_RANGE
        self.assertTrue(lo <= best["learning_rate"] <= hi, best)


if __name__ == "__main__":
    unittest.main()
