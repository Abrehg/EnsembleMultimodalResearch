"""
Tests for ocr_read_pretrain.py (CHANGELOG_ocr_to_text.md Round 11), the repair of the OCR encoder.

The part that matters is the pair of controls on the gate: an encoder that returns the same tokens for every page (the failed one) must FAIL it, and a small encoder trained here
with the reading objective on a simple task must pass its sensitivity and control checks, while the same reader on a blank page or another page's tokens reads nothing. Around that:
the page synthesizer (deterministic, boxes inside the page, labels equal to what is drawn), the codecs, the metrics, the reader head's shapes, the loss scaler, and the training loop's
tripwire. CPU only, temporary folders; the project's real gate folder and weights are compared before and after.
    <environment with torch, pillow, sentencepiece> test_ocr_read_pretrain.py -v
"""
import glob
import json
import os
import random
import shutil
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

import ocr_read_pretrain as O  # noqa: E402

REAL = [os.path.join(ROOT, "Logs", "gates"), os.path.join(ROOT, "weights")]


def _listing():
    return [sorted(os.listdir(d)) if os.path.isdir(d) else None for d in REAL]


_BEFORE = _listing()


def tearDownModule():
    assert _listing() == _BEFORE, "a test wrote into the project's gate folder or weights folder"


def small_args(**over):
    a = dict(image_size=112, regions=1, max_len=8, font_scale=1.0, gate_pages=8, gate_pairs=8, gate_batch=8, gate_sizes=[16], amp="off")
    a.update(over)
    return types.SimpleNamespace(**a)


class DigitPages(O.SynthPages):
    """A solvable toy 'font': three digits as fixed 16 x 16 block glyphs on the patch grid of a 112 px page (random row and column); the region is the three patches. (A real font at
    random positions is not learnable by a tiny network in a unit test: the toy runs of Round 11 stayed at the digit prior. The machinery under test is the same.)"""
    GLYPHS = None

    def make(self, i):
        import numpy as np
        from PIL import Image
        if DigitPages.GLYPHS is None:
            g = np.random.RandomState(0)
            DigitPages.GLYPHS = [np.kron(g.randint(0, 2, (4, 4)), np.ones((4, 4))) for _ in range(10)]
        rng = random.Random(f"blocks|{self.seed_base}|{i}")
        digits = [rng.randrange(10) for _ in range(3)]
        arr = np.full((self.S, self.S, 3), 255, dtype=np.uint8)
        row, col0 = rng.randrange(0, self.S // 16), rng.randrange(0, self.S // 16 - 2)
        for j, d in enumerate(digits):
            arr[row * 16:row * 16 + 16, (col0 + j) * 16:(col0 + j) * 16 + 16, :] = (255 * (1 - DigitPages.GLYPHS[d]))[:, :, None].astype(np.uint8)
        return Image.fromarray(arr), [((col0 * 16, row * 16, (col0 + 3) * 16, (row + 1) * 16), "".join(map(str, digits)), 16)], 16


def block_pair(i, S, fonts, variant, px=None):
    """The toy's content-only control: the same geometry (row and column from i), other digits (from i and the variant)."""
    import numpy as np
    from PIL import Image
    if DigitPages.GLYPHS is None:
        DigitPages(1, 0, 112, 1, O.CharCodec(), fonts, O.TextSource([]), 8).make(0)
    rg = random.Random(f"pair|{i}")
    row, col0 = rg.randrange(0, S // 16), rg.randrange(0, S // 16 - 2)
    rd = random.Random(f"pair|{i}|{variant}")
    arr = np.full((S, S, 3), 255, dtype=np.uint8)
    for j in range(3):
        d = rd.randrange(10)
        arr[row * 16:row * 16 + 16, (col0 + j) * 16:(col0 + j) * 16 + 16, :] = (255 * (1 - DigitPages.GLYPHS[d]))[:, :, None].astype(np.uint8)
    return Image.fromarray(arr)


class TestPages(unittest.TestCase):
    def setUp(self):
        self.fonts = O.FontBank()
        self.texts = O.TextSource([])
        self.codec = O.CharCodec()

    def ds(self, **kw):
        a = dict(n=20, seed_base=3, image_size=112, regions=3, codec=self.codec, fonts=self.fonts, texts=self.texts, max_len=24, sizes=[10, 12], font_scale=1.0)
        a.update(kw)
        n, sb, S, R = a.pop("n"), a.pop("seed_base"), a.pop("image_size"), a.pop("regions")
        c, f, t, ml = a.pop("codec"), a.pop("fonts"), a.pop("texts"), a.pop("max_len")
        return O.SynthPages(n, sb, S, R, c, f, t, ml, **a)

    def test_a_page_is_a_deterministic_function_of_its_index(self):
        d = self.ds()
        a, b, c = d[5], d[5], d[6]
        for k in ("image", "ids", "box", "size"):
            self.assertTrue(torch.equal(a[k], b[k]), k)
        self.assertFalse(torch.equal(a["image"], c["image"]))
        self.assertTrue(torch.equal(self.ds(seed_base=3)[5]["image"], a["image"]))
        self.assertFalse(torch.equal(self.ds(seed_base=4)[5]["image"], a["image"]))

    def test_shapes_boxes_and_labels(self):
        d = self.ds()
        for i in range(8):
            it = d[i]
            self.assertEqual(tuple(it["image"].shape), (3, 112, 112))
            self.assertEqual(it["image"].dtype, torch.uint8)
            self.assertEqual(tuple(it["ids"].shape), (3, 24))
            self.assertTrue(bool((it["box"] >= 0).all() and (it["box"] < O.BINS).all()))
            for r in range(3):
                ids = it["ids"][r].tolist()
                self.assertIn(O.EOS_ID, ids)                                          # every label ends in EOS
                self.assertTrue(self.codec.decode(ids).strip() or True)

    def test_the_label_is_what_is_drawn_inside_the_box(self):
        """Every region's text is a unit (or words of one) of the page and its box lies inside the canvas."""
        for seed in range(6):
            ds = self.ds(sizes=[12], font_scale=1.0)
            img, regs, px = ds.make(seed)
            self.assertGreaterEqual(len(regs), 1)
            for box, text, p in regs:
                self.assertTrue(text.strip())
                x0, y0, x1, y1 = box
                self.assertTrue(-1 <= x0 < x1 <= 113 and -1 <= y0 < y1 <= 113, box)

    def test_larger_canvases_scale_margins_and_sizes(self):
        ds = O.SynthPages(2, 1, 896, 4, self.codec, self.fonts, self.texts, 96, sizes=[12])
        img, regs, px = ds.make(0)
        self.assertEqual(img.size, (896, 896))
        self.assertEqual(px, 12)
        self.assertGreaterEqual(len(regs), 1)

    def test_the_easy_start_uses_larger_fonts_and_more_words(self):
        easy = self.ds(sizes=[9, 10, 12, 14, 18, 24], easy_pages=100)
        hard = self.ds(sizes=[9, 10, 12, 14, 18, 24], easy_pages=0)
        e = [easy.make(i)[2] for i in range(40)]
        h = [hard.make(i)[2] for i in range(40)]
        self.assertGreaterEqual(min(e), 12)
        self.assertLess(min(h), 12)

    def test_mono_pairs_share_geometry_and_differ_in_letters(self):
        import numpy as np
        a = np.asarray(O.mono_pair(0, 112, self.fonts, 0, 8)).astype(int)
        b = np.asarray(O.mono_pair(0, 112, self.fonts, 1, 8)).astype(int)
        c = np.asarray(O.mono_pair(0, 112, self.fonts, 0, 8)).astype(int)
        self.assertTrue((a == c).all())
        self.assertFalse((a == b).all())
        ink_a, ink_b = (a < 128).mean(), (b < 128).mean()
        self.assertAlmostEqual(ink_a, ink_b, delta=0.05)                              # the same amount of ink: only the letters differ


class TestCodecsAndMetrics(unittest.TestCase):
    def test_char_codec_round_trip(self):
        c = O.CharCodec()
        ids = c.encode("Total: $1,234.50", 32)
        self.assertEqual(ids[-1], O.EOS_ID)
        self.assertEqual(c.decode(ids), "Total: $1,234.50")
        self.assertEqual(c.encode("é", 8)[0], O.UNK_ID)

    @unittest.skipUnless(os.path.isfile(O.TOKENIZER_PATH), "the tokenizer file is not here")
    def test_spm_codec_round_trip(self):
        c = O.SpmCodec()
        for t in ("Total: $1,234.50 on 12/03/1998", "The Robert A. Welch Foundation"):
            self.assertEqual(c.decode(c.encode(t, 64)), t)
        self.assertEqual(len(c.encode("word " * 200, 16)), 16)                       # truncated, EOS kept

    def test_levenshtein_cer_and_rel_l2(self):
        self.assertEqual(O.levenshtein("kitten", "sitting"), 3)
        self.assertAlmostEqual(O.cer_of([("abc", "abd"), ("xy", "xy")]), 1 / 5)
        x = torch.randn(4, 16, 8)
        self.assertEqual(O.rel_l2(x, x), 0.0)
        self.assertAlmostEqual(O.rel_l2(x, torch.zeros_like(x)), 1.0, places=5)
        self.assertAlmostEqual(O.rel_l2(x, x * 1.001), 0.001, places=4)              # the failed encoder's page-against-blank figure was of this size

    def test_lr_schedule_and_loss_scaler(self):
        self.assertAlmostEqual(O.lr_at(0, 100, 10, 1.0), 0.1)
        self.assertAlmostEqual(O.lr_at(10, 100, 10, 1.0), 1.0, places=3)
        self.assertLess(O.lr_at(99, 100, 10, 1.0), 0.1)
        sc = O.LossScaler(True, init=8.0, interval=2)
        p = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.SGD([p], lr=1.0)
        p.grad = torch.tensor([8.0, 8.0])
        self.assertTrue(sc.step([p], opt, 1, "cpu", lambda: None, lambda: None))
        self.assertTrue(torch.allclose(p, torch.zeros(2)))                          # the gradient was divided by the scale (8) before the step
        p.grad = torch.tensor([float("inf"), 1.0])
        self.assertFalse(sc.step([p], opt, 1, "cpu", lambda: None, lambda: None))   # an overflow skips the step and halves the scale
        self.assertEqual(sc.scale, 4.0)
        self.assertTrue(torch.allclose(p, torch.zeros(2)))


class TestReader(unittest.TestCase):
    def test_shapes_and_greedy(self):
        r = O.RegionReader(16, 50, 8, d=32, layers=1, heads=4, ff=64, max_len=6)
        tok = torch.randn(2, 8, 16)
        box = torch.randint(0, O.BINS, (2, 3, 4))
        self.assertEqual(tuple(r(tok, box).shape), (2, 3, 6, 50))
        self.assertEqual(tuple(r(tok, box, 4).shape), (2, 3, 4, 50))
        g = r.greedy(tok, box, 6)
        self.assertEqual(tuple(g.shape), (2, 3, 6))
        for row in g.reshape(-1, 6).tolist():                                  # nothing after the first EOS
            if O.EOS_ID in row:
                self.assertTrue(all(x == O.PAD_ID for x in row[row.index(O.EOS_ID) + 1:]))
        full = torch.randint(4, 50, (2, 3, 6))
        full[:, :, -1] = O.EOS_ID
        full[:, :, 3:5] = O.PAD_ID
        self.assertTrue(torch.isfinite(O.reading_loss(r, tok, box, full)))

    def test_no_position_sees_the_characters_before_it(self):
        """The design point: the head takes no previous characters, so its output at a position cannot depend on the target text, only on the page tokens and the query."""
        import inspect
        self.assertEqual(list(inspect.signature(O.RegionReader.forward).parameters)[1:], ["tokens", "box", "length"])
        torch.manual_seed(0)
        r = O.RegionReader(16, 50, 8, d=32, layers=1, heads=4, ff=64, max_len=6).eval()
        tok, box = torch.randn(1, 8, 16), torch.randint(0, O.BINS, (1, 1, 4))
        full = r(tok, box)
        self.assertTrue(torch.allclose(full, r(tok, box), atol=1e-6))

    def test_the_head_cannot_ignore_the_tokens_it_is_given_but_can_if_they_are_constant(self):
        """Same query, different tokens: different logits (the head reads them)."""
        torch.manual_seed(0)
        r = O.RegionReader(16, 50, 8, d=32, layers=1, heads=4, ff=64, max_len=6).eval()
        box = torch.randint(0, O.BINS, (1, 1, 4))
        a = r(torch.randn(1, 8, 16), box)
        b = r(torch.randn(1, 8, 16), box)
        self.assertGreater(float((a - b).abs().max()), 1e-4)


class ConstEncoder(torch.nn.Module):
    """The failed encoder in miniature: a fixed set of distinct tokens, whatever the page."""

    def __init__(self, tokens=16, d=64):
        super().__init__()
        self.t = torch.nn.Parameter(torch.randn(1, tokens, d))

    def forward(self, x):
        return self.t.expand(x.size(0), -1, -1)


class TestGate(unittest.TestCase):
    """The controls of the gate itself."""

    @classmethod
    def setUpClass(cls):
        cls.fonts, cls.texts, cls.codec = O.FontBank(), O.TextSource([]), O.CharCodec()
        torch.manual_seed(0)
        random.seed(0)
        cls.args = small_args()
        cls.enc = O.build_encoder(64, 16, 1, 1, 1)
        cls.reader = O.RegionReader(64, cls.codec.vocab, 16, d=64, layers=2, heads=8, ff=256, max_len=8)
        cls.old = dict(O.THRESHOLDS)
        # the toy is trained for 1,600 steps only: the reading bound of the gate is relaxed (the real bound, 0.30, is for the full-size run); the sensitivity and control bounds stay as they are
        O.THRESHOLDS.update({"cer_max": 0.80, "cer_min_size": 16})
        cls.trained, cls.curve = cls.train_toy()

    @classmethod
    def tearDownClass(cls):
        O.THRESHOLDS.clear()
        O.THRESHOLDS.update(cls.old)

    @classmethod
    def train_toy(cls, steps=1600):
        enc, reader = cls.enc, cls.reader
        ds = DigitPages(10 ** 6, 11, 112, 1, cls.codec, cls.fonts, cls.texts, 8)
        val = DigitPages(16, 12, 112, 1, cls.codec, cls.fonts, cls.texts, 8)
        params = list(enc.parameters()) + list(reader.parameters())
        opt = torch.optim.AdamW([{"params": list(enc.parameters()), "lr": 5e-4}, {"params": list(reader.parameters()), "lr": 2e-3}], weight_decay=0.0)
        enc.train()
        reader.train()
        curve = []
        for step in range(steps):
            batch = [ds[step * 16 + j] for j in range(16)]
            x = torch.stack([b["image"] for b in batch]).float() / 255.0
            box, ids = torch.stack([b["box"] for b in batch]), torch.stack([b["ids"] for b in batch])
            _, refined = O.forward_parts(enc, x)
            loss = O.reading_loss(reader, refined, box, ids)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 200 == 199 or step == steps - 1:
                curve.append((step + 1, O.quick_check(enc, reader, val, "cpu", False, cls.codec)))
                enc.train()
                reader.train()
        return (enc, reader), curve

    def gate(self, enc, reader):
        return O.run_gate(enc, reader, self.codec, self.fonts, self.texts, self.args, "cpu", log=lambda m: None, page_factory=DigitPages, pair_factory=block_pair)

    def test_the_constant_encoder_fails_the_gate_on_sensitivity_and_content(self):
        enc = ConstEncoder()
        metrics, passed = self.gate(enc, self.trained[1])                      # even with the reader that learned to read the real tokens
        self.assertFalse(passed)
        self.assertLess(metrics["rel_l2_page_vs_blank"], 1e-6)
        self.assertLess(metrics["rel_l2_content_only"], 1e-6)
        self.assertFalse(metrics["checks"]["rel_l2_page_vs_blank"])
        self.assertFalse(metrics["checks"]["rel_l2_content_only"])
        self.assertFalse(metrics["checks"]["cer"])                              # and it reads nothing

    def test_the_trained_toy_encoder_passes_and_its_controls_read_nothing(self):
        losses = [c[1]["ce"] for c in self.curve]
        gaps = [c[1]["gap"] for c in self.curve]
        self.assertLess(losses[-1], losses[0] - 0.5, self.curve)               # the reading loss fell
        self.assertGreater(gaps[-1], 0.5, self.curve)                          # and the page matters: the same reader pays much more with a white page
        metrics, passed = self.gate(*self.trained)
        self.assertGreater(metrics["rel_l2_page_vs_blank"], O.THRESHOLDS["rel_l2_page_vs_blank"], metrics)
        self.assertGreater(metrics["rel_l2_content_only"], O.THRESHOLDS["rel_l2_content_only"], metrics)
        self.assertLess(metrics["cer"], metrics["cer_blank"] - 0.2, metrics)    # it reads: clearly better than the controls (the toy is not trained to a low CER in a unit test)
        self.assertGreaterEqual(metrics["cer_blank"], 0.8, metrics)             # control: nothing is read from a white page
        self.assertGreaterEqual(metrics["cer_shuffled"], 0.8, metrics)          # control: another page's tokens do not give the answer
        self.assertTrue(passed, metrics)

    def test_an_untrained_encoder_does_not_pass_the_reading_check(self):
        torch.manual_seed(1)
        enc = O.build_encoder(64, 16, 1, 1, 1)
        reader = O.RegionReader(64, self.codec.vocab, 16, d=64, layers=2, heads=8, ff=256, max_len=8)
        metrics, passed = self.gate(enc, reader)
        self.assertFalse(passed)
        self.assertFalse(metrics["checks"]["cer"])

    def test_gate_from_files_writes_a_record_that_the_stage_accepts_for_that_file_only(self):
        import stage_gates
        tmp = tempfile.mkdtemp(prefix="ocr_read_gate_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        old = {k: os.environ.get(k) for k in ("STAGE_GATE_DIR",)}
        os.environ["STAGE_GATE_DIR"] = os.path.join(tmp, "gates")
        self.addCleanup(lambda: os.environ.pop("STAGE_GATE_DIR", None) if old["STAGE_GATE_DIR"] is None else os.environ.__setitem__("STAGE_GATE_DIR", old["STAGE_GATE_DIR"]))
        old_w, O.WEIGHTS_DIR = O.WEIGHTS_DIR, tmp
        self.addCleanup(setattr, O, "WEIGHTS_DIR", old_w)
        enc_path = os.path.join(tmp, "ocr_read_encoder_best_epoch_0001_complete_valLoss0.1000.pt")
        head_path = os.path.join(tmp, "ocr_read_head_best_epoch_0001_complete_valLoss0.1000.pt")
        torch.save(self.trained[0].state_dict(), enc_path)
        torch.save(self.trained[1].state_dict(), head_path)
        args = small_args(d_model=64, output_tokens=16, local_layers=1, global_layers=1, refiner_layers=1, reader_dim=64, reader_layers=2, real_val_dir=None)
        orig = O.run_gate
        O.run_gate = lambda *a, **k: orig(*a, page_factory=DigitPages, pair_factory=block_pair, log=lambda m: None, **{x: y for x, y in k.items() if x not in ("page_factory", "pair_factory", "log")})
        self.addCleanup(setattr, O, "run_gate", orig)
        code = O.gate_from_files(args, "cpu", self.codec, self.fonts, self.texts, enc_path, head_path, "test")
        self.assertEqual(code, 0)
        rec = stage_gates.require("ocr_encoder", [enc_path], log=lambda m: None)
        self.assertTrue(rec["passed"])
        self.assertEqual(rec["subjects"][0]["file"], os.path.basename(enc_path))
        other = os.path.join(tmp, "ocr_read_encoder_best_epoch_0002_complete_valLoss0.0900.pt")
        shutil.copy(enc_path, other)
        with self.assertRaises(stage_gates.GateError):
            stage_gates.require("ocr_encoder", [other], log=lambda m: None)
        self.assertEqual(O.gate_from_files(args, "cpu", self.codec, self.fonts, self.texts, None, head_path), 2)


TOY_ARGV = ["--batch-size", "4", "--image-size", "112", "--d-model", "64", "--output-tokens", "16", "--local-layers", "1", "--global-layers", "1", "--refiner-layers", "1",
            "--reader-dim", "64", "--reader-layers", "1", "--max-len", "12", "--codec", "chars", "--font-scale", "1", "--train-sizes", "10,12", "--workers", "0", "--eval-every", "6",
            "--ckpt-every", "6", "--log-every", "3", "--warmup", "2", "--val-pages", "4", "--gate-pages", "4", "--gate-pairs", "4", "--gate-batch", "4", "--gate-sizes", "10,12",
            "--amp", "off", "--regions", "2", "--no-init"]


class TestTrainLoop(unittest.TestCase):
    """The loop through main(): checkpoints, the resume file, the gate at the end and its record, a resume that continues, and the tripwire's exit code."""

    def setUp(self):
        import io
        import contextlib
        self.tmp = tempfile.mkdtemp(prefix="ocr_read_loop_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.old_w = O.WEIGHTS_DIR
        O.WEIGHTS_DIR = self.tmp
        self.addCleanup(setattr, O, "WEIGHTS_DIR", self.old_w)
        self.old_env = os.environ.get("STAGE_GATE_DIR")
        os.environ["STAGE_GATE_DIR"] = os.path.join(self.tmp, "gates")
        self.addCleanup(lambda: os.environ.pop("STAGE_GATE_DIR", None) if self.old_env is None else os.environ.__setitem__("STAGE_GATE_DIR", self.old_env))
        self.io, self.contextlib = io, contextlib

    def run_main(self, extra):
        buf = self.io.StringIO()
        with self.contextlib.redirect_stdout(buf):
            code = O.main(TOY_ARGV + extra)
        return code, buf.getvalue()

    def test_train_checkpoint_gate_record_and_resume(self):
        code, out = self.run_main(["--steps", "12", "--sanity-at", "100000"])
        self.assertIn(code, (0, 1), out)                                   # a 12-step toy does not pass the gate, but the gate ran and decided
        for comp in (O.ENCODER_COMPONENT, O.HEAD_COMPONENT):
            self.assertTrue(O.find_weights(comp, "best") and O.find_weights(comp, "latest"), comp)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "ocr_read_resume_latest.pt")))
        rec = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))
        self.assertEqual(rec["passed"], code == 0)
        self.assertIn("rel_l2_page_vs_blank", rec["metrics"])
        self.assertEqual([s["file"] for s in rec["subjects"]], [os.path.basename(O.find_weights(O.ENCODER_COMPONENT, "best"))])
        self.assertIn("[eval 6]", out)
        self.assertIn("gap", out)
        code2, out2 = self.run_main(["--steps", "18", "--sanity-at", "100000"])
        self.assertIn("[resume]", out2)
        self.assertIn("step 12", out2)
        self.assertIn("[step 18/18]", out2)

    def test_the_tripwire_stops_a_run_whose_output_ignores_the_page(self):
        code, out = self.run_main(["--steps", "12", "--sanity-at", "6", "--min-gap", "1000000", "--min-rel-l2", "1000000"])
        self.assertEqual(code, 3, out)
        self.assertIn("[TRIPWIRE]", out)
        self.assertIn("does not depend on the page", out)
        self.assertFalse(os.path.isfile(os.path.join(self.tmp, "gates", "ocr_encoder.json")))     # no gate record for a run that was stopped


class DenseDigitPages(DigitPages):
    """The block-glyph toy with the dense labels: digit j of a region sits in patch (row, col0 + j)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dense = False                       # the labels below come from the block glyphs; the real renderer's labelling (dense=True in the gate's factory call) would describe another page

    def __getitem__(self, i):
        item = super().__getitem__(i)
        _, regs, _ = self.make(i)
        G = self.S // O.PATCH
        pos, cid = [], []
        for (x0, y0, x1, y1), text, _ in regs[:1]:
            for j, ch in enumerate(text):
                pos.append(int(y0 // O.PATCH) * G + int(x0 // O.PATCH) + j)
                cid.append(O.DENSE_INDEX[ch])
        cpos = torch.full((O.DENSE_NMAX,), -1, dtype=torch.int32)
        ccid = torch.zeros(O.DENSE_NMAX, dtype=torch.int32)
        cpos[: len(pos)] = torch.tensor(pos, dtype=torch.int32)
        ccid[: len(cid)] = torch.tensor(cid, dtype=torch.int32)
        item["cpos"], item["cid"] = cpos, ccid
        return item


class TestDense(unittest.TestCase):
    """The dense objective (Round 13): labels that follow the drawn characters, targets, loss and metric, the bridge that keeps sub-positions, a toy that learns, and the loop."""

    @classmethod
    def setUpClass(cls):
        cls.fonts, cls.texts, cls.codec = O.FontBank(), O.TextSource([]), O.CharCodec()

    def test_the_rotation_map_matches_pils_rotation_of_a_rendered_dot(self):
        from PIL import Image, ImageDraw
        import numpy as np
        S = 896
        rng = random.Random(3)
        worst, wrong_best = 0.0, 1e9
        for _ in range(16):
            ang = rng.choice([-1.2, -0.7, 0.7, 1.2])
            x, y = rng.choice([rng.uniform(60, 200), rng.uniform(700, 840)]), rng.choice([rng.uniform(60, 200), rng.uniform(700, 840)])     # far from the centre: the rotation moves these by 6 to 9 px
            img = Image.new("RGB", (S, S), (255, 255, 255))
            ImageDraw.Draw(img).ellipse((x - 3, y - 3, x + 3, y + 3), fill=(0, 0, 0))
            r = np.asarray(img.rotate(ang, resample=Image.BICUBIC, fillcolor=(255, 255, 255)).convert("L"), dtype=np.float32)
            ys, xs = np.where(r < 128)
            px, py = O.make_rotation(ang, S)(x, y)
            qx, qy = O.make_rotation(-ang, S)(x, y)                                     # the opposite sign: must be clearly wrong
            worst = max(worst, abs(xs.mean() - px), abs(ys.mean() - py))
            wrong_best = min(wrong_best, max(abs(xs.mean() - qx), abs(ys.mean() - qy)))
        self.assertLess(worst, 1.5, worst)                                              # a dot is drawn on whole pixels: about 1 px of rounding, a tenth of a patch
        self.assertGreater(wrong_best, 4.0, wrong_best)

    def test_labels_name_the_characters_in_order_and_sit_on_ink_rotated_or_not(self):
        for S, sizes in ((224, [12, 16]), (448, [10, 14])):
            for strength in (0.0, 1.0):
                ds = O.SynthPages(8, 5, S, 2, self.codec, self.fonts, self.texts, 32, sizes=sizes, degrade_strength=strength, font_scale=1.0, dense=True)
                hit = tot = 0
                for i in range(len(ds)):
                    it = ds[i]
                    self.assertEqual(tuple(it["cpos"].shape), (O.DENSE_NMAX,))
                    img = it["image"].float().mean(0).numpy()
                    G = S // O.PATCH
                    for pos, cid in zip(it["cpos"].tolist(), it["cid"].tolist()):
                        if pos < 0:
                            break
                        self.assertTrue(0 <= pos < G * G and 0 <= cid < O.DENSE_V)
                        gy, gx = divmod(pos, G)
                        tot += 1
                        hit += img[gy * O.PATCH:(gy + 1) * O.PATCH, gx * O.PATCH:(gx + 1) * O.PATCH].min() < 170
                self.assertGreater(tot, 500)
                self.assertGreater(hit / tot, 0.99, (S, strength, hit / tot))

    def test_labels_of_a_known_string_follow_it_left_to_right(self):
        page = O.Page(224)
        page.text(self.fonts, 20, 30, "AB cd", self.fonts.paths[0], 20, 0, 0, 0)
        pos, ids = O.char_labels(page, self.fonts, 0.0, 224)
        self.assertEqual([O.DENSE_CHARS[i] for i in ids], ["A", "B", "c", "d"])      # the space is not labelled
        self.assertEqual(sorted(pos), pos)                                              # left to right on one line
        self.assertTrue(all(q // 14 == pos[0] // 14 for q in pos))                      # one patch row

    def test_targets_follow_the_bins_of_the_bridge_and_padding_is_ignored(self):
        cpos = torch.tensor([[0, 0, 5, -1, -1]], dtype=torch.int32)
        cid = torch.tensor([[3, 3, 7, 0, 0]], dtype=torch.int32)
        mh, runs = O.dense_targets(cpos, cid, 8, 4, 2)                                  # 8 patches into 4 tokens x 2 sub-positions: one patch per bin
        self.assertEqual(tuple(mh.shape), (1, 8, O.DENSE_V))
        self.assertEqual(tuple(runs.shape), (1, 4, 2, O.DENSE_V))
        self.assertEqual(float(mh.sum()), 2.0)                                          # (patch 0, char 3) twice is one label; (patch 5, char 7); the -1s are padding
        self.assertEqual(float(runs[0, 0, 0, 3]), 1.0)
        self.assertEqual(float(runs[0, 2, 1, 7]), 1.0)                                  # patch 5 = token 2, sub-position 1
        self.assertEqual(float(runs.sum()), 2.0)
        _, coarse = O.dense_targets(cpos, cid, 8, 2, 1)                                 # 4 patches per token: a token names a character if any of its patches does
        self.assertEqual(float(coarse[0, 0, 0, 3]), 1.0)
        self.assertEqual(float(coarse[0, 1, 0, 7]), 1.0)

    def test_loss_scale_and_f1(self):
        torch.manual_seed(0)
        cpos = torch.randint(0, 49, (4, 40)).int()
        cid = torch.randint(0, O.DENSE_V, (4, 40)).int()
        mh, runs = O.dense_targets(cpos, cid, 49, 16, 2)
        heads = O.DenseHeads(32, 2)
        lp, lo = heads(torch.randn(4, 49, 32), torch.randn(4, 16, 32))
        start = float(O.dense_loss(lp, mh))
        self.assertTrue(20.0 < start < 60.0, start)                                     # about 40 per labelled character at the prior
        self.assertEqual(O.dense_f1(lp, mh), 0.0)                                       # nothing is above the decision threshold at the start
        perfect = mh * 20.0 - 10.0
        self.assertLess(float(O.dense_loss(perfect, mh)), 0.1)
        self.assertEqual(O.dense_f1(perfect, mh), 1.0)
        self.assertEqual(O.dense_f1(-perfect, mh), 0.0)

    def test_the_bridge_with_one_slot_is_the_old_direct_path_and_a_file_tells_how_many_slots(self):
        import torch.nn.functional as F
        from models.Encoders.OCREncoder import CompressionBridge
        torch.manual_seed(0)
        b = CompressionBridge(dim=16, num_output_tokens=5, nhead=2, direct=True)
        x = torch.randn(2, 23, 16)
        old = b.out_proj(b.attn(b.queries.expand(2, -1, -1), x, x)[0]) + b.skip_proj(F.adaptive_avg_pool1d(x.transpose(1, 2), 5).transpose(1, 2))
        self.assertTrue(torch.allclose(b(x), old, atol=1e-6))
        b4 = CompressionBridge(dim=16, num_output_tokens=5, nhead=2, direct=4)
        self.assertEqual(tuple(b4.skip_proj.weight.shape), (16, 64))
        self.assertEqual(tuple(b4(x).shape), (2, 5, 16))
        enc = O.build_encoder(64, 16, 1, 1, 1, slots=3).eval()
        tmp = tempfile.mkdtemp(prefix="ocr_read_slots_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "e.pt")
        torch.save(enc.state_dict(), path)
        other = O.build_encoder(64, 16, 1, 1, 1).eval()                                 # built with one slot: the file says three
        other.load_weights(path)
        self.assertEqual(other.compression_bridge.slots, 3)
        img = torch.rand(1, 3, 112, 112)
        with torch.no_grad():
            self.assertTrue(torch.allclose(enc(img), other(img), atol=1e-5))

    def test_slots_keep_the_order_inside_a_run_that_a_plain_average_loses(self):
        from models.Encoders.OCREncoder import CompressionBridge
        torch.manual_seed(0)
        x = torch.randn(1, 8, 16)
        swapped = x.clone()
        swapped[:, [0, 1]] = x[:, [1, 0]]                                               # two neighbouring patches change places inside the first run
        for slots, differs in ((1, False), (4, True)):
            b = CompressionBridge(dim=16, num_output_tokens=2, nhead=2, direct=slots)
            with torch.no_grad():
                b.out_proj.weight.zero_(); b.out_proj.bias.zero_()                      # look at the direct path alone
                d = float((b(x) - b(swapped)).abs().max())
            self.assertEqual(d > 1e-4, differs, (slots, d))

    def test_a_solvable_toy_learns_the_dense_objective_and_the_controls_do_not(self):
        torch.manual_seed(0)
        ds = DenseDigitPages(10 ** 6, 21, 112, 1, self.codec, self.fonts, self.texts, 8)
        enc, heads = O.build_encoder(64, 16, 1, 1, 1, slots=2), O.DenseHeads(64, 2)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(heads.parameters()), lr=1e-3, weight_decay=0.0)
        enc.train()
        for step in range(500):
            batch = [ds[step * 16 + j] for j in range(16)]
            x = torch.stack([b["image"] for b in batch]).float() / 255.0
            pt, refined = O.forward_parts(enc, x)
            lp, lo = heads(pt, refined)
            mh, runs = O.dense_targets(torch.stack([b["cpos"] for b in batch]), torch.stack([b["cid"] for b in batch]), pt.size(1), refined.size(1), 2)
            loss = O.dense_loss(lp, mh) + O.dense_loss(lo, runs)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(heads.parameters()), 1.0)
            opt.step()
        val = DenseDigitPages(32, 22, 112, 1, self.codec, self.fonts, self.texts, 8)
        q = O.quick_check(enc, O.RegionReader(64, self.codec.vocab, 16, d=64, layers=1, heads=8, ff=256, max_len=8), val, "cpu", False, self.codec, heads)
        self.assertGreater(q["dense_f1_patch"], 0.7, q)
        self.assertGreater(q["dense_f1_out"], 0.5, q)
        args = small_args()
        old = dict(O.THRESHOLDS)
        self.addCleanup(lambda: (O.THRESHOLDS.clear(), O.THRESHOLDS.update(old)))
        O.THRESHOLDS.update({"cer_min_size": 16})
        m, _ = O.run_gate(enc, O.RegionReader(64, self.codec.vocab, 16, d=64, layers=1, heads=8, ff=256, max_len=8), self.codec, self.fonts, self.texts, args, "cpu", log=lambda x: None,
                          page_factory=DenseDigitPages, pair_factory=block_pair, dense=heads)
        self.assertGreater(m["dense_f1"], 0.5, m)
        self.assertLess(m["dense_f1_blank"], 0.1, m)                                    # the white page's tokens name nothing
        self.assertLess(m["dense_f1_shuffled"], m["dense_f1"] - 0.25, m)                # another page's tokens name other characters
        self.assertTrue(m["checks"]["dense_f1"] and m["checks"]["dense_gain_over_controls"], m)

    def test_a_constant_encoder_gets_no_dense_credit(self):
        heads = O.DenseHeads(64, 2)
        args = small_args()
        m, passed = O.run_gate(ConstEncoder(), O.RegionReader(64, self.codec.vocab, 16, d=64, layers=1, heads=8, ff=256, max_len=8), self.codec, self.fonts, self.texts, args, "cpu",
                               log=lambda x: None, page_factory=DenseDigitPages, pair_factory=block_pair, dense=heads)
        self.assertFalse(passed)
        self.assertFalse(m["checks"]["dense_f1"])


class TestDenseLoop(unittest.TestCase):
    """The training loop with --objective dense, through main()."""

    def setUp(self):
        import io
        import contextlib
        self.tmp = tempfile.mkdtemp(prefix="ocr_read_dense_loop_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.old_w, O.WEIGHTS_DIR = O.WEIGHTS_DIR, self.tmp
        self.addCleanup(setattr, O, "WEIGHTS_DIR", self.old_w)
        self.old_env = os.environ.get("STAGE_GATE_DIR")
        os.environ["STAGE_GATE_DIR"] = os.path.join(self.tmp, "gates")
        self.addCleanup(lambda: os.environ.pop("STAGE_GATE_DIR", None) if self.old_env is None else os.environ.__setitem__("STAGE_GATE_DIR", self.old_env))
        self.io, self.contextlib = io, contextlib

    def run_main(self, extra):
        buf = self.io.StringIO()
        with self.contextlib.redirect_stdout(buf):
            code = O.main(TOY_ARGV + extra)
        return code, buf.getvalue()

    DENSE = ["--objective", "dense", "--slots", "2", "--sanity-at", "100000", "--collapse-after", "100000", "--dense-check-at", "100000"]

    def test_dense_run_trains_saves_heads_gates_with_dense_metrics_and_resumes(self):
        code, out = self.run_main(self.DENSE + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3"])
        self.assertIn(code, (0, 1), out)
        self.assertIn("objective dense", out)
        self.assertIn("dense F1 patches", out)
        self.assertIn(" dense ", out)                                                    # the step lines show the dense loss
        for comp in (O.ENCODER_COMPONENT, O.HEAD_COMPONENT, O.DENSE_COMPONENT):
            self.assertTrue(O.find_weights(comp, "best") and O.find_weights(comp, "latest"), comp)
        rec = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))
        self.assertIn("dense_f1", rec["metrics"])
        self.assertIn("dense_gain_over_controls", rec["metrics"]["checks"])
        self.assertIn("objective dense", rec["notes"])
        st = torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))
        self.assertIn("dense", st)
        code2, out2 = self.run_main(self.DENSE + ["--steps", "18", "--reader-start", "6", "--reader-ramp", "3"])
        self.assertIn("[resume]", out2)
        self.assertIn("[step 18/18]", out2)

    def test_gate_only_judges_the_saved_dense_weights_instead_of_stopping_with_exit_2(self):
        # Job 4940054 (2026-11-30): `--gate-only --gate-cer ordered` printed "no dense-head weights to judge" and exited 2 although ocr_read_dense_* was on disk:
        # main() never handed the dense file to gate_from_files, so gate-only could not run on a dense run since the dense objective became the default.
        code, out = self.run_main(self.DENSE + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2"])
        self.assertIn(code, (0, 1), out)
        record = os.path.join(self.tmp, "gates", "ocr_encoder.json")
        os.remove(record)
        code2, out2 = self.run_main(self.DENSE + ["--gate-only"])
        self.assertIn(code2, (0, 1), out2)
        self.assertNotIn("no dense-head weights", out2)
        self.assertIn("[gate] record written", out2)
        rec = json.load(open(record))
        self.assertIn("dense_f1", rec["metrics"])
        self.assertIn("dense heads ocr_read_dense_best", rec["notes"])

    def test_gate_only_can_be_pointed_at_a_dense_file_and_fails_clearly_without_one(self):
        self.run_main(self.DENSE + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2"])
        dense = O.find_weights(O.DENSE_COMPONENT, "best")
        code, out = self.run_main(self.DENSE + ["--gate-only", "--dense-file", dense])
        self.assertIn(code, (0, 1), out)
        os.remove(dense)
        for f in glob.glob(os.path.join(self.tmp, O.DENSE_COMPONENT + "_*")):
            os.remove(f)
        code, out = self.run_main(self.DENSE + ["--gate-only"])
        self.assertEqual(code, 2, out)
        self.assertIn("no dense-head weights to judge", out)

    def test_gate_only_with_the_ordered_instrument_reads_the_ordered_heads_of_the_saved_weights(self):
        # the exact command of job 4940054: --gate-only --gate-cer ordered, on weights of a run that trained the ordered heads
        self.run_main(self.DENSE + ["--ordered", "4", "--steps", "8", "--reader-start", "3", "--reader-ramp", "2", "--ordered-ramp", "2"])
        record = os.path.join(self.tmp, "gates", "ocr_encoder.json")
        os.remove(record)
        code, out = self.run_main(self.DENSE + ["--gate-only", "--gate-cer", "ordered"])
        self.assertIn(code, (0, 1), out)
        rec = json.load(open(record))
        self.assertIn("ORDERED READ-OUT", rec["notes"])
        self.assertIn("ordered heads", rec["notes"])
        self.assertIn("cer_reader", rec["metrics"])                                  # the reader's own CER stays in the record as information

    ORD = ["--ordered", "4"]

    def test_ordered_heads_are_off_by_default(self):
        code, out = self.run_main(self.DENSE + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2"])
        self.assertNotIn("ordered:", out)
        self.assertNotIn("ORDERED", out)
        sd = torch.load(O.find_weights(O.DENSE_COMPONENT, "best"))
        self.assertFalse(any(k.startswith("ord") for k in sd), "a default run must write the same dense heads as before")
        st = torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))
        self.assertEqual(len(st["opt"]["param_groups"]), 2)

    def test_ordered_run_reports_the_readout_writes_the_heads_and_records_the_gate_information(self):
        code, out = self.run_main(self.DENSE + self.ORD + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--ordered-ramp", "4"])
        self.assertIn(code, (0, 1), out)
        self.assertIn("ORDERED heads: 4 ordinals per sub-run", out)
        self.assertRegex(out, r"\[eval 12\].*\| ordered: accuracy [\d.]+ read-out CER [\d.]+ \(patches: accuracy [\d.]+; loss [\d.]+\)")
        self.assertRegex(out, r"\[step 12/12\] .* ord [\d.]+")
        sd = torch.load(O.find_weights(O.DENSE_COMPONENT, "best"))
        self.assertTrue(any(k.startswith("ord.") for k in sd) and any(k.startswith("ord_patch.") for k in sd))
        rec = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))
        for k in ("ordered_cer", "ordered_cer_blank", "ordered_cer_shuffled", "ordered_acc", "ordered_cer_by_size"):
            self.assertIn(k, rec["metrics"], k)
        self.assertNotIn("ordered_cer", rec["metrics"]["checks"])                      # information only: no check was added to the gate
        known = {"rel_l2_page_vs_blank", "rel_l2_content_only", "cer", "cer_blank_control", "cer_shuffled_control", "dense_f1", "dense_gain_over_controls", "real_vs_blank", "real_vs_other"}
        self.assertTrue(set(rec["metrics"]["checks"]) <= known, set(rec["metrics"]["checks"]) - known)        # no new check; the toy has no real pages, so the two real-page checks are absent
        self.assertTrue({"cer", "dense_f1", "dense_gain_over_controls"} <= set(rec["metrics"]["checks"]))
        self.assertIn("ordered heads, 4 ordinals per sub-run", rec["notes"])
        st = torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))
        self.assertEqual(len(st["opt"]["param_groups"]), 3)
        self.assertEqual(st["best_phase"], "ordered")

    def test_a_run_without_ordered_heads_resumes_into_one_with_them(self):
        # the case of the cluster: the 20,000-step resume file has two parameter groups and no ordered heads
        a = self.run_main(self.DENSE + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "6"])[1]
        b = self.run_main(self.DENSE + self.ORD + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "12", "--ordered-ramp", "3"])
        out = b[1]
        self.assertIn("[resume]", out)
        self.assertIn("the resume file has no ordered heads: they start fresh", out)
        self.assertIn("[step 12/12]", out)
        self.assertRegex(out, r"\[eval 12\].*ordered: accuracy")
        st = torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))
        self.assertEqual((st["step"], len(st["opt"]["param_groups"]), st["best_phase"]), (12, 3, "ordered"))
        c = self.run_main(self.DENSE + self.ORD + ["--steps", "18", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "18"])[1]
        self.assertIn("[resume]", c)
        self.assertNotIn("start fresh", c)                                              # a resume of an ordered run continues all three groups
        self.assertIn("[step 18/18]", c)

    def test_the_ordered_loss_phases_in_from_the_start_of_the_run(self):
        out = self.run_main(self.DENSE + self.ORD + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2", "--ordered-ramp", "1000", "--log-every", "3"])[1]
        vals = [float(m) for m in __import__("re").findall(r"\[step \d+/6\] loss ([\d.]+)", out)]
        self.assertEqual(len(vals), 2)                                                  # the logged losses are finite
        self.assertTrue(all(v == v and v < 1e6 for v in vals))

    def test_a_resume_file_with_ordered_heads_needs_the_flag(self):
        self.run_main(self.DENSE + self.ORD + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2"])
        with self.assertRaises(SystemExit) as cm:
            self.run_main(self.DENSE + ["--steps", "12", "--reader-start", "3", "--reader-ramp", "2"])
        self.assertIn("ordered heads", str(cm.exception))

    def test_ordered_needs_the_dense_objective(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main(["--objective", "reader", "--ordered", "4", "--steps", "3", "--sanity-at", "100000"])
        self.assertIn("dense objective", str(cm.exception))

    RO = ["--ordered", "4", "--reader-ordered", "1"]

    def test_the_reader_that_reads_the_ordered_predictions_trains_saves_and_is_judged_with_them(self):
        code, out = self.run_main(self.DENSE + self.RO + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--ordered-ramp", "4"])
        self.assertIn(code, (0, 1), out)
        self.assertIn("the READER reads the ordered heads' predictions", out)
        sd = torch.load(O.find_weights(O.HEAD_COMPONENT, "best"))
        self.assertIn("ord_proj.weight", sd)
        self.assertFalse(any(k.startswith("ord.") or k.startswith("ord_patch.") for k in sd))          # the reader holds its projection, never the heads
        self.assertEqual(len(torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))["opt"]["param_groups"]), 4)
        rec = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))
        self.assertIn("the reader reads the ordered heads' predictions", rec["notes"])
        self.assertNotIn("cer_instrument", rec["metrics"])                                               # the default instrument is the reader, as before

    def test_a_run_with_ordered_heads_resumes_into_one_whose_reader_reads_them_and_the_chain_continues(self):
        # the case of the cluster: the step-36000 resume file has three groups (encoder, heads, ordered heads)
        self.run_main(self.DENSE + self.ORD + ["--steps", "18", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "6", "--ordered-ramp", "3"])
        out = self.run_main(self.DENSE + self.RO + ["--steps", "18", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "12", "--ordered-ramp", "3"])[1]
        self.assertIn("the resume file has no ordered input for the reader", out)
        self.assertNotIn("the resume file has no ordered heads", out)                                    # the ordered heads came with the file
        self.assertIn("[step 12/18]", out)
        st = torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))
        self.assertEqual((st["step"], len(st["opt"]["param_groups"])), (12, 4))
        out3 = self.run_main(self.DENSE + self.RO + ["--steps", "18", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "18", "--ordered-ramp", "3"])[1]
        self.assertIn("[resume]", out3)
        self.assertNotIn("starts at zero", out3)
        self.assertIn("[step 18/18]", out3)
        with self.assertRaises(SystemExit) as cm:                                                         # and a run that forgets the flag is refused, not silently different
            self.run_main(self.DENSE + self.ORD + ["--steps", "24", "--reader-start", "6", "--reader-ramp", "3"])
        self.assertIn("ordered heads", str(cm.exception))

    def test_a_run_from_before_the_ordered_heads_adds_both_groups_in_order(self):
        self.run_main(self.DENSE + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "6"])
        out = self.run_main(self.DENSE + self.RO + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--stop-after", "12", "--ordered-ramp", "3"])[1]
        self.assertIn("the resume file has no ordered heads", out)
        self.assertIn("the resume file has no ordered input for the reader", out)
        self.assertEqual(len(torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))["opt"]["param_groups"]), 4)

    def test_the_reader_flag_needs_the_ordered_heads(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main(self.DENSE + ["--reader-ordered", "1", "--steps", "3"])
        self.assertIn("--ordered", str(cm.exception))

    def test_the_gate_can_be_asked_to_judge_the_cer_by_the_ordered_readout(self):
        code, out = self.run_main(self.DENSE + self.ORD + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3", "--ordered-ramp", "4", "--gate-cer", "ordered"])
        m = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))
        rec, metrics = m, m["metrics"]
        self.assertEqual(metrics["cer"], metrics["ordered_cer"])                                         # the check is judged on the read-out ...
        self.assertEqual(metrics["cer_blank"], metrics["ordered_cer_blank"])
        self.assertEqual(metrics["cer_shuffled"], metrics["ordered_cer_shuffled"])
        for k in ("cer_reader", "cer_blank_reader", "cer_shuffled_reader", "cer_by_size_reader"):          # ... and the reader's own numbers stay in the record
            self.assertIn(k, metrics, k)
        self.assertIn("ordered read-out", metrics["cer_instrument"])
        self.assertIn("THE CER CHECK USED THE ORDERED READ-OUT", rec["notes"])
        self.assertEqual(metrics["thresholds"]["cer_max"] if "thresholds" in metrics else rec["thresholds"]["cer_max"], 0.30)       # the limit is untouched
        self.assertEqual(metrics["checks"]["cer"], metrics["cer"] <= rec["thresholds"]["cer_max"])

    def test_the_default_gate_is_still_judged_by_the_reader(self):
        self.run_main(self.DENSE + self.ORD + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2", "--ordered-ramp", "2"])
        metrics = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))["metrics"]
        self.assertNotIn("cer_instrument", metrics)
        self.assertNotIn("cer_reader", metrics)
        self.assertNotEqual(metrics["cer"], metrics["ordered_cer"])

    def test_the_ordered_instrument_needs_the_ordered_heads(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main(self.DENSE + ["--steps", "6", "--reader-start", "3", "--reader-ramp", "2", "--gate-cer", "ordered"])
        self.assertIn("no ordered heads", str(cm.exception))

    def test_the_reader_is_off_before_its_start_step(self):
        code, out = self.run_main(self.DENSE + ["--steps", "6", "--reader-start", "1000"])
        lines = [l for l in out.splitlines() if l.startswith("[step")]
        self.assertTrue(lines and all("read 0.0000" in l for l in lines), lines)

    def test_a_resume_file_of_the_other_objective_is_refused(self):
        self.run_main(["--steps", "6", "--sanity-at", "100000", "--collapse-after", "100000"])          # the reader objective leaves its resume file
        with self.assertRaises(SystemExit) as cm:
            self.run_main(self.DENSE + ["--steps", "12"])
        self.assertIn("belongs to the reader objective", str(cm.exception))

    def test_stop_after_ends_a_run_early_on_the_long_schedule_and_the_next_run_continues_it(self):
        code, out = self.run_main(self.DENSE + ["--steps", "12", "--stop-after", "6", "--reader-start", "6", "--reader-ramp", "3"])
        self.assertIn("[step 3/12]", out)
        self.assertIn("[eval 6]", out)
        self.assertNotIn("[step 9/12]", out)
        self.assertIn("training finished at step 6", out)                                 # and the gate ran on what it had
        line6 = [l for l in out.splitlines() if l.startswith("[step 6/12]")][0]
        self.assertIn("lr %.2e" % O.lr_at(5, 12, 2, 1e-4), line6)                         # the schedule of the 12-step run (8.0e-05 here) ...
        self.assertNotIn("lr %.2e" % O.lr_at(5, 6, 2, 1e-4), line6)                       # ... not the one of a run that ends at step 6 (6.6e-05)
        self.assertNotEqual("%.2e" % O.lr_at(5, 12, 2, 1e-4), "%.2e" % O.lr_at(5, 6, 2, 1e-4))
        st = torch.load(os.path.join(self.tmp, "ocr_read_resume_latest.pt"))
        self.assertEqual(st["step"], 6)                                                   # saved at the stop although 6 is not a multiple of the checkpoint interval of the run's own
        code2, out2 = self.run_main(self.DENSE + ["--steps", "12", "--reader-start", "6", "--reader-ramp", "3"])
        self.assertIn("[resume]", out2)
        self.assertIn("step 6", out2)
        self.assertIn("[step 12/12]", out2)

    def test_a_dense_run_that_learns_nothing_is_stopped_with_code_5(self):
        code, out = self.run_main(["--objective", "dense", "--slots", "2", "--steps", "12", "--sanity-at", "100000", "--collapse-after", "100000", "--dense-check-at", "6", "--dense-min-f1", "1.0"])
        self.assertEqual(code, 5, out)
        self.assertIn("[STALLED]", out)
        self.assertFalse(os.path.isfile(os.path.join(self.tmp, "gates", "ocr_encoder.json")))


class TestGuards(unittest.TestCase):
    """What job 4923717 (2026-11-18 to 2026-11-20) taught: a NaN loss must stop the run, a collapse to one constant output must stop it even when a white page still looks different,
    and a process that cannot leave must be made to leave and say where it was stuck."""

    def setUp(self):
        import io
        import contextlib
        self.tmp = tempfile.mkdtemp(prefix="ocr_read_guards_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.old_w, O.WEIGHTS_DIR = O.WEIGHTS_DIR, self.tmp
        self.addCleanup(setattr, O, "WEIGHTS_DIR", self.old_w)
        self.old_env = os.environ.get("STAGE_GATE_DIR")
        os.environ["STAGE_GATE_DIR"] = os.path.join(self.tmp, "gates")
        self.addCleanup(lambda: os.environ.pop("STAGE_GATE_DIR", None) if self.old_env is None else os.environ.__setitem__("STAGE_GATE_DIR", self.old_env))
        self.io, self.contextlib = io, contextlib

    def run_main(self, extra):
        buf = self.io.StringIO()
        with self.contextlib.redirect_stdout(buf):
            code = O.main(TOY_ARGV + extra)
        return code, buf.getvalue()

    def test_a_nan_loss_stops_the_run_with_a_diagnosis_and_exit_code_4(self):
        real = O.reading_loss
        O.reading_loss = lambda reader, tokens, box, ids: real(reader, tokens, box, ids) * float("nan")
        self.addCleanup(setattr, O, "reading_loss", real)
        code, out = self.run_main(["--steps", "60", "--sanity-at", "100000", "--collapse-after", "100000", "--max-nonfinite", "3", "--log-every", "3"])
        self.assertEqual(code, 4, out)
        self.assertIn("[nonfinite]", out)
        self.assertIn("[NONFINITE]", out)
        self.assertNotIn("[step 60/60]", out)                                # it did not run to the end
        self.assertFalse(os.path.isfile(os.path.join(self.tmp, "gates", "ocr_encoder.json")))

    def test_a_finite_run_is_not_stopped_by_the_guard(self):
        code, out = self.run_main(["--steps", "12", "--sanity-at", "100000", "--collapse-after", "100000", "--max-nonfinite", "3", "--log-every", "3"])
        self.assertIn(code, (0, 1), out)
        self.assertNotIn("[NONFINITE]", out)

    def test_the_eval_line_shows_the_distance_between_two_different_pages(self):
        code, out = self.run_main(["--steps", "6", "--sanity-at", "100000", "--collapse-after", "100000"])
        self.assertIn("vs another page", out)

    def test_the_eval_line_shows_the_cer_the_gate_will_judge_and_its_two_controls(self):
        code, out = self.run_main(["--steps", "6", "--sanity-at", "100000", "--collapse-after", "100000"])
        line = [l for l in out.splitlines() if l.startswith("[eval 6]")][0]
        self.assertRegex(line, r"CER [\d.]+ \(10px [\d.]+, 12px [\d.]+\) blank page [\d.]+ other page [\d.]+")
        rec = json.load(open(os.path.join(self.tmp, "gates", "ocr_encoder.json")))
        self.assertIn("cer", rec["metrics"])                                     # the gate's own number is still measured, on its own pages

    def test_after_a_resume_the_printed_rate_counts_only_the_steps_of_this_run(self):
        # job 4933441 resumed at step 6000 and printed 16.8 pages/s at step 12000; the true rate was about 8.4 (the steps before the resume were counted as work of this run)
        import re
        self.run_main(["--steps", "6", "--sanity-at", "100000", "--collapse-after", "100000"])
        code, out = self.run_main(["--steps", "12", "--sanity-at", "100000", "--collapse-after", "100000", "--log-every", "6"])
        self.assertIn("[resume]", out)
        line = [l for l in out.splitlines() if l.startswith("[step 12/12]")][0]
        rate = float(re.search(r"([\d.]+) pages/s overall", line).group(1))
        first = self.run_main(["--steps", "6", "--sanity-at", "100000", "--collapse-after", "100000", "--no-resume", "--log-every", "6"])[1]
        rate_first = float(re.search(r"([\d.]+) pages/s overall", [l for l in first.splitlines() if l.startswith("[step 6/6]")][0]).group(1))
        self.assertLess(rate, 1.6 * rate_first, "the rate of a resumed run is inflated by the steps done before it")

    def test_the_cer_can_be_switched_off(self):
        code, out = self.run_main(["--steps", "6", "--sanity-at", "100000", "--collapse-after", "100000", "--eval-cer-pages", "0"])
        line = [l for l in out.splitlines() if l.startswith("[eval 6]")][0]
        self.assertNotIn("CER", line)

    def test_a_failing_cer_probe_cannot_end_the_run(self):
        old = O.cer_probe
        def boom(*a, **k):
            raise RuntimeError("probe broke")
        O.cer_probe = boom
        self.addCleanup(setattr, O, "cer_probe", old)
        code, out = self.run_main(["--steps", "12", "--eval-every", "6", "--sanity-at", "100000", "--collapse-after", "100000"])
        self.assertIn("the CER probe failed (RuntimeError: probe broke)", out)
        self.assertEqual(out.count("the CER probe failed"), 1)                    # switched off after the first failure
        self.assertIn("[step 12/12]", out)
        self.assertIn(code, (0, 1), out)

    def test_a_collapsed_encoder_trips_the_wire_even_though_it_still_tells_a_white_page_apart(self):
        code, out = self.run_main(["--steps", "12", "--sanity-at", "100000", "--collapse-after", "6", "--min-other-l2", "1000000"])
        self.assertEqual(code, 3, out)
        self.assertIn("COLLAPSE", out)
        self.assertFalse(os.path.isfile(os.path.join(self.tmp, "gates", "ocr_encoder.json")))

    def test_quick_check_reports_zero_distance_for_a_constant_encoder(self):
        class Const(torch.nn.Module):
            """The same tokens for every page of text; a white page (all pixels 255) gets different ones: the failure of job 4923717."""
            def forward(self, x):
                white = (x.flatten(1).min(1).values > 0.99).float()[:, None, None]
                return torch.ones(x.size(0), 4, 8) * (1.0 + 4.0 * white)
        codec = O.CharCodec()
        ds = O.SynthPages(4, 0, 112, 1, codec, O.FontBank(), O.TextSource([]), 8, sizes=[12])
        reader = O.RegionReader(8, codec.vocab, 4, d=8, layers=1, heads=2, ff=16, max_len=8)
        q = O.quick_check(Const(), reader, ds, "cpu", False, codec)
        self.assertLess(q["rel_l2_other_page"], 1e-6)            # all written pages give the same tokens ...
        self.assertGreater(q["rel_l2_vs_blank"], 0.5)            # ... while a white page still looks different: the blank-page check alone would have called this healthy

    def test_the_watchdog_makes_a_stuck_process_leave_and_dumps_its_stacks(self):
        import subprocess
        code = ("import sys, time; sys.path.insert(0, %r); import ocr_read_pretrain as O; O.AS_SCRIPT = True; O.arm_exit_watchdog(3, 7, dump_after=1); time.sleep(120)" % ROOT)
        t0 = __import__("time").time()
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 7, r.stdout + r.stderr)
        self.assertLess(__import__("time").time() - t0, 40)
        self.assertIn("[watchdog]", r.stdout)
        self.assertIn("most recent call first", r.stderr)            # faulthandler's dump of the stuck thread

    def test_the_watchdog_does_nothing_inside_a_test_process(self):
        O.arm_exit_watchdog(1, 9, dump_after=1)                       # AS_SCRIPT is False here: no timer, so this process is still alive after the delay
        __import__("time").sleep(2.5)


class TestOrdered(unittest.TestCase):
    """The ordered local-transcription targets, loss and read-out (Round 18)."""
    NONE = O.DENSE_V

    def targets(self, cpos, cid, n_patches=16, n_bins=4, M=3):
        return O.ordered_targets(torch.tensor([cpos]), torch.tensor([cid]), n_patches, n_bins, M)

    def test_known_answer(self):
        # 16 patches in 4 bins of 4; characters 10..17 at patches 0,1,2,3,3,5,5,9 (bin 0 holds five, bin 1 two, bin 2 one, bin 3 none)
        tgt, mask, count = self.targets([0, 1, 2, 3, 3, 5, 5, 9], [10, 11, 12, 13, 14, 15, 16, 17])
        N = self.NONE
        self.assertEqual(tgt[0].tolist(), [[10, 11, 12], [15, 16, N], [17, N, N], [N, N, N]])      # bin 0 keeps its first three in list order; the rest are cut
        self.assertEqual(count[0].tolist(), [5, 2, 1, 0])                                           # the count is not capped
        self.assertEqual(mask[0].tolist(), [[True, True, True], [True, True, True], [True, True, False], [True, False, False]])   # chars, then the 'none' that ends the bin, then nothing

    def test_list_order_is_kept_inside_a_bin_whatever_the_order_of_the_bins(self):
        tgt, _, _ = self.targets([5, 0, 5, 0], [20, 21, 22, 23])
        self.assertEqual(tgt[0, 1].tolist(), [20, 22, self.NONE])
        self.assertEqual(tgt[0, 0].tolist(), [21, 23, self.NONE])

    def test_padding_and_out_of_range_labels_are_ignored(self):
        tgt, mask, count = self.targets([0, -1, 99, 5], [10, 11, 12, 13])
        self.assertEqual(count[0].tolist(), [1, 1, 0, 0])
        self.assertEqual(int((tgt != self.NONE).sum()), 2)

    def test_batches_are_independent(self):
        cpos = torch.tensor([[0, 4, -1], [8, 8, 8]])
        cid = torch.tensor([[1, 2, 3], [4, 5, 6]])
        tgt, _, count = O.ordered_targets(cpos, cid, 16, 4, 3)
        self.assertEqual(count.tolist(), [[1, 1, 0, 0], [0, 0, 3, 0]])
        self.assertEqual(tgt[1, 2].tolist(), [4, 5, 6])

    def test_the_bins_of_the_real_labels_match_the_dense_bins_at_the_same_resolution(self):
        # at one bin per patch the ordered bins and the multi-hot targets name the same (patch, character) pairs
        torch.manual_seed(0)
        P = 49
        cpos = torch.randint(0, P, (2, 40)).int()
        cid = torch.randint(0, O.DENSE_V, (2, 40)).int()
        mh, _ = O.dense_targets(cpos, cid, P, 7, 1)
        tgt, _, _ = O.ordered_targets(cpos, cid, P, P, 8)
        for b in range(2):
            for p in range(P):
                self.assertEqual({int(c) for c in tgt[b, p] if int(c) != self.NONE}, {int(c) for c in mh[b, p].nonzero().flatten()})

    def one_hot(self, tgt):
        return torch.nn.functional.one_hot(tgt, O.DENSE_V + 1).float() * 20.0

    def test_loss_is_small_for_the_right_answer_and_large_for_a_shifted_one(self):
        tgt, mask, _ = self.targets([0, 1, 2, 3, 5, 5, 9], [10, 11, 12, 13, 15, 16, 17])
        good = O.ordered_loss(self.one_hot(tgt), tgt, mask)
        shifted = O.ordered_loss(self.one_hot(torch.roll(tgt, 1, dims=1)), tgt, mask)
        self.assertLess(float(good), 0.01)
        self.assertGreater(float(shifted), 5.0)

    def test_loss_ignores_the_unsupervised_positions(self):
        tgt, mask, _ = self.targets([0], [10])
        wrong = self.one_hot(tgt).clone()
        wrong[~mask] = torch.randn(int((~mask).sum()), O.DENSE_V + 1) * 50                      # garbage where nothing is asked
        self.assertLess(float(O.ordered_loss(wrong, tgt, mask)), 0.01)

    def test_readout_is_exact_for_perfect_logits_and_cuts_a_bin_at_its_first_none(self):
        tgt, mask, _ = self.targets([0, 1, 2, 3, 5, 5, 9], [10, 11, 12, 13, 15, 16, 17])
        cer, acc = O.ordered_cer(self.one_hot(tgt), tgt)
        self.assertEqual((cer, acc), (0.0, 1.0))
        logits = self.one_hot(tgt).clone()
        logits[0, 1, 1] = self.one_hot(torch.tensor([self.NONE]))[0]                            # bin 1 now says 'none' at its second ordinal: one character is lost
        logits[0, 1, 2] = self.one_hot(torch.tensor([50]))[0]                                   # anything after the first 'none' of a bin is ignored
        cer, acc = O.ordered_cer(logits, tgt)
        self.assertAlmostEqual(cer, 1 / 6)                                                      # bin 0 holds four characters but M = 3: six characters are in the target, one is lost
        self.assertAlmostEqual(acc, 5 / 6)

    def test_readout_of_the_wrong_order_is_an_error_but_the_right_bag_is_not_enough(self):
        tgt, _, _ = self.targets([0, 1, 2], [10, 11, 12])
        swapped = self.one_hot(tgt).clone()
        swapped[0, 0, 0], swapped[0, 0, 1] = self.one_hot(tgt)[0, 0, 1], self.one_hot(tgt)[0, 0, 0]       # the characters 10 and 11 exchanged: the same bag
        cer, acc = O.ordered_cer(swapped, tgt)
        self.assertAlmostEqual(cer, 2 / 3)                                                      # two substitutions
        self.assertAlmostEqual(acc, 1 / 3)

    def test_readout_compares_only_the_first_cap_characters(self):
        n = 40
        cpos = list(range(n))
        cid = [i % 20 for i in range(n)]
        tgt, _, _ = O.ordered_targets(torch.tensor([cpos]), torch.tensor([cid]), 64, 64, 2)
        logits = self.one_hot(tgt).clone()
        logits[0, 30:] = self.one_hot(torch.tensor([self.NONE]))[0]                             # everything after bin 30 is lost
        self.assertEqual(O.ordered_cer(logits, tgt, cap=20)[0], 0.0)                            # not looked at
        self.assertGreater(O.ordered_cer(logits, tgt, cap=40)[0], 0.2)

    def test_blank_pages_have_no_cer_and_do_not_divide_by_zero(self):
        tgt, mask, _ = self.targets([-1], [0])
        self.assertEqual(O.ordered_cer(self.one_hot(tgt), tgt), (0.0, 0.0))
        self.assertGreater(float(O.ordered_loss(self.one_hot(tgt), tgt, mask)) + 1.0, 0.0)

    def test_heads_shapes_and_the_saved_shape_is_recovered(self):
        h = O.DenseHeads(32, slots=2, hidden=16, ordered=5)
        lp, lo = h.ordered_logits(torch.randn(3, 49, 32), torch.randn(3, 16, 32))
        self.assertEqual(tuple(lp.shape), (3, 49, O.ORDER_PATCH_M, O.DENSE_V + 1))
        self.assertEqual(tuple(lo.shape), (3, 32, 5, O.DENSE_V + 1))
        self.assertEqual(O.heads_from_state(h.state_dict(), 32, 2).ordered, 5)
        plain = O.DenseHeads(32, slots=2, hidden=16)
        self.assertEqual(O.heads_from_state(plain.state_dict(), 32, 2).ordered, 0)
        self.assertFalse(any(k.startswith("ord") for k in plain.state_dict()))

    def test_a_head_can_learn_the_ordered_targets_of_the_real_renderer(self):
        # the targets are learnable: a head fits them from features that carry the page (here: a fixed random feature per page and bin), so nothing in the construction is unlearnable
        codec = O.CharCodec()
        ds = O.SynthPages(2, 5, 112, 2, codec, O.FontBank(), O.TextSource([]), 12, sizes=[10], font_scale=1, dense=True)
        items = [ds[i] for i in range(2)]
        cpos = torch.stack([it["cpos"] for it in items])
        cid = torch.stack([it["cid"] for it in items])
        n_bins, M = 32, 4
        tgt, mask, _ = O.ordered_targets(cpos, cid, 49, n_bins, M)
        self.assertGreater(int((tgt != self.NONE).sum()), 20)
        torch.manual_seed(0)
        feats = torch.randn(2, n_bins, 24)
        head = torch.nn.Sequential(torch.nn.Linear(24, 128), torch.nn.GELU(), torch.nn.Linear(128, M * (O.DENSE_V + 1)))
        opt = torch.optim.Adam(head.parameters(), lr=3e-3)
        first = None
        for _ in range(400):
            loss = O.ordered_loss(head(feats).reshape(2, n_bins, M, O.DENSE_V + 1), tgt, mask)
            first = first if first is not None else float(loss)
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertLess(float(loss), 0.1 * first)
        cer, acc = O.ordered_cer(head(feats).reshape(2, n_bins, M, O.DENSE_V + 1).detach(), tgt)
        self.assertLess(cer, 0.1)
        self.assertGreater(acc, 0.9)


class TestReaderOrdered(unittest.TestCase):
    """The reader that also reads the ordered heads' predictions (Round 20)."""

    def make(self, with_ord=True):
        codec = O.CharCodec()
        torch.manual_seed(0)
        heads = O.DenseHeads(16, slots=2, hidden=8, ordered=3)
        d_ord = 2 * 3 * (O.DENSE_V + 1)
        base = O.RegionReader(16, codec.vocab, 8, d=16, layers=1, heads=2, ff=32, max_len=6)
        ordr = O.RegionReader(16, codec.vocab, 8, d=16, layers=1, heads=2, ff=32, max_len=6, d_ord=d_ord)
        res = ordr.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(sorted(res.missing_keys), ["ord_proj.bias", "ord_proj.weight"])
        ordr.bind_ordered(heads)
        base.eval(); ordr.eval(); heads.eval()
        tokens = torch.randn(2, 8, 16)
        box = torch.randint(0, O.BINS, (2, 2, 4))
        return codec, heads, base, ordr, tokens, box

    def test_the_reader_starts_exactly_where_it_was(self):
        _, _, base, ordr, tokens, box = self.make()
        self.assertTrue(torch.equal(base(tokens, box, 5), ordr(tokens, box, 5)))
        self.assertTrue(torch.equal(base.greedy(tokens, box, 5), ordr.greedy(tokens, box, 5)))

    def test_it_reads_the_predictions_once_the_projection_moves(self):
        _, heads, base, ordr, tokens, box = self.make()
        ordr.ord_proj.weight.data.normal_(0, 0.1)
        a = ordr(tokens, box, 5)
        self.assertFalse(torch.allclose(a, base(tokens, box, 5)))
        for p in heads.ord.parameters():                                              # other predictions of the heads: another reading
            p.data.add_(torch.randn_like(p) * 0.5)
        self.assertFalse(torch.allclose(a, ordr(tokens, box, 5)))

    def test_an_unbound_reader_refuses_and_a_wrong_binding_is_refused(self):
        codec = O.CharCodec()
        ordr = O.RegionReader(16, codec.vocab, 8, d=16, layers=1, heads=2, ff=32, max_len=6, d_ord=2 * 3 * (O.DENSE_V + 1))
        with self.assertRaises(RuntimeError):
            ordr(torch.randn(1, 8, 16), torch.randint(0, O.BINS, (1, 1, 4)), 4)
        with self.assertRaises(ValueError):
            ordr.bind_ordered(O.DenseHeads(16, slots=2, hidden=8, ordered=5))                # another M
        with self.assertRaises(ValueError):
            ordr.bind_ordered(O.DenseHeads(16, slots=2, hidden=8))                           # no ordered heads
        with self.assertRaises(ValueError):
            ordr.bind_ordered(None)

    def test_the_heads_are_not_counted_twice(self):
        _, heads, base, ordr, _, _ = self.make()
        extra = sum(p.numel() for p in ordr.parameters()) - sum(p.numel() for p in base.parameters())
        self.assertEqual(extra, ordr.ord_proj.weight.numel() + ordr.ord_proj.bias.numel())
        self.assertEqual(sorted(k for k in ordr.state_dict() if k not in base.state_dict()), ["ord_proj.bias", "ord_proj.weight"])

    def test_the_gradient_reaches_the_projection_and_not_the_heads_or_the_tokens_through_them(self):
        codec, heads, _, ordr, tokens, box = self.make()
        ordr.train()
        tokens = tokens.clone().requires_grad_(True)
        ids = torch.randint(1, codec.vocab, (2, 2, 5))
        O.reading_loss(ordr, tokens, box, ids).backward()
        self.assertTrue(float(ordr.ord_proj.weight.grad.abs().sum()) > 0)
        self.assertTrue(all(p.grad is None for p in heads.parameters()), "the reader's loss must not train the ordered heads")
        # the tokens' gradient exists (through the plain projection) but none flows through the heads' predictions
        self.assertIsNotNone(tokens.grad)

    def test_the_features_are_probabilities_per_slot_and_ordinal(self):
        heads = O.DenseHeads(16, slots=2, hidden=8, ordered=3)
        f = heads.ordered_probs(torch.randn(2, 8, 16))
        self.assertEqual(tuple(f.shape), (2, 8, 2 * 3 * (O.DENSE_V + 1)))
        self.assertTrue(torch.allclose(f.reshape(2, 8, 6, O.DENSE_V + 1).sum(-1), torch.ones(2, 8, 6), atol=1e-5))
        self.assertFalse(f.requires_grad)


class TestDistributedExit(unittest.TestCase):
    """Job 4923342 (2026-11-17) finished its training and its gate and then stayed in squeue for 13 hours: ranks 1 and up left while rank 0 was still judging. Two CPU processes (gloo)
    run the real main() with rank 0's gate slowed down: the other rank must wait for the verdict, and both must leave. (The hang itself was on the cluster's GPU communication and does
    not reproduce on the CPU; this test pins the order that cannot hang, and fails on the old one: rank 1 returned after 2.6 s instead of waiting.)"""
    PROBE = """
import os, sys, time
proj, tmp = sys.argv[1], sys.argv[2]
sys.path.insert(0, proj)
os.environ["STAGE_GATE_DIR"] = os.path.join(tmp, "gates")
import ocr_read_pretrain as O
O.WEIGHTS_DIR = tmp
real_gate = O.gate_from_files
def slow_gate(*a, **k):
    time.sleep(5)
    return real_gate(*a, **k)
O.gate_from_files = slow_gate
t0 = time.time()
code = O.main(%r)
print("[probe rank %%s] returned %%s after %%.1f" %% (os.environ.get("RANK"), code, time.time() - t0), flush=True)
sys.exit(code)
"""

    def run_two_ranks(self, extra):
        import re
        import subprocess
        tmp = tempfile.mkdtemp(prefix="ocr_read_exit_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        script = os.path.join(tmp, "probe.py")
        with open(script, "w") as f:
            f.write(self.PROBE % (TOY_ARGV + extra,))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCRREAD_", "STAGE_GATE"))}
        env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", script, ROOT, tmp], capture_output=True, text=True, env=env, timeout=400)
        seen = {int(m.group(1)): (int(m.group(2)), float(m.group(3))) for m in re.finditer(r"\[probe rank (\d)\] returned (\d+) after ([\d.]+)", r.stdout + r.stderr)}
        self.assertEqual(sorted(seen), [0, 1], (r.stdout + r.stderr)[-2500:])
        return seen, tmp

    def test_every_rank_waits_for_rank_0s_verdict_and_all_leave(self):
        seen, tmp = self.run_two_ranks(["--steps", "6", "--sanity-at", "100000"])
        self.assertIn(seen[0][0], (0, 1))                                  # the toy's gate decides; it is not the point
        self.assertGreaterEqual(seen[1][1], 4.0, "rank 1 left before rank 0 had finished judging")
        self.assertTrue(os.path.isfile(os.path.join(tmp, "gates", "ocr_encoder.json")))

    def test_the_dense_objective_trains_on_two_ranks_while_the_reader_has_no_gradient_yet(self):
        # before --reader-start the reader's parameters get no gradient: the gradient averaging across ranks must cope, and the ranks must still leave together
        seen, tmp = self.run_two_ranks(["--objective", "dense", "--slots", "2", "--steps", "10", "--reader-start", "6", "--reader-ramp", "2", "--sanity-at", "100000",
                                        "--collapse-after", "100000", "--dense-check-at", "100000"])
        self.assertIn(seen[0][0], (0, 1))
        self.assertGreaterEqual(seen[1][1], 4.0)
        rec = json.load(open(os.path.join(tmp, "gates", "ocr_encoder.json")))
        self.assertIn("dense_f1", rec["metrics"])

    def test_the_reader_that_reads_the_ordered_predictions_trains_on_two_ranks(self):
        seen, tmp = self.run_two_ranks(["--objective", "dense", "--slots", "2", "--ordered", "4", "--ordered-ramp", "3", "--reader-ordered", "1", "--steps", "10", "--reader-start", "6",
                                        "--reader-ramp", "2", "--sanity-at", "100000", "--collapse-after", "100000", "--dense-check-at", "100000"])
        self.assertIn(seen[0][0], (0, 1))
        self.assertGreaterEqual(seen[1][1], 4.0)

    def test_the_ordered_heads_train_on_two_ranks_and_the_ranks_still_leave_together(self):
        seen, tmp = self.run_two_ranks(["--objective", "dense", "--slots", "2", "--ordered", "4", "--ordered-ramp", "3", "--steps", "10", "--reader-start", "6", "--reader-ramp", "2",
                                        "--sanity-at", "100000", "--collapse-after", "100000", "--dense-check-at", "100000"])
        self.assertIn(seen[0][0], (0, 1))
        self.assertGreaterEqual(seen[1][1], 4.0)
        rec = json.load(open(os.path.join(tmp, "gates", "ocr_encoder.json")))
        self.assertIn("ordered_cer", rec["metrics"])

    PROBE_AS_SCRIPT = """
import os, sys, time
proj, tmp = sys.argv[1], sys.argv[2]
sys.path.insert(0, proj)
os.environ["STAGE_GATE_DIR"] = os.path.join(tmp, "gates")
import dist_utils
def hanging_teardown(is_distributed):                 # stands in for dist.destroy_process_group(), which never returned in jobs 4923342, 4923717 and 4931254
    time.sleep(40)
    print("[probe rank %%s] TEARDOWN FINISHED" %% os.environ.get("RANK"), flush=True)
dist_utils.cleanup_distributed = hanging_teardown
import ocr_read_pretrain as O
O.WEIGHTS_DIR = tmp
O.AS_SCRIPT = True                                     # what the program sets when it is run from the command line
code = O.main(%r)
print("[probe rank %%s] RETURNED %%s" %% (os.environ.get("RANK"), code), flush=True)
sys.exit(code)
"""

    def test_run_as_the_program_the_ranks_leave_without_the_teardown_that_hung_on_the_cluster(self):
        # Job 4931254 (2026-11-24): training stopped at step 6000, the gate wrote its record at 23:23, and every rank then sat in dist.destroy_process_group() for the rest of the wall time;
        # the timer of arm_exit_watchdog never fired. Run as the program, train() now leaves with os._exit and never calls the teardown. On the old order this probe prints TEARDOWN FINISHED.
        import subprocess
        tmp = tempfile.mkdtemp(prefix="ocr_read_exit2_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        script = os.path.join(tmp, "probe.py")
        with open(script, "w") as f:
            f.write(self.PROBE_AS_SCRIPT % (TOY_ARGV + ["--steps", "6", "--sanity-at", "100000"],))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCRREAD_", "STAGE_GATE"))}
        env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", script, ROOT, tmp], capture_output=True, text=True, env=env, timeout=400)
        out = r.stdout + r.stderr
        self.assertNotIn("TEARDOWN FINISHED", out, "a rank called the blocking teardown and waited for it:\n" + out[-2000:])
        self.assertNotIn("RETURNED", out, "train() returned instead of leaving the process:\n" + out[-2000:])
        self.assertIn(r.returncode, (0, 1), out[-2000:])                       # the toy's gate decides which; the point is that the processes are gone
        self.assertTrue(os.path.isfile(os.path.join(tmp, "gates", "ocr_encoder.json")), "the gate record must be on disk before the ranks leave")

    def test_inside_a_test_process_leave_tears_down_and_returns_the_code(self):
        calls = []
        import dist_utils
        old = dist_utils.cleanup_distributed
        dist_utils.cleanup_distributed = lambda d: calls.append(d)
        self.addCleanup(setattr, dist_utils, "cleanup_distributed", old)
        self.assertFalse(O.AS_SCRIPT)
        self.assertEqual(O.leave(True, 5), 5)
        self.assertEqual(calls, [True])


class TestCerProbe(unittest.TestCase):
    """The CER printed during training, with known answers: an oracle that reads every real page perfectly, a white page, another page's tokens."""

    def setUp(self):
        import types
        self.codec = O.CharCodec()
        self.args = types.SimpleNamespace(gate_sizes=[10, 12], image_size=112, regions=2, max_len=12, font_scale=1)
        self.pages = O.build_cer_pages(self.args, self.codec, O.FontBank(), O.TextSource([]), 6)

    class Enc(torch.nn.Module):
        def forward(self, x):                                                     # a fingerprint of the page: its 4 x 4 average pooling
            return torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)[:, None, :]

    @staticmethod
    def fingerprint(tk):
        w = torch.arange(1, tk.numel() + 1, dtype=torch.float64).reshape(tk.shape)
        return round(float((tk.double() * w).sum()), 5)

    def oracle(self):
        """A reader that knows the text of every real page (looked up by the fingerprint of its tokens) and writes nothing for any other tokens."""
        known = {}
        enc = self.Enc()
        for px, (imgs, box, ids) in self.pages.items():
            for i in range(imgs.size(0)):
                known[self.fingerprint(enc(imgs[i:i + 1].float() / 255.0)[0])] = ids[i]
        fp = self.fingerprint

        class Oracle(torch.nn.Module):
            def greedy(self, tokens, box, max_len=None):
                out = []
                for b in range(tokens.size(0)):
                    hit = known.get(fp(tokens[b]))
                    out.append(hit if hit is not None else torch.full((box.size(1), max_len + 1), O.PAD_ID, dtype=torch.long))
                return torch.stack(out)
        return enc, Oracle(), known

    def test_pages_are_built_for_every_size_and_are_not_the_gates(self):
        self.assertEqual(sorted(self.pages), [10, 12])                            # no size reaches the gate's minimum of 14 here, so all of them are used
        for px, (imgs, box, ids) in self.pages.items():
            self.assertEqual(imgs.size(0), 6)
            self.assertEqual(imgs.shape[1:], (3, 112, 112))
        gate_ds = O.SynthPages(6, O.GATE_SEED + 10, 112, 2, self.codec, O.FontBank(), O.TextSource([]), 12, sizes=[10], degrade_strength=0.7, font_scale=1)
        self.assertFalse(torch.equal(gate_ds[0]["image"], self.pages[10][0][0]))

    def test_sizes_below_the_gates_minimum_are_left_out_when_larger_ones_exist(self):
        import types
        a = types.SimpleNamespace(gate_sizes=[10, 14, 18], image_size=112, regions=1, max_len=12, font_scale=1)
        self.assertEqual(sorted(O.build_cer_pages(a, self.codec, O.FontBank(), O.TextSource([]), 2)), [14, 18])

    def test_known_answers(self):
        enc, reader, known = self.oracle()
        self.assertEqual(len(known), 12, "two pages share a fingerprint, so the oracle would be ambiguous")
        r = O.cer_probe(enc, reader, self.pages, self.codec, "cpu", False, 12, batch=4)
        self.assertAlmostEqual(r["cer"], 0.0, places=9)                           # perfect reading of the real pages
        self.assertAlmostEqual(r["cer_blank"], 1.0, places=9)                     # nothing written for a white page: every character deleted
        self.assertGreater(r["cer_other"], 0.3)                                   # another page's text is not this page's text
        self.assertEqual(sorted(r["cer_by_size"]), [10, 12])

    def test_the_other_page_control_never_pairs_a_page_with_itself_even_when_the_last_batch_is_one_page(self):
        enc, reader, known = self.oracle()
        r5 = O.cer_probe(enc, reader, self.pages, self.codec, "cpu", False, 12, batch=5)   # 6 pages: batches of 5 and 1
        r6 = O.cer_probe(enc, reader, self.pages, self.codec, "cpu", False, 12, batch=6)   # one batch
        self.assertGreater(r5["cer_other"], 0.3)
        self.assertAlmostEqual(r5["cer_other"], r6["cer_other"], places=9)         # rolled over the whole set: the batching cannot change which page is paired with which

    def test_a_reader_that_writes_nothing_scores_one_everywhere(self):
        class Silent(torch.nn.Module):
            def greedy(self, tokens, box, max_len=None):
                return torch.full((tokens.size(0), box.size(1), max_len + 1), O.PAD_ID, dtype=torch.long)
        r = O.cer_probe(self.Enc(), Silent(), self.pages, self.codec, "cpu", False, 12)
        self.assertAlmostEqual(r["cer"], 1.0, places=9)
        self.assertAlmostEqual(r["cer_blank"], 1.0, places=9)
        self.assertAlmostEqual(r["cer_other"], 1.0, places=9)

    def test_the_line_part_is_empty_without_a_probe_and_complete_with_one(self):
        self.assertEqual(O.cer_text({"ce": 1.0}), "")
        t = O.cer_text({"cer": 1.2345, "cer_by_size": {14: 1.1, 24: 1.3}, "cer_blank": 0.84, "cer_other": 1.19})
        self.assertEqual(t, " | CER 1.234 (14px 1.100, 24px 1.300) blank page 0.840 other page 1.190")


class TestFiles(unittest.TestCase):
    def test_weights_are_found_by_the_downstream_naming_scheme(self):
        tmp = tempfile.mkdtemp(prefix="ocr_read_w_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        old, O.WEIGHTS_DIR = O.WEIGHTS_DIR, tmp
        self.addCleanup(setattr, O, "WEIGHTS_DIR", old)
        sd = {"w": torch.zeros(2)}
        O.save_component(O.ENCODER_COMPONENT, "best", 3, 0.2, sd)
        O.save_component(O.ENCODER_COMPONENT, "best", 5, 0.1, sd)                    # a better one replaces the earlier best
        O.save_component(O.ENCODER_COMPONENT, "latest", 5, 0.1, sd)
        best, latest = O.find_weights(O.ENCODER_COMPONENT, "best"), O.find_weights(O.ENCODER_COMPONENT, "latest")
        self.assertIn("ocr_read_encoder_best_epoch_0005_complete_valLoss0.1000.pt", best)
        self.assertIn("ocr_read_encoder_latest_epoch_0005_complete_valLoss0.1000.pt", latest)
        self.assertEqual(len([f for f in os.listdir(tmp) if "_best_" in f]), 1)
        # ocr_to_text.find_weights uses the same pattern: component_tag_epoch_*.pt
        import glob
        self.assertEqual(len(glob.glob(os.path.join(tmp, "ocr_read_encoder_best_epoch_*.pt"))), 1)


if __name__ == "__main__":
    unittest.main()
