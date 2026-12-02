"""
Tests for the Round 4 / Round 5 additions of ocr_to_text.py and reasoning_to_text.py (CHANGELOG_ocr_to_text.md Round 4, CHANGELOG_reasoning_to_text.md
Round 5; all opt-in): the text layer followed from the weights a stage starts from (the escape marker), the replay of the wide-full text rows with their own
token caps, the worked solutions as decoder targets, the decoder learning-rate scale, and the state-diversity (KoLeo) term of the OCR stage.

The model-sized parts (a full training step through the real encoders) are covered by `tools/mock_runs.py` (fit, ocr, reasoning); here the
functions are tested on small stand-ins. Everything runs in temporary folders; the real weights/ and progress files are compared before and after.
    <environment with torch> test_stage_layer_replay.py -v
"""
import csv
import inspect
import json
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))

_TMP = tempfile.mkdtemp(prefix="layer_test_")
os.environ["OCR2T_SCRATCH_DIR"] = os.path.join(_TMP, "scratch") + os.sep
os.environ["OCR2T_STATE_DIR"] = os.path.join(_TMP, "state_ocr")
os.environ["OCR2T_WEIGHTS_DIR"] = os.path.join(_TMP, "weights_ocr")
os.environ["R2T_SCRATCH_DIR"] = os.path.join(_TMP, "scratch") + os.sep
os.environ["R2T_STATE_DIR"] = os.path.join(_TMP, "state_r2t")
os.environ["R2T_WEIGHTS_DIR"] = os.path.join(_TMP, "weights_r2t")
for k in ("OCR2T_INIT_PREFIX", "OCR2T_REPLAY", "OCR2T_REPLAY_SOURCES", "OCR2T_OVERRIDES", "OCR2T_REPLAY_TAG", "OCR2T_T2T_DATA_DIR", "OCR2T_REPLAY_POOL",
          "OCR2T_TEXT_ESCAPE", "OCR2T_TEXT_ESCAPE_DIGITS", "OCR2T_IGNORE_STAGE0_CONFIG",
          "R2T_PHASE", "R2T_SELECTOR", "R2T_INIT_PREFIX", "R2T_COLD_START", "R2T_REPLAY", "R2T_OVERRIDES", "R2T_TEXT_REPLAY", "R2T_TEXT_REPLAY_TAG",
          "R2T_TEXT_REPLAY_SOURCES", "R2T_TEXT_REPLAY_POOL", "R2T_T2T_DATA_DIR", "R2T_TEXT_ESCAPE", "R2T_TEXT_ESCAPE_DIGITS", "T2T_DECODER_TOKEN_MEMORY"):
    os.environ.pop(k, None)
os.makedirs(os.environ["OCR2T_WEIGHTS_DIR"])
os.makedirs(os.environ["R2T_WEIGHTS_DIR"])

import ocr_to_text as ocr  # noqa: E402
import reasoning_to_text as R  # noqa: E402
import t2t_replay  # noqa: E402
import text_escape  # noqa: E402
from models.Experts.TextOutput import TextOutputExpert  # noqa: E402

ON = {"version": "v1", "digits": False}


def _real_state():
    w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(w)) if os.path.isdir(w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if "_progress" in n and n.endswith(".json")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real weights or progress files"


def touch(directory, name):
    with open(os.path.join(directory, name), "w") as f:
        f.write("x")


def clear(directory):
    for n in os.listdir(directory):
        os.remove(os.path.join(directory, n))


def write_marker(directory, prefix, settings=ON):
    with open(os.path.join(directory, f"{prefix}_text_escape.json"), "w") as f:
        json.dump(settings, f)


def source_of(fn):
    return inspect.getsource(fn)


class TestOcrTextLayer(unittest.TestCase):
    def setUp(self):
        clear(ocr.WEIGHTS_DIR)
        ocr.reset_text_layer()
        self.patches = [mock.patch.object(ocr, "INIT_PREFIX", "t2t_stage2_wide-full_cf")]
        for p in self.patches:
            p.start()
        os.environ.pop("OCR2T_TEXT_ESCAPE", None)
        os.environ.pop("OCR2T_TEXT_ESCAPE_DIGITS", None)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        os.environ.pop("OCR2T_TEXT_ESCAPE", None)
        ocr.reset_text_layer()
        clear(ocr.WEIGHTS_DIR)

    def test_off_when_the_starting_weights_have_no_marker(self):
        self.assertIsNone(ocr.text_layer())

    def test_the_marker_beside_the_init_weights_is_adopted_without_any_variable(self):
        write_marker(ocr.WEIGHTS_DIR, "t2t_stage2_wide-full_cf")
        self.assertEqual(ocr.text_layer(), ON)

    def test_own_weights_govern_a_resume(self):
        write_marker(ocr.WEIGHTS_DIR, "t2t_stage2_wide-full_cf")
        touch(ocr.WEIGHTS_DIR, "ocr2t_expert_registry_latest_epoch_0001_batch_0000010.pt")       # a stage that already trained without the layer
        self.assertIsNone(ocr.text_layer())
        ocr.reset_text_layer()
        write_marker(ocr.WEIGHTS_DIR, "ocr2t")
        self.assertEqual(ocr.text_layer(), ON)

    def test_an_explicit_value_that_contradicts_the_weights_stops_the_run(self):
        write_marker(ocr.WEIGHTS_DIR, "t2t_stage2_wide-full_cf")
        os.environ["OCR2T_TEXT_ESCAPE"] = "0"
        with self.assertRaises(ValueError):
            ocr.text_layer()
        ocr.reset_text_layer()
        clear(ocr.WEIGHTS_DIR)
        os.environ["OCR2T_TEXT_ESCAPE"] = "1"
        with self.assertRaises(ValueError):
            ocr.text_layer()

    def test_rows_are_written_in_the_layer_and_images_are_shared(self):
        write_marker(ocr.WEIGHTS_DIR, "t2t_stage2_wide-full_cf")
        image = object()
        src = [{"input": "What is a*b?", "target": "x^2", "aux": "x^2|x_2", "source": "docvqa", "image": image, "doc": "d1"}]
        out = ocr.rows_to_layer(src)
        self.assertEqual(out[0]["input"], "What is a@sb?")
        self.assertEqual(out[0]["target"], "x@c2")
        self.assertEqual(out[0]["aux"], "x@c2|x@u2")
        self.assertIs(out[0]["image"], image)
        self.assertEqual(out[0]["doc"], "d1")
        self.assertEqual(src[0]["input"], "What is a*b?")                                  # the stored rows are not changed

    def test_with_the_layer_off_the_rows_are_returned_as_they_are(self):
        src = [{"input": "a*b", "target": "t", "aux": "", "source": "docvqa", "image": None}]
        self.assertIs(ocr.rows_to_layer(src), src)

    def test_the_reward_is_judged_on_plain_text_and_logs_show_plain_text(self):
        write_marker(ocr.WEIGHTS_DIR, "t2t_stage2_wide-full_cf")
        self.assertEqual(ocr.compute_reward_metric("a@sb", "a@sb", ""), 1.0)
        self.assertEqual(ocr.compute_reward_metric("a@sb", "c@sd", "c@sd|e"), 0.0)
        self.assertEqual(ocr.compute_reward_metric("e", "c@sd", "c@sd|e"), 1.0)           # an alias
        self.assertEqual(ocr.display_text("a@sb"), "a*b")

    def test_the_reward_with_the_layer_off_is_unchanged(self):
        self.assertEqual(ocr.compute_reward_metric("Paris", "paris", ""), 1.0)
        self.assertEqual(ocr.display_text("a@sb"), "a@sb")


class TestOcrReplayAndKoleo(unittest.TestCase):
    def setUp(self):
        self.d = os.path.join(_TMP, "t2tdata")
        os.makedirs(self.d, exist_ok=True)
        with open(os.path.join(self.d, "compiled_wide-full.meta.json"), "w") as f:
            json.dump({"wide_sources": ["orca_math", "xsum"], "target_caps": {"orca_math": 512, "xsum": 64},
                       "licenses": {"orca_math": {"decision": "ok"}, "xsum": {"decision": "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)"}}}, f)
        self.meta = t2t_replay.meta_for(self.d, "wide-full")

    def test_the_replay_notation_with_a_dataset_meta(self):
        self.assertEqual(ocr.parse_ocr_replay("0.5", "old,wide", self.meta)["sources"], t2t_replay.OLD_SOURCES + ["orca_math"])
        self.assertEqual(ocr.parse_ocr_replay("0.5", "asqa,xsum", self.meta), {"fraction": 0.5, "sources": ["asqa", "xsum"]})
        self.assertEqual(ocr.parse_ocr_replay("0.5", None, self.meta)["sources"], ocr.T2T_SOURCES)          # the default is still the six base sources
        with self.assertRaises(ValueError):
            ocr.parse_ocr_replay("0.5", "wide", {})                                                          # no wide sources in this dataset
        with self.assertRaises(ValueError):
            ocr.parse_ocr_replay("0.5", "old,wide,orca_math", self.meta)                                     # listed twice
        self.assertIsNone(ocr.parse_ocr_replay("0", "wide", self.meta))

    def test_without_a_meta_only_the_six_base_sources_are_known_as_before(self):
        with self.assertRaises(ValueError):
            ocr.parse_ocr_replay("0.5", "orca_math")

    def test_the_environment_reaches_the_module(self):
        env = {**os.environ, "OCR2T_REPLAY": "0.5", "OCR2T_REPLAY_TAG": "wide-full", "OCR2T_T2T_DATA_DIR": self.d, "OCR2T_REPLAY_SOURCES": "old,wide",
               "OCR2T_REPLAY_POOL": "1234", "OCR2T_OVERRIDES": json.dumps({"reward.koleo_coef": 1.0})}
        code = ("import json, ocr_to_text as o; print(json.dumps([o.OCR_REPLAY, o.REPLAY_POOL, o.HYPERPARAMS['reward']['koleo_coef'], "
                "sorted(o.REPLAY_META)]))")
        out = subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONDONTWRITEBYTECODE": "1"}, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-600:])
        replay, pool, koleo, meta_keys = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(replay["sources"], t2t_replay.OLD_SOURCES + ["orca_math"])
        self.assertEqual((pool, koleo), (1234, 1.0))
        self.assertIn("wide_sources", meta_keys)

    def test_the_defaults_are_unchanged(self):
        self.assertIsNone(ocr.OCR_REPLAY)
        self.assertIsNone(ocr.REPLAY_POOL)
        self.assertEqual(ocr.HYPERPARAMS["reward"]["koleo_coef"], 0.0)

    def test_the_koleo_override_is_a_known_reward_key_and_a_typo_raises(self):
        hp = json.loads(json.dumps(ocr.HYPERPARAMS))
        ocr.apply_ocr_overrides('{"reward.koleo_coef": 0.5}', hp)
        self.assertEqual(hp["reward"]["koleo_coef"], 0.5)
        with self.assertRaises(KeyError):
            ocr.apply_ocr_overrides('{"reward.koleo_coeff": 0.5}', hp)

    def test_koleo_is_larger_for_collapsed_states_and_zero_for_one_row(self):
        torch.manual_seed(0)
        spread = torch.randn(8, 16)
        collapsed = torch.ones(8, 16) + 0.01 * torch.randn(8, 16)
        self.assertGreater(ocr.koleo_loss(collapsed).item(), ocr.koleo_loss(spread).item())
        self.assertEqual(ocr.koleo_loss(torch.randn(1, 16)).item(), 0.0)
        collapsed.requires_grad_(True)
        ocr.koleo_loss(collapsed).backward()
        self.assertIsNotNone(collapsed.grad)

    def test_the_replayed_targets_keep_their_caps_in_the_codec(self):
        caps = t2t_replay.target_caps(self.meta, ["asqa", "orca_math", "xsum"])
        codec = ocr.RowCodec(32, caps={**ocr.TARGET_CAPS, **caps})
        long_text = " ".join(["word"] * 300)
        n_page = codec.for_row({"source": "docvqa"}).encode_target(long_text, "cpu").size(1)
        n_orca = codec.for_row({"source": "orca_math"}).encode_target(long_text, "cpu").size(1)
        n_xsum = codec.for_row({"source": "xsum"}).encode_target(long_text, "cpu").size(1)
        self.assertEqual((n_page, n_xsum), (32, 64))
        self.assertGreater(n_orca, 250)                                                  # not cut at 32 (a cut target teaches a false early stop)


class TestOcrWiring(unittest.TestCase):
    def setUp(self):
        self.train = source_of(ocr.train)

    def test_the_marker_is_written_before_the_model_is_built(self):
        self.assertLess(self.train.index("text_escape.write_marker(WEIGHTS_DIR, OWN_PREFIX"), self.train.index("build_model(device"))

    def test_the_replay_is_read_through_the_shared_module_with_the_stages_layer_and_caps(self):
        self.assertIn('t2t_replay.read_rows(T2T_DATA_DIR, REPLAY_TAG, "train", OCR_REPLAY["sources"], text_layer()', self.train)
        self.assertIn("t2t_replay.target_caps(REPLAY_META", self.train)
        self.assertIn("RowCodec(gcfg[\"max_target_len\"], caps=", self.train)

    def test_the_koleo_term_joins_the_optimizer_step_before_the_gradients_are_synchronised(self):
        self.assertLess(self.train.index("(koleo_coef * koleo_val).backward()"), self.train.index("sync_gradients(model.parameters(), world_size)"))
        self.assertIn("if koleo_coef > 0:", self.train)

    def test_data_rows_go_through_the_layer_wherever_they_are_loaded(self):
        src = source_of(ocr.load_rows)
        self.assertIn("rows_to_layer(list(ds))", src)             # the plain path (Round 6 only renamed the dataset variable)
        self.assertIn("return rows_to_layer(rows)", src)          # the extended-data path (CHANGELOG_ocr_to_text.md Round 6)
        self.assertEqual(src.count("return "), 2)                 # no way out of load_rows that skips the layer

    def test_the_launcher_says_how_to_use_the_new_options(self):
        with open(os.path.join(ROOT, "ocr_to_text.sh")) as f:
            sh = f.read()
        self.assertIn("OCR2T_REPLAY_TAG", sh)
        self.assertIn("koleo_coef", sh)


class TestReasoningTextLayer(unittest.TestCase):
    def setUp(self):
        clear(R.WEIGHTS_DIR)
        R.reset_text_layer()
        os.environ.pop("R2T_TEXT_ESCAPE", None)

    def tearDown(self):
        os.environ.pop("R2T_TEXT_ESCAPE", None)
        R.reset_text_layer()
        clear(R.WEIGHTS_DIR)

    def test_the_first_phase_follows_the_init_weights(self):
        with mock.patch.object(R, "INIT_PREFIX", "ocr2t"):
            self.assertIsNone(R.text_layer())
            R.reset_text_layer()
            write_marker(R.WEIGHTS_DIR, "ocr2t")
            self.assertEqual(R.text_layer(), ON)

    def test_a_later_phase_follows_its_predecessor_not_the_init_prefix(self):
        with mock.patch.object(R, "STAGE_PREFIX", "reasoning_vae_text"), mock.patch.object(R, "PHASE_CFG", R.PHASES["vae_text"]), \
                mock.patch.object(R, "INIT_PREFIX", "ocr2t"):
            write_marker(R.WEIGHTS_DIR, "ocr2t")
            self.assertIsNone(R.text_layer())                                           # trm_ocr (its predecessor) has no marker
            R.reset_text_layer()
            write_marker(R.WEIGHTS_DIR, "reasoning_trm_ocr")
            self.assertEqual(R.text_layer(), ON)
            self.assertEqual(R.start_weights()[0], "reasoning_trm_ocr")

    def test_own_weights_govern_a_resume(self):
        touch(R.WEIGHTS_DIR, "reasoning_trm_text_expert_registry_latest_epoch_0001_batch_0000010.pt")
        with mock.patch.object(R, "INIT_PREFIX", "ocr2t"):
            write_marker(R.WEIGHTS_DIR, "ocr2t")
            self.assertIsNone(R.text_layer())                                           # the phase already trained without the layer
            R.reset_text_layer()
            write_marker(R.WEIGHTS_DIR, "reasoning_trm_text")
            self.assertEqual(R.text_layer(), ON)

    def test_an_explicit_value_that_contradicts_the_weights_stops_the_run(self):
        with mock.patch.object(R, "INIT_PREFIX", "ocr2t"):
            write_marker(R.WEIGHTS_DIR, "ocr2t")
            os.environ["R2T_TEXT_ESCAPE"] = "0"
            with self.assertRaises(ValueError):
                R.text_layer()

    def test_rows_trajectories_and_the_reward_follow_the_layer(self):
        with mock.patch.object(R, "INIT_PREFIX", "ocr2t"):
            write_marker(R.WEIGHTS_DIR, "ocr2t")
            row = {"input": "Find x^2 * y.", "target": "\\frac{1}{2}", "aux": "\\frac{1}{2}", "source": "numinamath", "image": None,
                   "trajectory": "We have {x}_1 so \\boxed{\\frac{1}{2}}.", "traj_answer": "\\frac{1}{2}"}
            out = R.rows_to_layer([row])[0]
            self.assertEqual(out["input"], "Find x@c2 @s y.")
            self.assertEqual(out["target"], "@bfrac@o1@e@o2@e")
            self.assertEqual(out["trajectory"], row["trajectory"])                      # long fields are converted where they are used, not here
            text, answer = R.row_trajectory(out)
            self.assertEqual(text, text_escape.escape(row["trajectory"]))
            self.assertEqual(answer, "@bfrac@o1@e@o2@e")
            self.assertEqual(R.compute_reward_metric("numinamath", out["target"], out["target"], out["aux"]), 1.0)
            self.assertEqual(R.display_text(out["target"]), "\\frac{1}{2}")

    def test_with_the_layer_off_everything_is_as_before(self):
        row = {"input": "a*b", "target": "t", "aux": "", "source": "gsm8k", "image": None, "trajectory": "x*y", "traj_answer": "t"}
        rows = [row]
        self.assertIs(R.rows_to_layer(rows), rows)
        self.assertEqual(R.row_trajectory(row), ("x*y", "t"))
        self.assertEqual(R.compute_reward_metric("gsm8k", "12", "12", ""), 1.0)


class TestReasoningTextReplay(unittest.TestCase):
    def setUp(self):
        self.d = os.path.join(_TMP, "t2tdata_r")
        os.makedirs(self.d, exist_ok=True)
        meta = {"wide_sources": ["orca_math", "xsum"], "target_caps": {"orca_math": 512, "xsum": 64}, "text_escape": ON,
                "licenses": {"orca_math": {"decision": "ok"}, "xsum": {"decision": "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)"}}}
        with open(os.path.join(self.d, "compiled_wide-full.meta.json"), "w") as f:
            json.dump(meta, f)
        self.meta = t2t_replay.meta_for(self.d, "wide-full")

    def test_off_by_default_and_bad_values_raise(self):
        self.assertIsNone(R.TEXT_REPLAY)
        for raw in (None, "", "  ", "0"):
            self.assertIsNone(R.parse_text_replay(raw, None, self.meta))
        for raw in ("x", "-1", "3", "nan"):
            with self.assertRaises(ValueError, msg=raw):
                R.parse_text_replay(raw, None, self.meta)

    def test_default_sources_are_the_base_sources_plus_the_clean_wide_ones(self):
        got = R.parse_text_replay("0.25", None, self.meta)
        self.assertEqual(got, {"fraction": 0.25, "sources": t2t_replay.OLD_SOURCES + ["orca_math"]})
        self.assertEqual(R.parse_text_replay("0.25", None, {})["sources"], t2t_replay.OLD_SOURCES)       # the 'long' dataset: no wide sources
        self.assertEqual(R.parse_text_replay("0.25", "asqa,xsum", self.meta)["sources"], ["asqa", "xsum"])  # a flagged source only when named

    def test_the_environment_reaches_the_module(self):
        env = {**os.environ, "R2T_TEXT_REPLAY": "0.25", "R2T_TEXT_REPLAY_TAG": "wide-full", "R2T_T2T_DATA_DIR": self.d, "R2T_TEXT_REPLAY_POOL": "777",
               "R2T_OVERRIDES": json.dumps({"reward.trajectory_decoder_coef": 0.5, "decoder_lr_scale": 0.1, "global.max_trajectory_target_len": 300})}
        code = ("import json, reasoning_to_text as r; print(json.dumps([r.TEXT_REPLAY, r.TEXT_REPLAY_POOL, r.HYPERPARAMS['reward']['trajectory_decoder_coef'], "
                "r.HYPERPARAMS['decoder_lr_scale'], r.HYPERPARAMS['global']['max_trajectory_target_len']]))")
        out = subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONDONTWRITEBYTECODE": "1"}, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-600:])
        replay, pool, coef, scale, cap = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(replay["sources"], t2t_replay.OLD_SOURCES + ["orca_math"])
        self.assertEqual((pool, coef, scale, cap), (777, 0.5, 0.1, 300))

    def test_the_defaults_are_unchanged(self):
        self.assertEqual(R.HYPERPARAMS["reward"]["trajectory_decoder_coef"], 0.0)
        self.assertEqual(R.HYPERPARAMS["reward"]["trajectory_decoder_prob"], 1.0)
        self.assertEqual(R.HYPERPARAMS["decoder_lr_scale"], 1.0)
        self.assertEqual(R.HYPERPARAMS["global"]["max_trajectory_target_len"], 384)

    def test_replay_rows_are_text_rows_outside_the_reasoning_sources_with_the_flag(self):
        row = R.text_replay_row({"input": "q", "target": "t", "source": "t2t_gsm8k", "aux": "", "image": None})
        self.assertTrue(row["text_replay"])
        self.assertEqual((row["trajectory"], row["traj_answer"], row["row_id"]), ("", "", None))
        self.assertFalse(R.row_needs_reasoning(row))                       # t2t_gsm8k is not the reasoning source gsm8k
        with mock.patch.object(R, "SELECTOR", "fixed"):
            self.assertTrue(R.row_needs_reasoning(row))

    def test_the_row_codec_gives_replayed_rows_their_cap_and_keeps_the_rest(self):
        codec = R.RowCodec(8, caps={"t2t_orca_math": 400})
        long_text = " ".join(["word"] * 300)
        self.assertEqual(codec.for_row({"source": "gsm8k"}).encode_target(long_text, "cpu").size(1), 8)
        self.assertGreater(codec.for_row({"source": "t2t_orca_math"}).encode_target(long_text, "cpu").size(1), 250)
        self.assertEqual(codec.encode_target(long_text, "cpu").size(1), 8)
        self.assertEqual(codec.max_len, 8)
        self.assertIs(codec.sp, codec.short.sp)


class TestTrajectoryDecoderLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.expert = TextOutputExpert(vocab_size=32000, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1)
        self.state = torch.randn(1, 5, 32)
        self.codec = R.SpmCodec(max_len=8)
        self.coefs = R.HYPERPARAMS["reward"]
        self.text = "First add two and three to get five. Then double it to get ten."
        self.n = len(self.codec.sp.encode_as_ids(self.text))

    def loss(self, text=None, answer="10", gold="10", cap=384):
        return R.trajectory_decoder_loss(self.expert, self.state, self.text if text is None else text, answer, gold, self.codec, "cpu", self.coefs, cap)

    def test_a_trusted_trajectory_gives_a_loss_with_gradient(self):
        out = self.loss()
        self.assertTrue(torch.isfinite(out))
        out.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.expert.parameters()))

    def test_the_whole_trajectory_is_the_target_with_bos_and_eos_and_nothing_is_cut(self):
        seen = {}
        real = R.teacher_forced_forward

        def spy(expert, state, tgt_in):
            seen["len"] = tgt_in.size(1)
            seen["first"] = int(tgt_in[0, 0])
            return real(expert, state, tgt_in)
        with mock.patch.object(R, "teacher_forced_forward", spy):
            self.loss()
        self.assertEqual(seen["len"], self.n + 1)                          # BOS + every token (EOS is the last label)
        self.assertEqual(seen["first"], R.BOS_ID)
        self.assertGreater(self.n, 8)                                      # longer than the 8-token codec of an answer: it was not cut to that

    def test_a_trajectory_that_does_not_fit_is_skipped_never_cut(self):
        self.assertIsNotNone(self.loss(cap=self.n + 2))
        self.assertIsNone(self.loss(cap=self.n + 1))

    def test_an_untrusted_or_missing_trajectory_gives_none(self):
        self.assertIsNone(self.loss(text="", answer="10"))
        self.assertIsNone(self.loss(answer="completely unrelated words", gold="10"))        # fails the ROUGE gate of the imitation term
        self.assertIsNone(self.loss(answer="", gold="10"))


class _Reg(nn.Module):
    def __init__(self, dec, core):
        super().__init__()
        self.dec, self.core = dec, core

    def get_expert(self, name):
        return self.dec if name == "text_output" else self.core


class _Core(nn.Module):
    def __init__(self, vae=False):
        super().__init__()
        self.trm = nn.Linear(2, 2)
        self.vae = nn.Linear(2, 2) if vae else None


class _Model(nn.Module):
    def __init__(self, vae=False):
        super().__init__()
        self.combine, self.router, self.dec = nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)
        self.core = _Core(vae)
        self.expert_registry = _Reg(self.dec, self.core)
        self.frozen = nn.Linear(2, 2)
        for p in self.frozen.parameters():
            p.requires_grad_(False)


class TestDecoderLearningRate(unittest.TestCase):
    hp = {"learning_rate": 1e-3, "weight_decay": 0.01}

    def groups(self, scale, vae):
        m = _Model(vae)
        with mock.patch.dict(R.HYPERPARAMS, {"decoder_lr_scale": scale}):
            opt = R._build_optimizer(m, m.core, self.hp, vae_enabled=vae)
        return m, opt

    def test_the_default_is_the_old_single_group_or_the_old_three_groups(self):
        _, opt = self.groups(1.0, vae=False)
        self.assertEqual([g["lr"] for g in opt.param_groups], [1e-3])
        _, opt = self.groups(1.0, vae=True)
        self.assertEqual([g["lr"] for g in opt.param_groups], [1e-3, 1e-3 * R.HYPERPARAMS["vae_lr_scale"], 1e-3])

    def test_the_decoder_alone_is_slowed_and_every_trainable_parameter_is_in_one_group(self):
        for vae in (False, True):
            m, opt = self.groups(0.1, vae)
            lrs = [g["lr"] for g in opt.param_groups]
            self.assertAlmostEqual(lrs[-1], 1e-4)                                         # the decoder's group is the last one
            self.assertEqual({id(p) for p in opt.param_groups[-1]["params"]}, {id(p) for p in m.dec.parameters()})
            ids = [id(p) for g in opt.param_groups for p in g["params"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), {id(p) for p in m.parameters() if p.requires_grad})
            if vae:
                self.assertAlmostEqual(lrs[1], 1e-3 * R.HYPERPARAMS["vae_lr_scale"])      # the reasoning core keeps its own near-frozen rate


class TestReasoningWiring(unittest.TestCase):
    def setUp(self):
        self.train = source_of(R.train)

    def test_a_replayed_row_skips_the_rl_term_and_self_correction(self):
        self.assertIn("if not is_text_replay and rng.random() < self_correct_p:", self.train)
        self.assertLess(self.train.index("if is_text_replay:\n                loss = supervised_loss"), self.train.index("reasoning_rl_term(text_output, state, row)"))

    def test_the_trajectory_term_is_added_outside_the_supervised_rl_schedule(self):
        self.assertLess(self.train.index("loss = sup_w * supervised_loss + rl_w * pg_loss"), self.train.index("loss = loss + traj_dec_coef * traj_dec_loss"))
        self.assertLess(self.train.index("loss = loss + traj_dec_coef * traj_dec_loss"), self.train.index("(loss / batch_size).backward()"))

    def test_the_text_window_is_renewed_each_epoch_before_the_order_is_drawn(self):
        loop = self.train[self.train.index("for epoch in range(start_epoch, epochs):"):]
        self.assertLess(loop.index("t2t_replay.rows_for_epoch(text_pools, text_total, epoch)"), loop.index("order = list(range(len(train_rows)))"))

    def test_rows_get_their_own_codec_for_the_answer_loss_and_validation(self):
        self.assertIn("row[\"target\"], codec.for_row(row), device, coefs,", self.train)
        self.assertIn("codec.for_row(r) if hasattr(codec, \"for_row\")", source_of(R.validate))

    def test_the_marker_is_written_in_train_and_in_the_rl_stage(self):
        self.assertIn("text_escape.write_marker(WEIGHTS_DIR, prefix, layer)", self.train)
        self.assertIn('text_escape.write_marker(WEIGHTS_DIR, rl_prefix, text_layer())', source_of(R.reasoning_rl))      # rl_prefix = phase_prefix(PHASE): reasoning_rl, or reasoning_rl_text / _image under v3

    def test_the_rl_stage_does_not_replay_text(self):
        self.assertNotIn("TEXT_REPLAY", source_of(R.reasoning_rl))

    def test_the_launcher_says_how_to_use_the_new_options(self):
        with open(os.path.join(ROOT, "reasoning_to_text.sh")) as f:
            sh = f.read()
        for word in ("R2T_TEXT_REPLAY", "trajectory_decoder_coef", "decoder_lr_scale"):
            self.assertIn(word, sh)


if __name__ == "__main__":
    unittest.main()
