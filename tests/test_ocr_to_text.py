"""
Tests for the OCR stage's place in the pipeline text_to_text -> ocr_to_text -> reasoning_to_text (CHANGELOG_ocr_to_text.md, Round 1):
the opt-in starting point (OCR2T_INIT_PREFIX), the stage-0 decoder configuration, the text_to_text replay (OCR2T_REPLAY), OCR2T_OVERRIDES,
text-only rows in the page encoder path, and the loaders that no longer delete a weight file over a schema mismatch.
The model-sized parts (the real encoders, a full training step) are covered by `tools/mock_runs.py ocr`. Everything runs in temporary folders; the
real weights/ and progress files are compared before and after.
    <environment with torch> test_ocr_to_text.py -v
"""
import json
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import pickle
import sys
import tempfile
import unittest
from collections import Counter
from unittest import mock

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_TMP = tempfile.mkdtemp(prefix="ocr_test_")
os.environ["OCR2T_SCRATCH_DIR"] = os.path.join(_TMP, "scratch") + os.sep
os.environ["OCR2T_STATE_DIR"] = os.path.join(_TMP, "state")
os.environ["OCR2T_WEIGHTS_DIR"] = os.path.join(_TMP, "weights")
for k in ("OCR2T_INIT_PREFIX", "OCR2T_REPLAY", "OCR2T_REPLAY_SOURCES", "OCR2T_OVERRIDES", "OCR2T_REPLAY_TAG", "OCR2T_T2T_DATA_DIR",
          "OCR2T_IGNORE_STAGE0_CONFIG"):
    os.environ.pop(k, None)
os.makedirs(os.environ["OCR2T_WEIGHTS_DIR"])

import ocr_to_text as ocr  # noqa: E402


def _real_state():
    w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(w)) if os.path.isdir(w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if "_progress" in n and n.endswith(".json")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real weights or progress files"


def rows(source, n, prefix="q"):
    return [{"input": f"{prefix} {source} question {i}", "target": f"a{i}", "source": source, "aux": "", "image": None} for i in range(n)]


class TestPaths(unittest.TestCase):
    def test_state_and_weights_follow_the_environment_and_default_to_the_project(self):
        self.assertTrue(ocr.WEIGHTS_DIR.startswith(_TMP))
        self.assertTrue(ocr.PROGRESS_PATH.startswith(_TMP))
        self.assertTrue(ocr.STUDY_DIR.startswith(_TMP))
        self.assertTrue(ocr.DATA_DIR.startswith(_TMP))
        src = open(os.path.join(ROOT, "ocr_to_text.py")).read()
        self.assertIn('os.environ.get("OCR2T_WEIGHTS_DIR", os.path.join(PROJECT_DIR, "weights"))', src)
        self.assertIn('os.environ.get("OCR2T_STATE_DIR", PROJECT_DIR)', src)


class TestParseReplay(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(ocr.OCR_REPLAY)
        for raw in (None, "", "  ", "0"):
            self.assertIsNone(ocr.parse_ocr_replay(raw, None))

    def test_on_with_all_six_sources_by_default_or_a_chosen_few(self):
        self.assertEqual(ocr.parse_ocr_replay("0.5", None)["sources"], ocr.T2T_SOURCES)
        self.assertEqual(ocr.parse_ocr_replay("0.5", "trivia_qa, nq_open"), {"fraction": 0.5, "sources": ["trivia_qa", "nq_open"]})

    def test_bad_values_raise(self):
        for raw in ("x", "-1", "3", "nan"):
            with self.assertRaises(ValueError, msg=raw):
                ocr.parse_ocr_replay(raw, None)
        for srcs in ("docvqa", "trivia_qa,trivia_qa", "nonsense", ","):
            with self.assertRaises(ValueError, msg=srcs):
                ocr.parse_ocr_replay("0.5", srcs)


class TestOverrides(unittest.TestCase):
    def setUp(self):
        self.hp = {"epochs": 3, "tune_trials": 12, "tune_budget_batches": 250, "global": {"eval_every_batches": 300, "image_size": 896}}

    def test_keys_keep_the_type_and_hp_values_are_returned(self):
        hp = ocr.apply_ocr_overrides('{"epochs": "2", "global.eval_every_batches": 8, "hp.learning_rate": 1e-4, "tune_trials": 2}', self.hp)
        self.assertEqual((self.hp["epochs"], self.hp["tune_trials"], self.hp["global"]["eval_every_batches"]), (2, 2, 8))
        self.assertEqual(hp, {"learning_rate": 1e-4})

    def test_empty_and_unknown(self):
        self.assertEqual(ocr.apply_ocr_overrides("", self.hp), {})
        with self.assertRaises(KeyError):
            ocr.apply_ocr_overrides('{"nonsense": 1}', self.hp)
        with self.assertRaises(KeyError):
            ocr.apply_ocr_overrides('{"global.nonsense": 1}', self.hp)
        with self.assertRaises(ValueError):
            ocr.apply_ocr_overrides("[1]", self.hp)

    def test_hp_overrides_reach_the_hyperparameters_the_stage_trains_with(self):
        with mock.patch.object(ocr, "_HP_OVERRIDES", {"learning_rate": 5e-5}):
            hp = ocr.load_best_hparams()          # no tuned file in the temporary study folder: the defaults plus the override
        self.assertEqual(hp["learning_rate"], 5e-5)
        self.assertEqual(hp["batch_size"], ocr.HYPERPARAMS["defaults"]["batch_size"])


class TestReplayRows(unittest.TestCase):
    def setUp(self):
        self.train = rows("trivia_qa", 50) + rows("nq_open", 30) + rows("asqa", 10)

    def test_csv_rows_are_text_only_and_filtered(self):
        path = os.path.join(_TMP, "t.csv")
        with open(path, "w", newline="") as f:
            f.write("input,target,source,aux\nq1,a1,trivia_qa,x\nq2,a2,asqa,\nq3,a3,nq_open,\n")
        got = ocr.read_t2t_csv(path, ["trivia_qa", "nq_open"])
        self.assertEqual([r["source"] for r in got], ["trivia_qa", "nq_open"])
        self.assertTrue(all(r["image"] is None for r in got))

    def test_every_epoch_has_the_requested_number_with_an_even_split_and_new_rows(self):
        pools = ocr.build_replay_pools(self.train, ["trivia_qa", "nq_open"], seed=1)
        e0, e1 = ocr.replay_rows_for_epoch(pools, 10, 0), ocr.replay_rows_for_epoch(pools, 10, 1)
        self.assertEqual((len(e0), len(e1)), (10, 10))
        self.assertEqual(Counter(r["source"] for r in e0), Counter({"trivia_qa": 5, "nq_open": 5}))
        self.assertEqual(len({r["input"] for r in e0} & {r["input"] for r in e1}), 0)
        self.assertEqual([r["input"] for r in e1], [r["input"] for r in ocr.replay_rows_for_epoch(pools, 10, 1)])

    def test_a_source_without_rows_raises(self):
        with self.assertRaises(RuntimeError):
            ocr.build_replay_pools(rows("asqa", 3), ["trivia_qa"], seed=1)

    def test_validation_rows_exclude_training_questions(self):
        val = [{"input": f"  Q TRIVIA_QA   question {i}", "target": "x", "source": "trivia_qa", "aux": "", "image": None} for i in range(5)]
        val += rows("trivia_qa", 6, prefix="new")
        got, avail = ocr.replay_val_rows(self.train, val, ["trivia_qa"], 4, seed=2)
        self.assertEqual((len(got), avail), (4, {"trivia_qa": 6}))
        self.assertTrue(all(r["input"].startswith("new ") for r in got))


class DummyModule:
    """Stands in for combine / router / the registry: load_weights(path, map_location, strict) with a scripted outcome."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def load_weights(self, path, map_location=None, strict=True):
        self.calls.append((os.path.basename(path), strict))
        out = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(out, Exception):
            raise out
        return out


def touch(name):
    path = os.path.join(ocr.WEIGHTS_DIR, name)
    open(path, "wb").write(b"x")
    return path


class TestLoaders(unittest.TestCase):
    def setUp(self):
        for f in os.listdir(ocr.WEIGHTS_DIR):
            os.remove(os.path.join(ocr.WEIGHTS_DIR, f))

    def test_schema_mismatch_loads_with_strict_false_and_keeps_the_file(self):
        p = touch("ocr2t_combine_best_epoch_0001_complete_valLoss1.0000.pt")
        mod = DummyModule([RuntimeError("Error(s) in loading state_dict: Missing key(s) in state_dict: x"), "ok"])
        path, ret = ocr._load_weights_with_fallback(mod, "ocr2t_combine", "cpu")
        self.assertEqual((path, ret), (p, "ok"))
        self.assertEqual([c[1] for c in mod.calls], [True, False])
        self.assertTrue(os.path.exists(p))

    def test_a_truncated_file_is_deleted_and_the_next_tag_tried(self):
        bad = touch("ocr2t_combine_latest_epoch_0002_complete_valLoss1.2000.pt")
        good = touch("ocr2t_combine_best_epoch_0001_complete_valLoss1.0000.pt")
        mod = DummyModule([IndexError("pop from empty list"), "ok"])
        path, _ = ocr._load_weights_with_fallback(mod, "ocr2t_combine", "cpu")
        self.assertEqual(path, good)
        self.assertFalse(os.path.exists(bad))

    def test_an_unexpected_error_is_raised_and_nothing_is_deleted(self):
        p = touch("ocr2t_combine_best_epoch_0001_complete_valLoss1.0000.pt")
        with self.assertRaises(ValueError):
            ocr._load_weights_with_fallback(DummyModule([ValueError("surprise")]), "ocr2t_combine", "cpu")
        self.assertTrue(os.path.exists(p))

    def test_a_valid_file_the_safe_unpickler_refuses_is_kept(self):
        p = touch("ocr2t_combine_best_epoch_0001_complete_valLoss1.0000.pt")
        with self.assertRaises(pickle.UnpicklingError):
            ocr._load_weights_with_fallback(DummyModule([pickle.UnpicklingError("Weights only load failed. Unsupported global")]), "ocr2t_combine", "cpu")
        self.assertTrue(os.path.exists(p))


class TestWarmStart(unittest.TestCase):
    def setUp(self):
        for f in os.listdir(ocr.WEIGHTS_DIR):
            os.remove(os.path.join(ocr.WEIGHTS_DIR, f))

    def test_own_weights_win_over_the_init_prefix(self):
        touch("ocr2t_router_best_epoch_0001_complete_valLoss1.0000.pt")
        touch("t2t_stage2_long_p1_router_best_epoch_0003_complete_valLoss3.1.pt")
        mod = DummyModule([None])
        with mock.patch.object(ocr, "INIT_PREFIX", "t2t_stage2_long_p1"):
            self.assertEqual(ocr.warm_start_component(mod, "ocr2t_router", "router", "router", "cpu"), "own")
        self.assertTrue(mod.calls[0][0].startswith("ocr2t_router"))

    def test_the_init_prefix_is_used_when_there_are_no_own_weights(self):
        touch("t2t_stage2_long_p1_router_best_epoch_0003_complete_valLoss3.1.pt")
        mod = DummyModule([None])
        with mock.patch.object(ocr, "INIT_PREFIX", "t2t_stage2_long_p1"):
            self.assertEqual(ocr.warm_start_component(mod, "ocr2t_router", "router", "router", "cpu"), "init")
        self.assertTrue(mod.calls[0][0].startswith("t2t_stage2_long_p1_router"))

    def test_a_missing_init_prefix_file_stops_the_run(self):
        with mock.patch.object(ocr, "INIT_PREFIX", "t2t_stage2_long_p1"):
            with self.assertRaises(RuntimeError) as cm:
                ocr.warm_start_component(DummyModule([]), "ocr2t_router", "router", "router", "cpu")
        self.assertIn("OCR2T_INIT_PREFIX", str(cm.exception))

    def test_without_a_prefix_it_starts_fresh_as_before(self):
        with mock.patch.object(ocr, "INIT_PREFIX", None):
            self.assertEqual(ocr.warm_start_component(DummyModule([]), "ocr2t_router", "router", "router", "cpu"), "fresh")

    def test_the_registry_comes_from_the_prefix_too(self):
        touch("t2t_stage2_long_p1_expert_registry_best_epoch_0003_complete_valLoss3.1.pt")
        mod = DummyModule([None])
        with mock.patch.object(ocr, "INIT_PREFIX", "t2t_stage2_long_p1"):
            ocr.warm_start_component(mod, "ocr2t_expert_registry", "expert_registry", "expert_registry", "cpu")
        self.assertTrue(mod.calls[0][0].startswith("t2t_stage2_long_p1_expert_registry"))


class TestStage0Config(unittest.TestCase):
    def test_the_winner_environment_is_applied_unless_ignored(self):
        path = os.path.join(_TMP, "stage0_winner.json")
        json.dump({"config_env": {"T2T_DECODER_FFN_GATE": "1", "T2T_DECODER_LOGIT_CAP": 30.0, "T2T_X": None}}, open(path, "w"))
        env = {}
        winner = ocr.apply_stage0_winner_env(path, env)
        self.assertEqual(env, {"T2T_DECODER_FFN_GATE": "1", "T2T_DECODER_LOGIT_CAP": "30.0"})
        self.assertIsNotNone(winner)
        env2 = {"OCR2T_IGNORE_STAGE0_CONFIG": "1"}
        self.assertIsNone(ocr.apply_stage0_winner_env(path, env2))
        self.assertEqual(env2, {"OCR2T_IGNORE_STAGE0_CONFIG": "1"})
        self.assertIsNone(ocr.apply_stage0_winner_env(os.path.join(_TMP, "missing.json"), {}))

    def test_it_is_applied_at_import_only_when_a_prefix_is_set(self):
        src = open(os.path.join(ROOT, "ocr_to_text.py")).read()
        self.assertIn("if INIT_PREFIX:\n    apply_stage0_winner_env()", src)


class TestTextOnlyRows(unittest.TestCase):
    class Model:
        def __init__(self):
            self.encoded = []
            self.combine = lambda enc: ("combined", None, None)
            self.router = lambda combined: (None, "state")

        def encode(self, x, modality, previous=None):
            self.encoded.append(modality)
            return list(previous or []) + [(modality, x)]

    def test_a_text_only_row_skips_the_page_encoder(self):
        m = self.Model()
        self.assertEqual(ocr.encode_to_state(m, None, "what?"), "state")
        self.assertEqual(m.encoded, ["text"])

    def test_a_page_row_runs_the_page_encoder_first(self):
        m = self.Model()
        ocr.encode_to_state(m, torch.zeros(1, 3, 4, 4), "what?")
        self.assertEqual(m.encoded, ["ocr", "text"])

    def test_the_row_helper_returns_none_without_an_image(self):
        self.assertIsNone(ocr._row_image_tensor({"image": None}, 64, "cpu"))
        self.assertIsNone(ocr._row_image_tensor({}, 64, "cpu"))

    def test_validation_and_free_run_accept_mixed_rows(self):
        m = self.Model()
        m.eval = lambda: None
        m.train = lambda: None
        seen = []
        with mock.patch.object(ocr, "compute_task_loss", lambda *a, **k: (0, 1.0)), \
                mock.patch.object(ocr, "_row_image_tensor", lambda row, size, dev: None if row.get("image") is None else torch.zeros(1)):
            mixed = rows("trivia_qa", 2) + [{"input": "q", "target": "a", "source": "docvqa", "aux": "", "image": object()}]
            self.assertEqual(ocr.validate(m, None, None, "cpu", mixed, {}, 3, 64), 1.0)


class TestSplitByDocument(unittest.TestCase):
    """Logic audit of 2026-10-24: a row-level split put the questions of one page on both sides of the validation split."""

    def rows(self, n_docs=40, per_doc=5):
        return [{"input": f"q{d}-{i}", "target": "a", "source": "docvqa", "aux": "a", "image": None, "doc": f"doc{d}"}
                for d in range(n_docs) for i in range(per_doc)]

    def test_no_document_is_on_both_sides(self):
        train, val = ocr.split_rows_by_document(self.rows(), 0.1, seed=3)
        self.assertEqual(len(train) + len(val), 200)
        self.assertEqual({r["doc"] for r in train} & {r["doc"] for r in val}, set())
        self.assertGreaterEqual(len(val), 20)
        self.assertLessEqual(len(val), 25)                  # whole documents of 5 rows: at most one document over the target

    def test_deterministic_and_seed_dependent(self):
        a = ocr.split_rows_by_document(self.rows(), 0.1, seed=3)
        b = ocr.split_rows_by_document(self.rows(), 0.1, seed=3)
        c = ocr.split_rows_by_document(self.rows(), 0.1, seed=4)
        self.assertEqual([r["input"] for r in a[1]], [r["input"] for r in b[1]])
        self.assertNotEqual({r["doc"] for r in a[1]}, {r["doc"] for r in c[1]})

    def test_rows_without_a_document_id_fall_back_to_a_row_split(self):
        rows = [{**r, "doc": ""} for r in self.rows()]
        train, val = ocr.split_rows_by_document(rows, 0.1, seed=3)
        self.assertEqual((len(train), len(val)), (180, 20))

    def test_mkrow_keeps_the_document_id(self):
        row = ocr._mkrow("what is the total?", ["12", "twelve"], "docvqa", object(), doc=1234)
        self.assertEqual(row["doc"], "1234")
        self.assertEqual(row["aux"], "12|twelve")
        self.assertEqual(ocr._mkrow("q", ["a"], "docvqa", object())["doc"], "")


class TestRowCodec(unittest.TestCase):
    """Logic audit of 2026-10-24: a replayed asqa answer cut at 32 tokens would teach the decoder to end long answers after 30 tokens."""

    LONG = " ".join(f"word{i}" for i in range(150))

    def test_a_long_source_keeps_its_long_target_and_the_rest_are_cut_as_before(self):
        codec = ocr.RowCodec(32)
        short = codec.for_row({"source": "docvqa"}).encode_target(self.LONG, "cpu")
        long_ = codec.for_row({"source": "asqa"}).encode_target(self.LONG, "cpu")
        self.assertEqual(short.size(1), 32)                       # BOS + 30 tokens + EOS
        self.assertGreater(long_.size(1), 100)
        self.assertEqual(int(long_[0, -1]), ocr.EOS_ID)
        self.assertEqual(codec.encode_target(self.LONG, "cpu").size(1), 32)

    def test_the_length_term_uses_the_rows_own_cap(self):
        codec = ocr.RowCodec(32)
        self.assertEqual(codec.max_len, 32)
        self.assertEqual(codec.for_row({"source": "asqa"}).max_len, 256)

    def test_validation_asks_the_codec_for_each_rows_codec(self):
        src = open(os.path.join(ROOT, "ocr_to_text.py")).read()
        self.assertIn("codec.for_row(r) if hasattr(codec, \"for_row\") else codec", src)
        self.assertIn("codec.for_row(row), device,", src)


class TestWarmStartLearningRate(unittest.TestCase):
    def test_the_tuning_range_is_lower_when_warm_started(self):
        src = open(os.path.join(ROOT, "ocr_to_text.py")).read()
        self.assertIn("if INIT_PREFIX:\n        # Starting from trained text_to_text weights", src)
        self.assertIn('space["learning_rate"] = WARM_START_LR_RANGE', src)
        self.assertLess(ocr.WARM_START_LR_RANGE[1], ocr.HYPERPARAMS["search_space"]["learning_rate"][1])
        self.assertLess(ocr.WARM_START_LR_RANGE[0], ocr.WARM_START_LR_RANGE[1])


class TestWiring(unittest.TestCase):
    def setUp(self):
        self.src = open(os.path.join(ROOT, "ocr_to_text.py")).read()

    def test_the_replay_is_built_before_the_step_count_is_computed_and_renewed_each_epoch(self):
        self.assertLess(self.src.index("replay_pools = build_replay_pools("), self.src.index("usable_rows = len(train_rows)"))
        self.assertIn("train_rows = base_train_rows + replay_rows_for_epoch(replay_pools, replay_total, epoch)", self.src)

    def test_no_loader_deletes_a_file_over_an_arbitrary_error(self):
        self.assertEqual(self.src.count("os.remove("), 6)       # two corrupt-only deletions, the prune after a successful save, a temp file, the checkpoint preflight's own file, and (Round 6) the extended data build's own DONE.json marker: a data file, never a weight
        self.assertIn("if not _looks_corrupt(e):\n                raise", self.src)

    def test_the_launcher_reports_the_scripts_exit_status(self):
        sh = open(os.path.join(ROOT, "ocr_to_text.sh")).read()
        self.assertTrue(sh.rstrip().endswith("exit $EXIT_CODE"))
        self.assertNotIn("hf_", sh.split("HF_TOKEN=")[0])


if __name__ == "__main__":
    unittest.main()
