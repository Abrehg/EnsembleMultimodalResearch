"""
Tests for the stage-2 mix of stage-1 QA rows in text_to_text.py (CHANGELOG_text_to_text.md, Round 26): T2T_STAGE2_REPLAY and
T2T_STAGE2_REPLAY_SOURCES (default off). The helpers are pure functions on lists of rows; train_stage itself is covered by
`tools/mock_runs.py stage2-replay`. Everything runs in temporary folders; the real progress files and weights are compared before and after.
    <environment with torch> test_t2t_round26.py -v
"""
import os
import sys
import tempfile
import unittest
from collections import Counter
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))
_TMP = tempfile.mkdtemp(prefix="t2t_r26_")
os.environ.setdefault("T2T_SCRATCH_DIR", os.path.join(_TMP, "scratch") + os.sep)
for k in ("T2T_STAGE2_REPLAY", "T2T_STAGE2_REPLAY_SOURCES", "T2T_RUN_TAG", "T2T_STAGE1_TAG", "T2T_STAGE2_TAG", "T2T_STAGE2_INIT_PREFIX"):
    os.environ.pop(k, None)

import text_to_text as t2t  # noqa: E402


def _real_state():
    real_w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(real_w)) if os.path.isdir(real_w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith("text_to_text_progress")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real progress files or weights"


def rows(source, n, prefix="q"):
    return [{"input": f"{prefix} {source} question {i}", "target": f"a{i}", "source": source, "aux": ""} for i in range(n)]


class TestParse(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(t2t.STAGE2_REPLAY)
        for raw in (None, "", "  ", "0", "0.0"):
            self.assertIsNone(t2t.parse_stage2_replay(raw, None), raw)

    def test_on_with_the_qa_sources_by_default(self):
        self.assertEqual(t2t.parse_stage2_replay("0.1", None), {"fraction": 0.1, "sources": ["trivia_qa", "nq_open"]})
        self.assertEqual(t2t.parse_stage2_replay("1", ""), {"fraction": 1.0, "sources": ["trivia_qa", "nq_open"]})

    def test_sources_can_be_chosen(self):
        self.assertEqual(t2t.parse_stage2_replay("0.2", "nq_open"), {"fraction": 0.2, "sources": ["nq_open"]})
        self.assertEqual(t2t.parse_stage2_replay("0.2", " trivia_qa , logi_glue ")["sources"], ["trivia_qa", "logi_glue"])

    def test_bad_values_raise_instead_of_turning_the_mix_off(self):
        for raw in ("abc", "-0.1", "1.5", "nan"):
            with self.assertRaises(ValueError, msg=raw):
                t2t.parse_stage2_replay(raw, None)
        for srcs in ("asqa", "trivia_qa,trivia_qa", "trivia_qa,nonsense", ","):
            with self.assertRaises(ValueError, msg=srcs):
                t2t.parse_stage2_replay("0.1", srcs)


class TestCounts(unittest.TestCase):
    def test_split_evenly(self):
        self.assertEqual(t2t.split_evenly(7, 2), [4, 3])
        self.assertEqual(t2t.split_evenly(6, 3), [2, 2, 2])
        self.assertEqual(t2t.split_evenly(1, 2), [1, 0])
        self.assertEqual(sum(t2t.split_evenly(1001, 3)), 1001)

    def test_replay_row_count(self):
        self.assertEqual(t2t.replay_row_count(0.1, 28140), 2814)
        self.assertEqual(t2t.replay_row_count(0.001, 10), 1, "never zero when the mix is on")


class TestPoolsAndWindows(unittest.TestCase):
    def setUp(self):
        self.train = rows("trivia_qa", 50) + rows("nq_open", 30) + rows("asqa", 10)

    def test_pools_are_deterministic_and_restricted_to_the_sources(self):
        a = t2t.build_replay_pools(self.train, ["trivia_qa", "nq_open"], seed=7)
        b = t2t.build_replay_pools(self.train, ["trivia_qa", "nq_open"], seed=7)
        self.assertEqual(list(a), ["trivia_qa", "nq_open"])
        self.assertEqual([len(a[k]) for k in a], [50, 30])
        self.assertEqual(a, b)
        self.assertNotEqual([r["input"] for r in a["trivia_qa"]], [r["input"] for r in self.train if r["source"] == "trivia_qa"], "shuffled")
        self.assertTrue(all(r["source"] in ("trivia_qa", "nq_open") for k in a for r in a[k]))

    def test_a_source_without_rows_is_an_error(self):
        with self.assertRaises(RuntimeError):
            t2t.build_replay_pools(rows("asqa", 5), ["trivia_qa"], seed=1)

    def test_every_epoch_has_exactly_the_requested_number_with_an_even_split(self):
        pools = t2t.build_replay_pools(self.train, ["trivia_qa", "nq_open"], seed=7)
        for epoch in range(0, 12):
            got = t2t.replay_rows_for_epoch(pools, 9, epoch)
            self.assertEqual(len(got), 9)
            self.assertEqual(Counter(r["source"] for r in got), Counter({"trivia_qa": 5, "nq_open": 4}))

    def test_epochs_see_new_rows_and_the_same_epoch_is_reproducible(self):
        pools = t2t.build_replay_pools(self.train, ["trivia_qa", "nq_open"], seed=7)
        e0 = [r["input"] for r in t2t.replay_rows_for_epoch(pools, 10, 0)]
        e1 = [r["input"] for r in t2t.replay_rows_for_epoch(pools, 10, 1)]
        self.assertEqual(len(set(e0) & set(e1)), 0, "consecutive epochs use different rows while the pool is large enough")
        self.assertEqual(e1, [r["input"] for r in t2t.replay_rows_for_epoch(pools, 10, 1)], "a resumed run rebuilds the same epoch")

    def test_the_window_wraps_round_a_small_pool(self):
        pools = t2t.build_replay_pools(rows("trivia_qa", 4), ["trivia_qa"], seed=3)
        got = [[r["input"] for r in t2t.replay_rows_for_epoch(pools, 3, e)] for e in range(4)]
        self.assertTrue(all(len(g) == 3 for g in got))
        self.assertEqual(sum(Counter(x for g in got for x in g).values()), 12)
        self.assertEqual(set(x for g in got for x in g), {r["input"] for r in rows("trivia_qa", 4)})

    def test_one_epoch_never_repeats_a_row_when_the_pool_is_large_enough(self):
        pools = t2t.build_replay_pools(self.train, ["trivia_qa", "nq_open"], seed=7)
        got = [r["input"] for r in t2t.replay_rows_for_epoch(pools, 20, 3)]
        self.assertEqual(len(got), len(set(got)))


class TestReplayValidation(unittest.TestCase):
    def setUp(self):
        self.train = rows("trivia_qa", 20) + rows("nq_open", 20) + rows("asqa", 5)
        # validation: the first 8 of each QA source also occur in training (case and spacing differ), the rest are new
        dup = [{"input": f"  Q  {r['source']} QUESTION {i}  ", "target": "x", "source": r["source"], "aux": ""}
               for r in self.train[:0] for i in range(0)]
        self.val = []
        for src in ("trivia_qa", "nq_open"):
            self.val += [{"input": f"  Q {src.upper()}   question {i}", "target": "x", "source": src, "aux": ""} for i in range(8)]
            self.val += rows(src, 12, prefix="new")
        self.val += rows("asqa", 4, prefix="new")

    def test_only_clean_rows_of_the_replay_sources_with_an_even_split(self):
        got, avail = t2t.replay_val_rows(self.train, self.val, ["trivia_qa", "nq_open"], 6, seed=5)
        self.assertEqual(len(got), 6)
        self.assertEqual(Counter(r["source"] for r in got), Counter({"trivia_qa": 3, "nq_open": 3}))
        self.assertTrue(all(r["input"].startswith("new ") for r in got), "duplicates of training questions must be filtered out")
        self.assertEqual(avail, {"trivia_qa": 12, "nq_open": 12})

    def test_fewer_available_than_asked_is_not_an_error_but_none_at_all_is_visible(self):
        got, avail = t2t.replay_val_rows(self.train, self.val[:8], ["trivia_qa"], 5, seed=5)
        self.assertEqual((got, avail), ([], {"trivia_qa": 0}))

    def test_deterministic(self):
        a, _ = t2t.replay_val_rows(self.train, self.val, ["trivia_qa", "nq_open"], 6, seed=5)
        b, _ = t2t.replay_val_rows(self.train, self.val, ["trivia_qa", "nq_open"], 6, seed=5)
        self.assertEqual(a, b)


class TestStage2InitPrefix(unittest.TestCase):
    """T2T_STAGE2_INIT_PREFIX: a branch of stage 2 that starts from another stage-2 run (the extension of the final stage 2)."""

    def run_stage2(self, init_prefix, weights_present):
        calls, printed = [], []
        wdir = tempfile.mkdtemp(prefix="w26_", dir=_TMP)
        if weights_present:
            open(os.path.join(wdir, "t2t_stage2_long_p1_expert_registry_best_epoch_0003_complete_valLoss3.1468.pt"), "wb").close()

        class A:
            wandb_key = "_"
        with mock.patch.object(t2t, "WEIGHTS_DIR", wdir), mock.patch.object(t2t, "STAGE2_INIT_PREFIX", init_prefix), \
                mock.patch.object(t2t, "load_progress", lambda: {"completed": ["tune", "screen", "train_stage1"]}), \
                mock.patch.object(t2t, "apply_stage0_winner", lambda *a, **k: None), \
                mock.patch.object(t2t, "train_stage", lambda *a, **k: calls.append(k)), \
                mock.patch.object(t2t, "mark_stage_done", lambda n: None), \
                mock.patch.object(t2t, "init_wandb", lambda *a, **k: None), mock.patch.object(t2t, "finish_wandb", lambda *a, **k: None), \
                mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(str(x) for x in a))):
            t2t.run_stages(A, "cpu")
        return calls, printed

    def test_off_by_default_and_stage_2_starts_from_stage_1_as_before(self):
        self.assertIsNone(t2t.STAGE2_INIT_PREFIX)
        calls, printed = self.run_stage2(None, weights_present=False)
        self.assertEqual(calls[0]["warm_start_prefix"], t2t.STAGE1_PREFIX)
        self.assertTrue(any("the stage-1 weights" in line for line in printed))

    def test_the_prefix_becomes_the_warm_start_of_stage_2_only(self):
        calls, printed = self.run_stage2("t2t_stage2_long_p1", weights_present=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["warm_start_prefix"], "t2t_stage2_long_p1")
        self.assertEqual(calls[0]["checkpoint_prefix"], t2t.STAGE2_PREFIX, "the branch writes its own weights, never the ones it starts from")
        self.assertTrue(any("T2T_STAGE2_INIT_PREFIX" in line for line in printed))

    def test_a_missing_file_stops_the_run_before_training(self):
        with self.assertRaises(RuntimeError) as cm:
            self.run_stage2("t2t_stage2_long_p1", weights_present=False)
        self.assertIn("T2T_STAGE2_INIT_PREFIX", str(cm.exception))
        self.assertIn("t2t_stage2_long_p1_expert_registry", str(cm.exception))


class TestTrainStageWiring(unittest.TestCase):
    def test_stage_2_receives_the_setting_and_stage_1_does_not(self):
        src = open(os.path.join(ROOT, "training_scripts", "text_to_text.py")).read()
        self.assertIn("rank=rank, world_size=world_size, replay=STAGE2_REPLAY)", src)
        self.assertEqual(src.count("replay=STAGE2_REPLAY"), 1, "only the stage-2 call passes it")
        self.assertIn("def train_stage(device, stage_sources, epochs_key, checkpoint_prefix,\n                warm_start_prefix=None, rank=0, world_size=1, replay=None):", src)

    def test_the_mix_is_built_after_clean_validation_so_that_mode_applies_to_the_stage_rows_only(self):
        src = open(os.path.join(ROOT, "training_scripts", "text_to_text.py")).read()
        self.assertLess(src.index("val_rows = clean_val_rows(train_rows, val_rows)"), src.index("replay_pools = build_replay_pools("))


if __name__ == "__main__":
    unittest.main()
