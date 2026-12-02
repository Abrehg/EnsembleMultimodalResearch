"""
Tests for the stage-1 extension features of text_to_text.py (CHANGELOG_text_to_text.md, Round 24):
  T2T_VAL_MODE=clean (validation that memorization cannot win), the early stopper and its cross-rank decision (dist_utils.broadcast_flag),
  T2T_STAGE1_TAG / T2T_STAGE1_INIT_PREFIX (a branch of stage 1 that starts from other weights), the precedence of T2T_OVERRIDES over the
  stage-0 winner, T2T_STATE_DIR / T2T_WEIGHTS_DIR, save_checkpoint's extra_state.
Everything runs in temporary folders; the real progress files and weights are compared before and after.
    ~/t2tenv/bin/python test_t2t_round24.py -v
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))
_TMP = tempfile.mkdtemp(prefix="t2t_r24_")
os.environ.setdefault("T2T_SCRATCH_DIR", os.path.join(_TMP, "scratch") + os.sep)
for k in ("T2T_VAL_MODE", "T2T_EARLY_STOP_PATIENCE", "T2T_STAGE1_TAG", "T2T_STAGE1_INIT_PREFIX", "T2T_STAGE2_TAG", "T2T_RUN_TAG"):
    os.environ.pop(k, None)

import text_to_text as t2t  # noqa: E402
import dist_utils  # noqa: E402


def _real_state():
    real_w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(real_w)) if os.path.isdir(real_w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith("text_to_text_progress")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real progress files or weights"


def run_child(code, env_extra, state_dir):
    env = {k: v for k, v in os.environ.items() if not k.startswith("T2T_")}
    env.update({"T2T_SCRATCH_DIR": os.path.join(state_dir, "scratch") + os.sep, "T2T_STATE_DIR": state_dir,
                "T2T_WEIGHTS_DIR": os.path.join(state_dir, "weights"), **env_extra})
    paths = [ROOT] + [os.path.join(ROOT, "models", s) for s in ("", "Encoders", "Experts")]
    paths.append(os.path.join(ROOT, "training_scripts"))
    prog = f"import sys, json\nsys.path[:0] = {paths!r}\nimport text_to_text as t2t\n" + textwrap.dedent(code)
    proc = subprocess.run([sys.executable, "-I", "-c", prog], env=env, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        raise AssertionError(f"child failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class TestCleanValidation(unittest.TestCase):
    def test_parse_val_mode(self):
        self.assertEqual(t2t.parse_val_mode(None), "mixed")
        self.assertEqual(t2t.parse_val_mode(" Clean "), "clean")
        with self.assertRaises(ValueError):
            t2t.parse_val_mode("both")
        self.assertEqual(t2t.VAL_MODE, "mixed")                      # the default is unchanged

    def test_clean_rows_exclude_repeated_questions_per_source(self):
        train = [{"source": "trivia_qa", "input": "Who wrote Hamlet?"}, {"source": "nq_open", "input": "when was it"}]
        val = [{"source": "trivia_qa", "input": "  who WROTE   hamlet? "},        # same question, other spacing and case: seen
               {"source": "trivia_qa", "input": "Who wrote Macbeth?"},            # new: clean
               {"source": "nq_open", "input": "Who wrote Hamlet?"},               # same text but another source: clean
               {"source": "nq_open", "input": "when was it"}]                      # seen
        clean = t2t.clean_val_rows(train, val)
        self.assertEqual([r["input"] for r in clean], ["Who wrote Macbeth?", "Who wrote Hamlet?"])
        self.assertEqual(t2t.clean_val_rows([], val), val)
        self.assertEqual(t2t.clean_val_rows(train, []), [])

    def test_it_agrees_with_eval_clean_val(self):
        import eval_clean_val as E
        train = [{"source": "a", "input": "One  Two"}, {"source": "b", "input": "x"}]
        val = [{"source": "a", "input": "one two"}, {"source": "a", "input": "three"}, {"source": "b", "input": "y"}, {"source": "b", "input": "X"}]
        split = E.split_clean_seen(train, val)
        theirs = [r for s in sorted(split) for r in split[s][0]]
        ours = sorted(t2t.clean_val_rows(train, val), key=lambda r: (r["source"], r["input"]))
        self.assertEqual(sorted((r["source"], r["input"]) for r in theirs), [(r["source"], r["input"]) for r in ours])


class TestEarlyStopper(unittest.TestCase):
    def test_off_by_default_and_never_stops(self):
        s = t2t.EarlyStopper()
        self.assertFalse(s.enabled)
        for v in (3.0, 3.5, 4.0, 5.0):
            s.note(v)
            self.assertFalse(s.end_epoch())

    def test_stops_after_patience_epochs_without_improvement(self):
        s = t2t.EarlyStopper(patience=2, min_delta=0.0, best=2.0)
        s.note(1.9)
        self.assertFalse(s.end_epoch())            # improved
        s.note(1.95)
        self.assertFalse(s.end_epoch())            # first bad epoch
        s.note(2.0)
        self.assertTrue(s.end_epoch())             # second bad epoch -> stop
        self.assertEqual(s.bad_epochs, 2)
        self.assertEqual(s.best, 1.9)

    def test_an_improvement_resets_the_count(self):
        s = t2t.EarlyStopper(patience=3, best=2.0)
        for v in (2.1, 2.2):
            s.note(v)
            s.end_epoch()
        self.assertEqual(s.bad_epochs, 2)
        s.note(1.5)
        self.assertFalse(s.end_epoch())
        self.assertEqual(s.bad_epochs, 0)

    def test_a_mid_epoch_improvement_counts_for_that_epoch(self):
        s = t2t.EarlyStopper(patience=1, best=2.0)
        s.note(1.7)                                  # a mid-epoch evaluation
        s.note(2.4)                                  # the end-of-epoch evaluation is worse than that, but the epoch did improve
        self.assertFalse(s.end_epoch())

    def test_min_delta(self):
        s = t2t.EarlyStopper(patience=1, min_delta=0.01, best=2.0)
        s.note(1.995)                                # better, but by less than min_delta: not progress
        self.assertTrue(s.end_epoch())
        self.assertEqual(s.best, 1.995)              # kept as the reference

    def test_state_round_trip_and_resume_decision(self):
        s = t2t.EarlyStopper(patience=2, best=2.0)
        for v in (2.1, 2.2):
            s.note(v)
            s.end_epoch()
        saved = s.state()
        r = t2t.EarlyStopper(2, 0.0, best=saved["best"], bad_epochs=saved["bad_epochs"], improved=saved["improved"])
        self.assertTrue(r.should_stop())


def _worker(rank, world, port, results):
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)})
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world)
    out = []
    for decided in (False, True):
        # rank 0 decides, the others pass a deliberately wrong value that must be ignored
        out.append(dist_utils.broadcast_flag(decided if rank == 0 else (not decided), True, "cpu"))
    results[rank] = out
    torch.distributed.destroy_process_group()


class TestBroadcastFlag(unittest.TestCase):
    def test_without_a_process_group(self):
        self.assertTrue(dist_utils.broadcast_flag(True, False, "cpu"))
        self.assertFalse(dist_utils.broadcast_flag(0, False, "cpu"))

    def test_rank_zero_decides_for_everyone(self):
        import socket
        import torch.multiprocessing as mp
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        manager = mp.Manager()
        results = manager.dict()
        mp.spawn(_worker, args=(2, port, results), nprocs=2, join=True)
        self.assertEqual(dict(results), {0: [False, True], 1: [False, True]})


class TestOverridePrecedence(unittest.TestCase):
    def test_user_overrides_win_over_the_stage0_winner(self):
        saved = dict(t2t._HP_OVERRIDES)
        target = copy.deepcopy(t2t.HYPERPARAMS)
        try:
            t2t._HP_OVERRIDES.clear()
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "stage0_winner.json")
                with open(path, "w") as f:
                    json.dump({"candidate": "c", "score": 0.5, "config_env": {},
                               "overrides": {"hp.learning_rate": 0.00025, "hp.warmup_steps": 100, "reward.entropy_coef": 0.02}}, f)
                env = {"T2T_OVERRIDES": json.dumps({"hp.learning_rate": 8e-5, "epochs_stage1": 12, "reward.entropy_coef": 0.05})}
                t2t.apply_stage0_winner(path, env=env, target=target)
                self.assertEqual(t2t._HP_OVERRIDES["learning_rate"], 8e-5)          # the user's value, not the winner's 0.00025
                self.assertEqual(t2t._HP_OVERRIDES["warmup_steps"], 100)             # the winner's value where the user said nothing
                self.assertEqual(target["reward"]["entropy_coef"], 0.05)
                # without a user override the winner applies as before
                t2t._HP_OVERRIDES.clear()
                t2t.apply_stage0_winner(path, env={}, target=copy.deepcopy(t2t.HYPERPARAMS))
                self.assertEqual(t2t._HP_OVERRIDES["learning_rate"], 0.00025)
        finally:
            t2t._HP_OVERRIDES.clear()
            t2t._HP_OVERRIDES.update(saved)


class TestStageTagsAndInit(unittest.TestCase):
    def setUp(self):
        self.state = tempfile.mkdtemp(prefix="state_", dir=_TMP)

    def write(self, name, completed):
        with open(os.path.join(self.state, name), "w") as f:
            json.dump({"completed": completed}, f)

    def test_defaults_are_unchanged(self):
        out = run_child("""
            print(json.dumps([t2t.STAGE1_PREFIX, t2t.STAGE2_PREFIX, t2t.PROGRESS_PATH.split('/')[-1], t2t.STAGE1_INIT_PREFIX,
                              t2t.WEIGHTS_DIR.split('/')[-1], t2t.VAL_MODE, t2t.EARLY_STOP_PATIENCE]))
        """, {}, self.state)
        self.assertEqual(out, ["t2t_stage1", "t2t_stage2", "text_to_text_progress.json", None, "weights", "mixed", 0])

    def test_names_with_a_stage1_branch_and_a_stage2_branch(self):
        out = run_child("""
            print(json.dumps([t2t.STAGE1_PREFIX, t2t.STAGE2_PREFIX, t2t.PROGRESS_PATH.split('/')[-1], t2t.STAGE1_INIT_PREFIX,
                              t2t.S1_PROGRESS_PATH.split('/')[-1], t2t.WEIGHTS_DIR, t2t.STUDY_DIR]))
        """, {"T2T_RUN_TAG": "long", "T2T_STAGE1_TAG": "x", "T2T_STAGE2_TAG": "l4", "T2T_STAGE1_INIT_PREFIX": "t2t_stage1_long"}, self.state)
        self.assertEqual(out[:5], ["t2t_stage1_long_x", "t2t_stage2_long_x_l4", "text_to_text_progress_long_x_l4.json", "t2t_stage1_long",
                                   "text_to_text_progress_long_x.json"])
        self.assertEqual(out[5], os.path.join(self.state, "weights"))
        self.assertTrue(out[6].startswith(self.state))

    def test_progress_seeding_chain(self):
        self.write("text_to_text_progress.json", ["tune", "screen", "train_stage1", "train_stage2"])
        self.write("text_to_text_progress_long.json", ["tune", "screen", "train_stage1"])
        code = "print(json.dumps(t2t.load_progress()['completed']))"
        # a stage-1 branch of the run starts from the run's tune / screen marks only
        self.assertEqual(run_child(code, {"T2T_RUN_TAG": "long", "T2T_STAGE1_TAG": "x"}, self.state), ["tune", "screen"])
        # a stage-2 branch of that stage-1 branch needs the branch's own stage 1: until it exists, only the base marks carry over
        self.assertEqual(run_child(code, {"T2T_RUN_TAG": "long", "T2T_STAGE1_TAG": "x", "T2T_STAGE2_TAG": "l4"}, self.state), ["tune", "screen"])
        self.write("text_to_text_progress_long_x.json", ["tune", "screen", "train_stage1"])
        self.assertEqual(run_child(code, {"T2T_RUN_TAG": "long", "T2T_STAGE1_TAG": "x", "T2T_STAGE2_TAG": "l4"}, self.state),
                         ["tune", "screen", "train_stage1"])
        # without a stage-1 tag the earlier behaviour holds
        self.assertEqual(run_child(code, {"T2T_RUN_TAG": "long", "T2T_STAGE2_TAG": "l4"}, self.state), ["tune", "screen", "train_stage1"])

    def run_stage1(self, init_prefix, weights_present):
        calls = []
        wdir = tempfile.mkdtemp(prefix="w_", dir=_TMP)
        if weights_present:
            open(os.path.join(wdir, "t2t_stage1_long_expert_registry_best_epoch_0019_complete_valLoss2.1586.pt"), "wb").close()

        class A:
            wandb_key = "_"
        with mock.patch.object(t2t, "WEIGHTS_DIR", wdir), mock.patch.object(t2t, "STAGE1_INIT_PREFIX", init_prefix), \
                mock.patch.object(t2t, "load_progress", lambda: {"completed": ["tune", "screen"]}), \
                mock.patch.object(t2t, "apply_stage0_winner", lambda *a, **k: None), \
                mock.patch.object(t2t, "train_stage", lambda *a, **k: calls.append(k)), \
                mock.patch.object(t2t, "mark_stage_done", lambda n: None), \
                mock.patch.object(t2t, "init_wandb", lambda *a, **k: None), mock.patch.object(t2t, "finish_wandb", lambda *a, **k: None):
            t2t.run_stages(A, "cpu")
        return calls

    def test_stage1_warm_start_prefix(self):
        calls = self.run_stage1("t2t_stage1_long", weights_present=True)
        self.assertEqual(calls[0]["warm_start_prefix"], "t2t_stage1_long")
        calls = self.run_stage1(None, weights_present=False)
        self.assertIsNone(calls[0]["warm_start_prefix"])                       # no stage-0 weights in the empty folder

    def test_a_missing_init_prefix_stops_the_run_before_training(self):
        with self.assertRaises(RuntimeError) as cm:
            self.run_stage1("t2t_stage1_long", weights_present=False)
        self.assertIn("t2t_stage1_long_expert_registry", str(cm.exception))


class StubModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = nn.Linear(2, 2)

    def store_weights(self, path, filename):
        torch.save(self.state_dict(), os.path.join(path, filename))


class StubRegistry(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = StubModule()

    def get_expert(self, name):
        return self.t

    def store_weights(self, path, filename, extra=None):
        torch.save({"state_dict": self.state_dict(), "extra": extra}, os.path.join(path, filename))


class TestSaveCheckpointExtraState(unittest.TestCase):
    def test_extra_state_is_stored_with_the_training_state(self):
        model = nn.Module()
        model.combine, model.router, model.expert_registry = StubModule(), StubModule(), StubRegistry()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        wdir = tempfile.mkdtemp(prefix="w_", dir=_TMP)
        with mock.patch.object(t2t, "WEIGHTS_DIR", wdir):
            t2t.save_checkpoint(model, opt, 3, 100, 50, 2.5, val_loss=2.4, epoch_complete=True, checkpoint_prefix="t2t_x",
                                extra_state={"early_stop": {"best": 2.4, "bad_epochs": 1, "improved": False}})
            t2t.save_checkpoint(model, opt, 4, 100, 60, 2.4, val_loss=2.5, epoch_complete=True, checkpoint_prefix="t2t_y")
            files = os.listdir(wdir)
        latest = [f for f in files if f.startswith("t2t_x_expert_registry_latest")][0]
        extra = torch.load(os.path.join(wdir, latest), weights_only=False)["extra"]
        self.assertEqual(extra["early_stop"], {"best": 2.4, "bad_epochs": 1, "improved": False})
        self.assertEqual(extra["epoch"], 3)
        plain = [f for f in files if f.startswith("t2t_y_expert_registry_latest")][0]
        self.assertNotIn("early_stop", torch.load(os.path.join(wdir, plain), weights_only=False)["extra"])
        self.assertTrue([f for f in files if f.startswith("t2t_x_expert_registry_best")])        # 2.4 <= 2.5: 'best' written
        self.assertFalse([f for f in files if f.startswith("t2t_y_expert_registry_best")])       # 2.5 > 2.4: not a new best


if __name__ == "__main__":
    unittest.main()
