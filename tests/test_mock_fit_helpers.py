"""
Tests for the pure helpers of the fit mock runs in tools/mock_runs.py (CHANGELOG_text_to_text.md, Round 35): parsing the per-epoch lines of the OCR and
reasoning stages, and the verdict of check_fit; and the helpers and the wiring of the stage-options scenario. The scenarios
themselves run the real stages (python tools/mock_runs.py fit | stage-options).
    ~/t2tenv/bin/python test_mock_fit_helpers.py -v
"""
import inspect
import json
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import random
import sys
import tempfile
import unittest
import unittest.mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mock_runs as M  # noqa: E402

OCR_LOG = """noise
[epoch 0] val_loss=5.9296 (best=5.9296) reward=0.000
[epoch 1] val_loss=3.5000 (best=3.5000) reward=0.100
[epoch 2] val_loss=1.2000 (best=1.2000) reward=0.500
"""
REASONING_LOG = """[epoch 0] val_loss=4.0000 (best=4.0000) rewards={'logi_glue': 0.0, 'gsm8k': 0.25}
[epoch 1] val_loss=2.0000 (best=2.0000) rewards={'logi_glue': 0.5, 'gsm8k': 0.75, 'truthfulqa': 1.0}
[epoch 2] val_loss=1.0000 (best=1.0000) rewards={'logi_glue': 1.0, 'gsm8k': 1.0}
"""


class FakeReport:
    def __init__(self):
        self.rows = []

    def check(self, sc, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))
        return bool(ok)


class TestEpochSeries(unittest.TestCase):
    def test_ocr_format(self):
        self.assertEqual(M.epoch_series(OCR_LOG), [(0, 5.9296, 0.0), (1, 3.5, 0.1), (2, 1.2, 0.5)])

    def test_reasoning_format_averages_the_source_rewards(self):
        s = M.epoch_series(REASONING_LOG)
        self.assertEqual([e[0] for e in s], [0, 1, 2])
        self.assertAlmostEqual(s[0][2], 0.125)
        self.assertAlmostEqual(s[1][2], 0.75)
        self.assertAlmostEqual(s[2][2], 1.0)

    def test_nan_and_garbage(self):
        s = M.epoch_series("[epoch 0] val_loss=nan (best=inf) reward=0.000\nnot an epoch line\n")
        self.assertEqual(len(s), 1)
        self.assertTrue(s[0][1] != s[0][1])                                   # nan


class TestCheckFit(unittest.TestCase):
    def run_check(self, log, **kw):
        r = FakeReport()
        series = M.check_fit(r, "sc", "stage", log, **kw)
        return r, series

    def test_a_fitting_stage_passes_every_check(self):
        r, series = self.run_check(OCR_LOG)
        self.assertEqual(len(series), 3)
        self.assertTrue(all(ok for _, ok, _ in r.rows), r.rows)

    def test_a_loss_that_does_not_fall_fails(self):
        log = "[epoch 0] val_loss=5.0 (best=5.0) reward=0.0\n[epoch 1] val_loss=4.9 (best=4.9) reward=0.0\n[epoch 2] val_loss=4.8 (best=4.8) reward=0.0\n"
        r, _ = self.run_check(log)
        failed = [n for n, ok, _ in r.rows if not ok]
        self.assertTrue(any("falls to at most" in n for n in failed), failed)
        self.assertTrue(any("reward on those rows rises" in n for n in failed), failed)

    def test_a_reward_that_stays_at_zero_fails_even_when_the_loss_falls(self):
        log = "[epoch 0] val_loss=5.0 (best=5.0) reward=0.0\n[epoch 1] val_loss=2.0 (best=2.0) reward=0.0\n[epoch 2] val_loss=1.0 (best=1.0) reward=0.0\n"
        r, _ = self.run_check(log)
        failed = [n for n, ok, _ in r.rows if not ok]
        self.assertEqual(len(failed), 1, failed)
        self.assertIn("reward on those rows rises", failed[0])

    def test_nan_fails_the_finite_check(self):
        log = "[epoch 0] val_loss=5.0 (best=5.0) reward=0.0\n[epoch 1] val_loss=nan (best=5.0) reward=0.0\n[epoch 2] val_loss=1.0 (best=1.0) reward=0.5\n"
        r, _ = self.run_check(log)
        self.assertTrue(any("stay finite" in n and not ok for n, ok, _ in r.rows))

    def test_too_few_epoch_lines_is_a_failed_check_and_returns_none(self):
        r, series = self.run_check("[epoch 0] val_loss=5.0 (best=5.0) reward=0.0\n")
        self.assertIsNone(series)
        self.assertFalse(r.rows[0][1])


class TestFitLearningRateOption(unittest.TestCase):
    """--fit-lr (Round 37): one option for the OCR stage and the reasoning phases; the default stays the old hard-coded 5e-4."""

    def test_default_and_use(self):
        src = open(os.path.join(ROOT, "tools/mock_runs.py"), encoding="utf-8").read()
        self.assertIn('p.add_argument("--fit-lr", type=float, default=5e-4', src)
        self.assertEqual(inspect.getsource(M.scenario_fit).count('"hp.learning_rate": args.fit_lr'), 2)       # the OCR stage and the reasoning phases
        self.assertEqual(inspect.getsource(M.scenario_options).count('"hp.learning_rate": args.fit_lr'), 2)   # the stage-options scenario (Round 38) uses it too
        self.assertNotIn('"hp.learning_rate": 5e-4', src)


class TestStageOptionsHelpers(unittest.TestCase):
    def test_the_wide_fixture_is_written_in_the_text_layer_with_one_flagged_source(self):
        import t2t_replay
        import text_escape
        d = tempfile.mkdtemp(prefix="mockwide_")
        meta, clean, flagged = M.make_wide_data(d, None, random.Random(7))
        self.assertEqual((clean, flagged), (["orca_math", "gsm8k"], ["xsum"]))
        data = os.path.join(d, "scratch", "text_to_text_data")
        self.assertEqual(sorted(os.listdir(data)), ["compiled_wide-full.csv", "compiled_wide-full.meta.json", "train_wide-full.csv", "val_wide-full.csv"])
        self.assertEqual(t2t_replay.meta_for(data, "wide-full")["text_escape"], text_escape.settings_record())
        rows = t2t_replay.read_rows(data, "wide-full", "train", ["orca_math"], None, meta=meta, per_source_cap=None)
        self.assertTrue(all("*" in r["target"] or "^" in r["input"] for r in rows))      # plain text again: the characters the layer escapes are back
        raw = t2t_replay.read_rows(data, "wide-full", "train", ["orca_math"], text_escape.settings_record(), meta=meta, per_source_cap=None)
        self.assertTrue(all("@s" in r["target"] for r in raw))                           # and the stored rows hold their escaped spelling
        self.assertGreater(len(rows[0]["target"].split()), 60)                           # a worked solution, not a short answer

    def test_link_weights_links_the_marker_only_when_asked(self):
        w, dest1, dest2 = (tempfile.mkdtemp(prefix="mocklink_") for _ in range(3))
        for name in ("pfx_expert_registry_best_epoch_0001_complete_valLoss1.0000.pt", "pfx_text_escape.json"):
            open(os.path.join(w, name), "w").close()
        M.link_weights(w, "pfx", dest1)
        M.link_weights(w, "pfx", dest2, marker=True)
        self.assertEqual(sorted(os.listdir(dest1)), ["pfx_expert_registry_best_epoch_0001_complete_valLoss1.0000.pt"])
        self.assertEqual(sorted(os.listdir(dest2)), ["pfx_expert_registry_best_epoch_0001_complete_valLoss1.0000.pt", "pfx_text_escape.json"])

    def test_the_options_arm_sets_exactly_the_variables_of_the_handed_commands_and_never_the_layer(self):
        src = inspect.getsource(M.scenario_options)
        for needle in ('"OCR2T_REPLAY": "0.5"', '"OCR2T_REPLAY_TAG": tag', '"OCR2T_REPLAY_SOURCES": "old,wide"', '"OCR2T_REPLAY_POOL": "20000"',
                       'oov["reward.koleo_coef"] = 1.0', '"R2T_TEXT_REPLAY": "0.25"', '"R2T_TEXT_REPLAY_TAG": tag',
                       '"reward.trajectory_decoder_coef": 0.5', '"decoder_lr_scale": 0.1', 'oenv["OCR2T_INIT_PREFIX"] = args.prefix', '"R2T_INIT_PREFIX": "ocr2t"'):
            self.assertTrue(needle in src, needle)
        self.assertTrue("TEXT_ESCAPE" not in src)                  # the character space must be adopted from the marker, not typed
        self.assertTrue("if opts:\n            oenv.update" in src and "if opts:\n            renv.update" in src)       # the options are set only in the options arm

    def test_the_replay_tag_option_defaults_to_the_old_value_and_is_the_only_place_a_dataset_tag_is_named(self):
        """Round 41: --replay-tag lets stage-options start from cc (wide-clean) as well as cf (wide-full); the default keeps the handed cf command unchanged."""
        src = open(os.path.join(ROOT, "tools/mock_runs.py"), encoding="utf-8").read()
        self.assertIn('p.add_argument("--replay-tag", default=None', src)               # None: only stage-options falls back to wide-full
        self.assertIn('tag = args.replay_tag or "wide-full"', src)
        body = inspect.getsource(M.scenario_options)
        self.assertIn("tag = args.replay_tag", body)
        self.assertEqual(body.count('"wide-full"'), 1)                      # the only tag typed inside the scenario is the fallback of tag = args.replay_tag or "wide-full"
        self.assertIn("make_wide_data(workdir, args.from_csv, rng, tag=tag)", body)
        self.assertIn('penv["T2T_RUN_TAG"] = tag', body)                    # the forgetting probe reads the same dataset's validation rows
        with open(os.path.join(ROOT, "tools/mock_runs.sh")) as f:
            sh = f.read()
        self.assertIn("--prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean", sh)
        self.assertIn("--replay-tag wide-clean", M.__doc__)

    def test_the_fixture_can_be_written_under_another_tag(self):
        import t2t_replay
        d = tempfile.mkdtemp(prefix="mockwide_")
        M.make_wide_data(d, None, random.Random(7), tag="wide-clean")
        data = os.path.join(d, "scratch", "text_to_text_data")
        self.assertEqual(sorted(os.listdir(data)), ["compiled_wide-clean.csv", "compiled_wide-clean.meta.json", "train_wide-clean.csv", "val_wide-clean.csv"])
        self.assertTrue(t2t_replay.meta_for(data, "wide-clean")["wide_sources"])

    def test_the_ocr_reasoning_and_fit_scenarios_start_from_a_wide_stage_2_in_its_character_space(self):
        """Round 42: from cc the dedicated scenarios link its escape marker, adopt the layer, replay the wide dataset when asked, and number their logs."""
        for fn in (M.scenario_ocr, M.scenario_reasoning, M.scenario_fit):
            src = inspect.getsource(fn)
            self.assertIn("start_weights(args, workdir, env, report, sc)", src, fn.__name__)               # the marker is linked (prepare_weights(..., marker=True))
            self.assertNotIn("prepare_weights(args, workdir, env, report, sc)", src, fn.__name__)
            self.assertIn("next_log(", src, fn.__name__)                                                 # a log is never overwritten by a resumed run
            self.assertIn("all_logs(", src, fn.__name__)
            self.assertIn("text layer: {layer}", src, fn.__name__)                                       # and the adoption of the layer is checked
        self.assertIn('"OCR2T_REPLAY_TAG": args.replay_tag, "OCR2T_REPLAY_SOURCES": "old,wide", "OCR2T_REPLAY_POOL": "20000"', inspect.getsource(M.scenario_ocr))
        self.assertIn('"R2T_TEXT_REPLAY": "0.25", "R2T_TEXT_REPLAY_TAG": args.replay_tag', inspect.getsource(M.scenario_reasoning))
        self.assertNotIn("replay_tag", inspect.getsource(M.scenario_fit))                                # fit measures the fit of the pages, it replays no text
        self.assertIn("layer=layer", inspect.getsource(M.scenario_fit))                                  # but its forgetting probe writes the raw rows in the weights' layer
        probe = M.FORGET_PROBE.format(here="/x")
        compile(probe, "probe", "exec")
        self.assertIn("MOCK_TEXT_LAYER", probe)
        self.assertIn("text_escape.escape(r[\"input\"], digits=digits)", probe)

    def test_the_log_stems_of_one_scenario_cannot_collide(self):
        """all_logs(stem) globs `<stem>_*.log`: ocr-reasoning's OCR logs and its reasoning logs must not share a stem."""
        with tempfile.TemporaryDirectory() as d:
            for name in ("ocr-reasoning_ocr_1.log", "ocr-reasoning_trm_text_1.log", "ocr-reasoning_trm_text_2.log"):
                with open(os.path.join(d, name), "w") as f:
                    f.write(name + "\n")
            self.assertEqual(M.all_logs(d, "ocr-reasoning_ocr"), "ocr-reasoning_ocr_1.log\n")
            self.assertEqual(M.all_logs(d, "ocr-reasoning_trm_text"), "ocr-reasoning_trm_text_1.log\nocr-reasoning_trm_text_2.log\n")

    def test_the_scenarios_are_registered_and_documented(self):
        self.assertIn("stage-options", M.SCENARIOS)
        self.assertIn("python tools/mock_runs.py stage-options", M.__doc__)
        with open(os.path.join(ROOT, "tools/mock_runs.sh")) as f:
            sh = f.read()
        self.assertIn("stage-options", sh)

class TestResumableWorkFolder(unittest.TestCase):
    """Round 42: --workdir keeps the mock's work folder so a job killed by its time limit, resubmitted with the same command, continues."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_new_or_empty_folder_is_accepted_and_marked_and_a_marked_one_is_resumed(self):
        new = os.path.join(self.root, "a", "b")
        path, resumed = M.prepare_workdir(new)
        self.assertEqual((path, resumed), (new, False))
        self.assertTrue(os.path.isfile(os.path.join(new, M.WORKDIR_MARKER)))
        open(os.path.join(new, "something.log"), "w").close()
        self.assertEqual(M.prepare_workdir(new), (new, True))                                       # now it holds work: still accepted, because it is ours
        empty = os.path.join(self.root, "empty")
        os.makedirs(empty)
        self.assertEqual(M.prepare_workdir(empty), (empty, False))

    def test_a_folder_that_is_not_ours_is_refused(self):
        other = os.path.join(self.root, "weights")
        os.makedirs(other)
        open(os.path.join(other, "t2t_stage2_wide-clean_cc_combine_best.pt"), "w").close()
        with self.assertRaises(ValueError) as ctx:
            M.prepare_workdir(other)
        self.assertIn("not empty", str(ctx.exception))
        self.assertEqual(os.listdir(other), ["t2t_stage2_wide-clean_cc_combine_best.pt"])           # nothing was written into it

    def test_the_project_folder_and_its_parents_are_refused(self):
        for path in (ROOT, os.path.dirname(ROOT)):
            with self.assertRaises(ValueError):
                M.prepare_workdir(path)

    def test_a_log_is_never_overwritten_and_all_of_them_are_read_in_order(self):
        for n in (1, 2, 10):
            with open(os.path.join(self.root, f"stage-options_control_ocr_{n}.log"), "w") as f:
                f.write(f"run {n}\n")
        with open(os.path.join(self.root, "stage-options_control_ocr_final.log"), "w") as f:
            f.write("not a numbered log\n")
        self.assertEqual(os.path.basename(M.next_log(self.root, "stage-options_control_ocr")), "stage-options_control_ocr_3.log")
        self.assertEqual(M.all_logs(self.root, "stage-options_control_ocr"), "run 1\nrun 2\nrun 10\n")                   # 10 after 2: numeric, not alphabetical
        self.assertEqual(M.all_logs(self.root, "stage-options_options_ocr"), "")
        self.assertEqual(os.path.basename(M.next_log(self.root, "stage-options_options_ocr")), "stage-options_options_ocr_1.log")

    def test_the_option_is_off_by_default_and_a_kept_folder_is_never_deleted(self):
        src = open(os.path.join(ROOT, "tools/mock_runs.py"), encoding="utf-8").read()
        self.assertIn('p.add_argument("--workdir", default=None', src)
        self.assertIn("if args.keep or args.workdir:", src)
        self.assertIn("os.makedirs(workdir, exist_ok=bool(args.workdir))", src)
        self.assertIn("--workdir", M.__doc__ + open(os.path.join(ROOT, "tools/mock_runs.sh")).read())


class TestStartWeightsAreFoundInScratch(unittest.TestCase):
    """Round 42: when the project's weights/ lacks the start weights (a dangling link), the mock looks in <scratch>/weights, and a resumed folder still passes."""

    PREFIX = "t2t_stage2_wide-clean_cc"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.scratch = os.path.join(self.root, "scratch")
        self.scratch_weights = os.path.join(self.scratch, "weights")
        self.project_weights = os.path.join(self.root, "project_weights")
        for d in (self.scratch_weights, self.project_weights):
            os.makedirs(d)
        for comp in ("combine", "router", "expert_registry", "text_output"):
            open(os.path.join(self.scratch_weights, f"{self.PREFIX}_{comp}_best_epoch_0011_complete_valLoss4.1968.pt"), "w").close()
        import text_escape
        text_escape.write_marker(self.scratch_weights, self.PREFIX, {"version": "v1", "digits": False})          # a real marker, as text_to_text.py writes it
        open(os.path.join(self.scratch_weights, "text_encoder_best_epoch_0001_complete_valLoss2.4342.pt"), "w").close()
        self.old = os.environ.get("T2T_SCRATCH_DIR")
        os.environ["T2T_SCRATCH_DIR"] = self.scratch + os.sep
        self.workdir = os.path.join(self.root, "work")
        os.makedirs(self.workdir)

    def tearDown(self):
        if self.old is None:
            os.environ.pop("T2T_SCRATCH_DIR", None)
        else:
            os.environ["T2T_SCRATCH_DIR"] = self.old
        self._tmp.cleanup()

    def args(self):
        import types
        return types.SimpleNamespace(synthesize=False, weights_dir=self.project_weights, prefix=self.PREFIX)

    def test_the_weights_are_linked_from_scratch_when_the_projects_folder_has_none_and_a_second_call_still_passes(self):
        for call in (1, 2):                                                                          # the second call is a resumed folder: the links already exist
            report = FakeReport()
            with unittest.mock.patch("builtins.print"):
                ok = M.prepare_weights(self.args(), self.workdir, {}, report, "stage-options", marker=True)
            self.assertTrue(ok, (call, report.rows))
            self.assertTrue(report.rows[0][1], report.rows)
        linked = sorted(os.listdir(os.path.join(self.workdir, "weights")))
        self.assertIn(f"{self.PREFIX}_text_escape.json", linked)                                    # the escape marker comes along
        self.assertEqual(len([f for f in linked if f.startswith(self.PREFIX) and f.endswith(".pt")]), 4)
        self.assertTrue(os.path.islink(os.path.join(self.workdir, "weights", linked[0])))           # linked, never copied

    def test_the_projects_folder_is_preferred_when_it_has_the_weights(self):
        for f in os.listdir(self.scratch_weights):
            os.symlink(os.path.join(self.scratch_weights, f), os.path.join(self.project_weights, f))
        os.rename(self.scratch_weights, self.scratch_weights + "_moved")                             # scratch has nothing: only the project folder can serve
        report = FakeReport()
        with unittest.mock.patch("builtins.print"):
            self.assertTrue(M.prepare_weights(self.args(), self.workdir, {}, report, "stage-options", marker=True))
        self.assertIn(self.project_weights, report.rows[0][0])

    def test_a_valid_marker_is_returned_and_checked_and_stage_1_weights_have_none(self):
        report = FakeReport()
        with unittest.mock.patch("builtins.print"):
            ok, layer = M.start_weights(self.args(), self.workdir, {}, report, "ocr")
        self.assertEqual((ok, layer), (True, {"version": "v1", "digits": False}))
        self.assertTrue(any("carry an escape marker" in n and ok_ for n, ok_, _ in report.rows), report.rows)
        # a stage-1 prefix has no marker and no check about one
        for comp in ("combine", "router", "expert_registry", "text_output"):
            open(os.path.join(self.scratch_weights, f"t2t_stage1_long_{comp}_best_epoch_0019_complete_valLoss2.1.pt"), "w").close()
        import types
        a = types.SimpleNamespace(synthesize=False, weights_dir=self.project_weights, prefix="t2t_stage1_long")
        work2 = os.path.join(self.root, "work2")
        os.makedirs(work2)
        report2 = FakeReport()
        with unittest.mock.patch("builtins.print"):
            ok2, layer2 = M.start_weights(a, work2, {}, report2, "ocr")
        self.assertEqual((ok2, layer2), (True, None))
        self.assertFalse(any("carry an escape marker" in n for n, _, _ in report2.rows))

    def test_without_the_weights_anywhere_it_fails_the_check(self):
        for f in os.listdir(self.scratch_weights):
            os.remove(os.path.join(self.scratch_weights, f))
        report = FakeReport()
        with unittest.mock.patch("builtins.print"):
            self.assertFalse(M.prepare_weights(self.args(), self.workdir, {}, report, "stage-options"))


class TestForgetProbeResolvesItsImports(unittest.TestCase):
    """Round 47: the forgetting probe is written out as forget_probe.py and run by itself, so its own sys.path list has to reach text_to_text.py
    (in training_scripts/ since 2026-11-03). The cluster mock of 2026-11-06 (job 4904625) died on ModuleNotFoundError because that list did not;
    nothing local ran the snippet. This runs its header, from an empty folder with an isolated interpreter, exactly as the job did."""

    def test_the_header_of_the_probe_imports_text_to_text(self):
        import subprocess
        src = M.FORGET_PROBE.format(here=ROOT)
        lines = src.splitlines()
        stop = next(i for i, ln in enumerate(lines) if ln.strip() == "import text_to_text as t2t")
        header = "\n".join(lines[:stop + 1])
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "-I", "-c", header], cwd=tmp, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-600:])

    def test_the_probe_also_reaches_the_other_root_module_it_imports(self):
        src = M.FORGET_PROBE.format(here=ROOT)
        self.assertIn("import eval_clean_val as E", src)
        self.assertIn(ROOT, src)


class TestStateDistinctnessVerdict(unittest.TestCase):
    """Round 47: the OCR state check judged only the level AFTER the stage (below 0.9). The cluster stage-options mock (job 4904625) showed that the
    fixture's rendered pages already sit at 0.98 BEFORE any training, so the check failed whatever the stage did. Below 0.9 after the stage is
    healthy; at or above 0.9 the stage is judged by what it did: a healthy start that crosses fails, an already-alike start fails only if the stage
    made it worse (+0.01 slack)."""

    def test_the_cluster_result_of_2026_11_06_passes_both_arms(self):
        for start, after in ((0.980, 0.960), (0.975, 0.953)):
            ok, _ = M.state_distinctness_verdict(start, after)
            self.assertTrue(ok, (start, after))

    def test_the_collapse_of_the_earlier_fit_mock_still_fails(self):
        ok, detail = M.state_distinctness_verdict(0.982, 0.995)       # job 4892873: 0.982 -> 0.995
        self.assertFalse(ok)
        self.assertIn("more alike", detail)

    def test_a_healthy_start_that_ends_above_the_threshold_fails(self):
        ok, _ = M.state_distinctness_verdict(0.30, 0.95)
        self.assertFalse(ok)

    def test_a_healthy_start_that_stays_healthy_passes(self):
        ok, _ = M.state_distinctness_verdict(0.30, 0.40)
        self.assertTrue(ok)

    def test_the_slack_is_one_hundredth(self):
        self.assertTrue(M.state_distinctness_verdict(0.950, 0.960)[0])
        self.assertFalse(M.state_distinctness_verdict(0.950, 0.961)[0])

    def test_the_detail_keeps_the_old_absolute_readout(self):
        _, detail = M.state_distinctness_verdict(0.980, 0.960)
        self.assertIn("0.960", detail)
        self.assertIn("0.980", detail)


class TestOcrStateCheckWiring(unittest.TestCase):
    """Round 47: the call site of the verdict. The probe subprocess is replaced by a fake that writes the STATE line the real probe prints, with the
    numbers of cluster job 4904625 (control 0.980 -> 0.960) and of the earlier fit mock (job 4892873, 0.982 -> 0.995)."""

    def run_check(self, start, after, random_encoder=False):
        import types
        with tempfile.TemporaryDirectory() as tmp:
            wd = os.path.join(tmp, "weights")
            os.makedirs(wd)
            for fn in ("combine_best.pt", "ocr2t_combine_best.pt"):
                open(os.path.join(wd, fn), "w").close()

            def fake_run(cmd, env, logpath, timeout):
                cos = after if os.path.basename(cmd[2]).startswith("weights") and "start_only" not in cmd[2] else start
                stat = lambda c: [c, 9.0]
                with open(logpath, "w") as f:
                    f.write("STATE " + json.dumps({"page_question": stat(cos), "question_only": stat(0.5), "rows": 12}) + "\n")
                return 0, 1.0

            report = FakeReport()
            args = types.SimpleNamespace(device="auto", prefix="t2t_stage2_wide-bal_cb")
            with unittest.mock.patch.object(M, "run_cmd", fake_run), unittest.mock.patch("builtins.print"):
                M.ocr_state_distinctness(args, tmp, {}, report, "stage-options", random_encoder, weights_dir=wd, label="[control]")
        return {name: (ok, detail) for name, ok, detail in report.rows}

    def verdict(self, rows):
        return next(ok for name, (ok, detail) in rows.items() if "more alike" in name)

    def test_the_cluster_numbers_of_2026_11_06_pass(self):
        rows = self.run_check(0.980, 0.960)
        self.assertTrue(self.verdict(rows), rows)

    def test_the_collapse_of_the_earlier_fit_mock_fails(self):
        rows = self.run_check(0.982, 0.995)
        self.assertFalse(self.verdict(rows), rows)

    def test_a_random_encoder_stays_informational(self):
        rows = self.run_check(0.30, 0.99, random_encoder=True)
        self.assertTrue(all(ok for ok, _ in rows.values()), rows)


class TestOcrDataOptionsMock(unittest.TestCase):
    """Round 48: `tools/mock_runs.py ocr --ocr-data-options ...` runs the OCR stage with the extended data options of CHANGELOG_ocr_to_text.md Round 6 exactly as the
    handed command sets them, on a dataset that the REAL builder makes from fixture parquet shards. The stage itself is the cluster's part."""

    def test_the_option_names_and_the_environment_they_hand_over(self):
        self.assertEqual(M.ocr_data_options(None), ([], ""))
        self.assertEqual(M.ocr_data_options("docvqa-train, cord"), (["docvqa-train", "cord"], ""))
        for bad in ("nonsense", "cord,cord", "docvqa_train"):
            names, err = M.ocr_data_options(bad)
            self.assertEqual(names, [])
            self.assertIn("--ocr-data-options", err)
        self.assertEqual(M.ocr_data_env(["docvqa-train", "cord", "rendered"]), {"OCR2T_DOCVQA_TRAIN": "1", "OCR2T_CORD": "1", "OCR2T_RENDERED": "4"})
        self.assertEqual(M.ocr_data_env([]), {})

    def test_the_flag_is_on_the_command_line(self):
        import subprocess
        out = subprocess.run([sys.executable, os.path.join(ROOT, "tools/mock_runs.py"), "--help"], capture_output=True, text=True)
        self.assertIn("--ocr-data-options", out.stdout)

    def test_rendered_without_the_text_dataset_is_refused_before_anything_runs(self):
        import types
        args = types.SimpleNamespace(ocr_data_options="rendered", replay_tag=None, from_csv=None)
        report = FakeReport()
        with tempfile.TemporaryDirectory() as tmp:
            M.scenario_ocr(args, tmp, report)
        self.assertEqual(len(report.rows), 1)
        self.assertFalse(report.rows[0][1])
        self.assertIn("rendered passages need the text dataset", report.rows[0][0])

    def test_an_unknown_option_is_refused(self):
        import types
        report = FakeReport()
        with tempfile.TemporaryDirectory() as tmp:
            M.scenario_ocr(types.SimpleNamespace(ocr_data_options="oops", replay_tag=None, from_csv=None), tmp, report)
        self.assertFalse(report.rows[0][1])

    def run_fixture(self, names):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            env = M.base_env(tmp, "cpu")
            env.update(M.ocr_data_env(names))
            fixture = os.path.join(tmp, "f.py")
            with open(fixture, "w") as f:
                f.write(M.OCR_EXT_FIXTURE)
            out = subprocess.run([sys.executable, fixture, ROOT, os.path.join(tmp, "hub")], env=env, capture_output=True, text=True, cwd=tmp)
            built = sorted(os.listdir(os.path.join(tmp, "scratch", "ocr_to_text_data"))) if os.path.isdir(os.path.join(tmp, "scratch", "ocr_to_text_data")) else []
            marker = None
            for d in built:
                m = os.path.join(tmp, "scratch", "ocr_to_text_data", d, "DONE.json")
                if os.path.isfile(m):
                    marker = (d, json.load(open(m)))
            return out, marker

    def test_the_fixture_builds_the_train_split_and_receipts_with_the_real_builder(self):
        out, marker = self.run_fixture(["docvqa-train", "cord"])
        self.assertIn("OCR_EXT_FIXTURE_OK", out.stdout, out.stdout[-300:] + out.stderr[-800:])
        counts = json.loads(out.stdout.split("OCR_EXT_FIXTURE_OK", 1)[1].strip().splitlines()[0])
        self.assertEqual(counts["val"]["docvqa"], 4)
        self.assertEqual(counts["train"]["docvqa"], 20)
        self.assertTrue(counts["train"]["cord"] > 0 and counts["val"]["cord"] > 0)
        self.assertEqual(marker[0], "ext_dvqa-train_cord")
        self.assertEqual(marker[1]["mode"]["docvqa"], "train+validation")

    def test_without_the_train_split_the_fixture_divides_the_validation_shard_by_document(self):
        out, marker = self.run_fixture(["cord"])
        self.assertIn("OCR_EXT_FIXTURE_OK", out.stdout, out.stdout[-300:] + out.stderr[-800:])
        counts = json.loads(out.stdout.split("OCR_EXT_FIXTURE_OK", 1)[1].strip().splitlines()[0])
        self.assertEqual(counts["train"]["docvqa"] + counts["val"].get("docvqa", 0), 24)
        self.assertEqual(marker[0], "ext_dvqa-val_cord")


class TestScopedUntouchedStateCheck(unittest.TestCase):
    """Job 4914200 (the reasoning mock) ran beside the OCR train; its "the project's weights and progress files are unchanged" check failed because the OCR job writes
    ocr2t_* checkpoints and its progress file. The check of a scenario now compares only the files that scenario could write (SCENARIO_STATE_PREFIXES)."""

    def make_project(self, root):
        os.makedirs(os.path.join(root, "weights"))
        for name in ("ocr2t_combine_latest_epoch_0000_batch_0000001.pt", "reasoning_trm_text_combine_best_epoch_0001_complete_valLoss1.0000.pt",
                     "img2t_router_best_epoch_0000_complete_valLoss2.0000.pt", "t2t_stage2_wide-bal_cb_router_best_epoch_0016_complete_valLoss3.7737.pt"):
            with open(os.path.join(root, "weights", name), "wb") as f:
                f.write(b"x")
        for name in ("ocr_to_text_progress.json", "reasoning_to_text_progress_trm_text_v2.json", "image_to_text_progress.json"):
            with open(os.path.join(root, name), "w") as f:
                f.write("{}")

    def test_the_scoped_state_ignores_another_stages_files_and_sees_its_own(self):
        with tempfile.TemporaryDirectory() as root, unittest.mock.patch.object(M, "HERE", root):
            self.make_project(root)
            self.assertEqual(M.SCENARIO_STATE_PREFIXES["reasoning-v2"], ("reasoning_",))
            before = M.real_state(("reasoning_",))
            self.assertEqual([n for n, _ in before[0]], ["reasoning_trm_text_combine_best_epoch_0001_complete_valLoss1.0000.pt"])
            self.assertEqual([n for n, _ in before[1]], ["reasoning_to_text_progress_trm_text_v2.json"])
            with open(os.path.join(root, "weights", "ocr2t_combine_latest_epoch_0000_batch_0000002.pt"), "wb") as f:     # another stage's job keeps writing
                f.write(b"yy")
            with open(os.path.join(root, "ocr_to_text_progress.json"), "w") as f:
                f.write('{"completed": ["tune"]}')
            self.assertEqual(M.real_state(("reasoning_",)), before, "a concurrent OCR job must not trip the reasoning mock")
            with open(os.path.join(root, "weights", "reasoning_rl_combine_latest_epoch_0001_batch_0000001.pt"), "wb") as f:   # the mock itself writing into the project IS caught
                f.write(b"z")
            self.assertNotEqual(M.real_state(("reasoning_",)), before)

    def test_scenarios_without_an_entry_still_compare_everything(self):
        with tempfile.TemporaryDirectory() as root, unittest.mock.patch.object(M, "HERE", root):
            self.make_project(root)
            before = M.real_state()
            self.assertEqual(len(before[0]), 4)
            self.assertEqual(len(before[1]), 3)
            with open(os.path.join(root, "weights", "ocr2t_combine_latest_epoch_0000_batch_0000002.pt"), "wb") as f:
                f.write(b"yy")
            self.assertNotEqual(M.real_state(), before)

    def test_the_image_scenario_is_scoped_too(self):
        self.assertEqual(M.SCENARIO_STATE_PREFIXES["image"], ("img2t_", "image_to_text_progress"))


if __name__ == "__main__":
    unittest.main()
