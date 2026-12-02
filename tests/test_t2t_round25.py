"""
Tests for the fixes after the first cluster use of the stage-2 variants and the mock runs (CHANGELOG_text_to_text.md, Round 25):
  - jobs 4878683 to 4878687 stopped at "compiled_long.csv was built with caps {... 'logi_glue': 384}, but this run asks for {... {}}":
    a later stage on a tagged dataset now adopts the caps recorded beside the dataset when T2T_INPUT_LEN_OVERRIDES is not set;
  - the mock runs failed with "No module named 'torch'" (the login node's `python` is the base miniconda): tools/mock_runs.py now finds an
    interpreter that has torch, or says so before doing anything.
Everything runs in temporary folders; the real progress files and weights are compared before and after.
    <environment with torch> test_t2t_round25.py -v
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))
_TMP = tempfile.mkdtemp(prefix="t2t_r25_")
os.environ.setdefault("T2T_SCRATCH_DIR", os.path.join(_TMP, "scratch") + os.sep)
for k in ("T2T_RUN_TAG", "T2T_INPUT_LEN_OVERRIDES", "T2T_STAGE1_TAG", "T2T_STAGE2_TAG", "MOCK_PYTHON"):
    os.environ.pop(k, None)

import text_to_text as t2t  # noqa: E402
import mock_runs  # noqa: E402

LONG_CAPS = {"max_input_len": 96, "input_len_overrides": {"logi_glue": 384}}
DEFAULT_CAPS = {"max_input_len": 96, "input_len_overrides": {}}


def _real_state():
    real_w = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(real_w)) if os.path.isdir(real_w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith("text_to_text_progress")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real progress files or weights"


def run_child(code, env_extra, scratch):
    env = {k: v for k, v in os.environ.items() if not k.startswith("T2T_")}
    env.update({"T2T_SCRATCH_DIR": scratch + os.sep, "T2T_STATE_DIR": os.path.join(scratch, "state"),
                "T2T_WEIGHTS_DIR": os.path.join(scratch, "weights"), **env_extra})
    paths = [ROOT] + [os.path.join(ROOT, "models", s) for s in ("", "Encoders", "Experts")]
    paths.append(os.path.join(ROOT, "training_scripts"))
    prog = f"import sys, json\nsys.path[:0] = {paths!r}\nimport text_to_text as t2t\n" + textwrap.dedent(code)
    proc = subprocess.run([sys.executable, "-I", "-c", prog], env=env, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        raise AssertionError(f"child failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return proc.stdout


class TestAdoptRecordedCaps(unittest.TestCase):
    def test_tagged_without_the_variable_adopts_the_recorded_caps(self):
        caps, adopted = t2t.adopt_recorded_caps(LONG_CAPS, DEFAULT_CAPS, tagged=True, overrides_env_set=False)
        self.assertTrue(adopted)
        self.assertEqual(caps, LONG_CAPS)
        t2t.check_compiled_caps(LONG_CAPS, caps, "x.csv", tagged=True)          # and the check then passes

    def test_a_variable_that_is_set_is_never_overridden(self):
        caps, adopted = t2t.adopt_recorded_caps(LONG_CAPS, {"max_input_len": 96, "input_len_overrides": {"logi_glue": 200}},
                                                tagged=True, overrides_env_set=True)
        self.assertFalse(adopted)
        with self.assertRaises(RuntimeError):
            t2t.check_compiled_caps(LONG_CAPS, caps, "x.csv", tagged=True)

    def test_an_untagged_run_is_unchanged(self):
        caps, adopted = t2t.adopt_recorded_caps(LONG_CAPS, DEFAULT_CAPS, tagged=False, overrides_env_set=False)
        self.assertFalse(adopted)
        self.assertEqual(caps, DEFAULT_CAPS)
        with self.assertRaises(RuntimeError):
            t2t.check_compiled_caps(LONG_CAPS, caps, "x.csv", tagged=False)

    def test_a_different_global_cap_is_not_adopted(self):
        _, adopted = t2t.adopt_recorded_caps(LONG_CAPS, {"max_input_len": 64, "input_len_overrides": {}}, tagged=True, overrides_env_set=False)
        self.assertFalse(adopted)

    def test_a_dataset_recorded_without_overrides_is_not_an_adoption(self):
        caps, adopted = t2t.adopt_recorded_caps(DEFAULT_CAPS, DEFAULT_CAPS, tagged=True, overrides_env_set=False)
        self.assertFalse(adopted)
        self.assertEqual(caps, DEFAULT_CAPS)


class TestCompileOnTaggedDataset(unittest.TestCase):
    """The case of the failed jobs, through the real compile_dataset: build run 'long' with the override, then run a later stage without it."""

    def setUp(self):
        self.scratch = tempfile.mkdtemp(prefix="r25_")

    def build_long(self):
        run_child("""
            long_in = " ".join(f"w{i}" for i in range(300))
            t2t.SOURCE_LOADERS.clear()
            t2t.SOURCE_LOADERS.update({s: (lambda cfg, s=s: [t2t._mkrow(long_in if s == "logi_glue" else "q", "a", s), t2t._mkrow("short " + s, "a", s)])
                                       for s in ("logi_glue", "trivia_qa")})
            t2t.compile_dataset()
        """, {"T2T_RUN_TAG": "long", "T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 384}'}, self.scratch)

    def test_a_later_stage_without_the_variable_runs_and_says_which_caps(self):
        self.build_long()
        out = run_child("t2t.compile_dataset()", {"T2T_RUN_TAG": "long"}, self.scratch)
        self.assertIn("using the caps recorded for the tagged dataset", out)
        self.assertIn("'logi_glue': 384", out)

    def test_a_conflicting_variable_still_stops_the_job(self):
        self.build_long()
        with self.assertRaises(AssertionError) as cm:
            run_child("t2t.compile_dataset()", {"T2T_RUN_TAG": "long", "T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 200}'}, self.scratch)
        self.assertIn("was built with caps", str(cm.exception))

    def test_the_same_variable_as_before_still_works(self):
        self.build_long()
        out = run_child("t2t.compile_dataset()", {"T2T_RUN_TAG": "long", "T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 384}'}, self.scratch)
        self.assertIn("already present", out)
        self.assertNotIn("using the caps recorded", out)


class TestMockRunsLauncher(unittest.TestCase):
    PATH = os.path.join(ROOT, "tools/mock_runs.sh")

    def test_syntax_and_no_credentials(self):
        self.assertEqual(subprocess.run(["bash", "-n", self.PATH], capture_output=True).returncode, 0)
        text = open(self.PATH).read()
        for needle in ("hf_", "HF_TOKEN", "WANDB_API_KEY", "--token"):
            self.assertNotIn(needle, text)

    def test_puts_the_training_environment_first_and_passes_the_arguments_through(self):
        text = open(self.PATH).read()
        self.assertIn('export PATH="$ENV_BIN:$PATH"', text)
        self.assertIn('tools/mock_runs.py --python "$ENV_BIN/python" "$@"', text)
        launcher_env = text.split('ENV_BIN="')[1].split('"')[0]
        old_conda = os.environ.get("CONDA_ENVS")
        os.environ["CONDA_ENVS"] = "/opt/conda/envs"
        try:
            expanded = re.sub(r"\$\{CONDA_ENVS:\?[^}]*\}", os.environ["CONDA_ENVS"], launcher_env)
            self.assertEqual(expanded, os.path.dirname(mock_runs.launcher_env_python()), "tools/mock_runs.sh and text_to_text.sh disagree on the environment")
        finally:
            if old_conda is None:
                os.environ.pop("CONDA_ENVS", None)
            else:
                os.environ["CONDA_ENVS"] = old_conda

    def test_without_a_scenario_it_prints_usage_and_exits_2(self):
        env = {**os.environ, "CONDA_ENVS": "/nonexistent/envs", "CLUSTER_SCRATCH": "/nonexistent/scratch"}
        r = subprocess.run(["bash", self.PATH], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Usage", r.stdout)


class TestMockRunsInterpreter(unittest.TestCase):
    def test_the_current_interpreter_is_used_when_it_has_torch(self):
        py, version = mock_runs.resolve_python(probe=lambda p: "2.6.0" if p == sys.executable else None)
        self.assertEqual((py, version), (sys.executable, "2.6.0"))

    def test_falls_back_to_mock_python_then_the_launchers_environment(self):
        old = os.environ.get("MOCK_PYTHON")
        os.environ["MOCK_PYTHON"] = "/opt/other/bin/python"
        try:
            py, _ = mock_runs.resolve_python(probe=lambda p: "2.0" if p == "/opt/other/bin/python" else None)
            self.assertEqual(py, "/opt/other/bin/python")
            del os.environ["MOCK_PYTHON"]
            old_conda = os.environ.pop("CONDA_ENVS", None)
            try:
                self.assertIsNone(mock_runs.launcher_env_python(), "without CONDA_ENVS the launcher cannot name an interpreter")
                os.environ["CONDA_ENVS"] = "/opt/conda/envs"
                env_py = mock_runs.launcher_env_python()
                self.assertEqual(env_py, "/opt/conda/envs/mulEnv/bin/python")
                py, _ = mock_runs.resolve_python(probe=lambda p: "2.0" if p == env_py else None)
                self.assertEqual(py, env_py)
            finally:
                if old_conda is None:
                    os.environ.pop("CONDA_ENVS", None)
                else:
                    os.environ["CONDA_ENVS"] = old_conda
        finally:
            if old is None:
                os.environ.pop("MOCK_PYTHON", None)
            else:
                os.environ["MOCK_PYTHON"] = old

    def test_no_interpreter_with_torch_says_what_was_tried(self):
        with self.assertRaises(RuntimeError) as cm:
            mock_runs.resolve_python(probe=lambda p: None)
        msg = str(cm.exception)
        self.assertIn(sys.executable, msg)
        self.assertIn("--python", msg)

    def test_a_requested_interpreter_is_the_only_one_tried(self):
        tried = []
        with self.assertRaises(RuntimeError):
            mock_runs.resolve_python("/nonexistent/python", probe=lambda p: tried.append(p))
        self.assertEqual(tried, ["/nonexistent/python"])

    def test_main_exits_2_before_doing_anything_when_there_is_no_torch(self):
        self.assertEqual(mock_runs.main(["stage2", "--python", "/nonexistent/python"]), 2)

    def test_the_numpy_abi_warning_is_not_a_traceback_but_a_real_one_still_is(self):
        warning = ("A module that was compiled using NumPy 1.x cannot be run in\nNumPy 2.0.2 as it may crash.\n\n"
                   "Traceback (most recent call last):  File \"x.py\", line 1, in <module>\n    import pandas\n"
                   "AttributeError: _ARRAY_API not found\n")
        real = "Traceback (most recent call last):\n  File \"text_to_text.py\", line 9, in <module>\nRuntimeError: boom\n"
        self.assertNotIn("Traceback", mock_runs.strip_numpy_abi_warnings("start\n" + warning + "end\n"))
        self.assertIn("Traceback", mock_runs.strip_numpy_abi_warnings(warning + real))
        self.assertIn("RuntimeError: boom", mock_runs.strip_numpy_abi_warnings(warning + real))

    def test_the_mock_scenarios_use_the_documented_commands_not_the_override_variable(self):
        """The first mocks passed T2T_INPUT_LEN_OVERRIDES themselves, so they could not see the real command lacked it."""
        src = open(os.path.join(ROOT, "tools/mock_runs.py")).read()
        self.assertNotIn('"T2T_INPUT_LEN_OVERRIDES"', src)


if __name__ == "__main__":
    unittest.main()
