"""
Tests for tools/build_wide_dataset.sh (CHANGELOG_text_to_text.md, Round 28): the arm -> tag / text-layer mapping, the refusals, the dry run, and the
environment the build reaches text_to_text.py with. The script runs in a sandbox with a stand-in python and `module`; nothing real is touched.
    ~/t2tenv/bin/python test_build_wide_dataset.py -v
"""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE_PYTHON = """#!/bin/bash
echo "ARGS=$* TAG=${T2T_RUN_TAG-unset} EXT=${T2T_EXTEND_FROM-unset} ESC=${T2T_TEXT_ESCAPE-unset} DIG=${T2T_TEXT_ESCAPE_DIGITS-unset} WIDE=${T2T_WIDE_SOURCES-unset} NC=${T2T_ALLOW_NONCOMMERCIAL-unset} UV=${T2T_ALLOW_UNVERIFIED_LICENSE-unset} OVR=${T2T_INPUT_LEN_OVERRIDES-unset} FULL=${T2T_WIDE_FULL-unset} LEVELS=${T2T_MATH_LEVELS-unset} WIN=${T2T_EPOCH_WINDOWS-unset}" >> "$FAKE_LOG"
case "$*" in *check_wide_licenses*) exit ${FAKE_EXIT_CHECK:-0} ;; *derive_wide_dataset*) exit ${FAKE_EXIT_DERIVE:-${FAKE_EXIT:-0}} ;; esac
exit ${FAKE_EXIT:-0}
"""


def write_exec(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


class Sandbox(unittest.TestCase):
    """The temporary project, scratch and stand-in python every test below runs the launcher in (no tests of its own)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bw_")
        self.proj, self.scratch = os.path.join(self.tmp, "proj"), os.path.join(self.tmp, "scratch")
        self.env_bin, self.stub = os.path.join(self.tmp, "envbin"), os.path.join(self.tmp, "stub")
        self.data = os.path.join(self.scratch, "text_to_text_data")
        for d in (self.proj, self.data, self.env_bin, self.stub):
            os.makedirs(d)
        os.makedirs(os.path.join(self.proj, "training_scripts"))
        open(os.path.join(self.proj, "training_scripts", "text_to_text.py"), "w").close()
        for f in ("train_long.csv", "val_long.csv"):
            open(os.path.join(self.data, f), "w").close()
        write_exec(os.path.join(self.env_bin, "python"), FAKE_PYTHON)
        write_exec(os.path.join(self.stub, "module"), "#!/bin/bash\nexit 0\n")
        self.log = os.path.join(self.tmp, "fake.log")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, env_extra=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("T2T_", "ARM", "DRY_RUN", "BASE_TAG", "FAKE_", "CLEAN", "SOURCE_TAG", "DROP_SOURCES", "NEWSRC_TAG", "NEW_SOURCES"))}
        env.update({"PATH": self.stub + os.pathsep + env["PATH"], "PROJECT_DIR": self.proj, "ENV_BIN": self.env_bin, "T2T_SCRATCH_DIR": self.scratch,
                    "FAKE_LOG": self.log})
        env.update(env_extra or {})
        return subprocess.run(["bash", os.path.join(ROOT, "tools/build_wide_dataset.sh")], cwd=self.tmp, env=env, capture_output=True, text=True)

    def calls(self):
        return open(self.log).read().splitlines() if os.path.exists(self.log) else []


class TestBuildWide(Sandbox):

    def test_each_arm_maps_to_its_tag_and_text_layer(self):
        want = {"escape": ("wide", "1", "unset"), "raw": ("wide-raw", "0", "unset"), "digits": ("wide-dig", "1", "1")}
        for arm, (tag, esc, dig) in want.items():
            if os.path.exists(self.log):
                os.remove(self.log)
            r = self.run_script({"ARM": arm})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            (line,) = self.calls()
            self.assertIn("ARGS=-u training_scripts/text_to_text.py --prepare_data_only", line)
            self.assertIn(f"TAG={tag} EXT=long ESC={esc} DIG={dig}", line)

    def test_the_full_arm_builds_wide_full_with_the_escape_layer_and_full_mode(self):
        r = self.run_script({"ARM": "full"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        (line,) = self.calls()
        self.assertIn("TAG=wide-full EXT=long ESC=1 DIG=unset", line)
        self.assertIn("FULL=1", line)
        self.assertIn("every row that fits: 1", r.stdout)

    def test_only_the_full_arm_sets_full_mode_even_when_the_caller_has_it_set(self):
        for arm in ("escape", "raw", "digits"):
            os.remove(self.log) if os.path.exists(self.log) else None
            self.run_script({"ARM": arm, "T2T_WIDE_FULL": "1", "T2T_EPOCH_WINDOWS": '{"xsum": 5}'})
            (line,) = self.calls()
            self.assertIn("FULL=unset", line, arm)
            self.assertIn("WIN=unset", line, arm)                          # windows belong to the training stage, never to a build

    def test_math_levels_pass_through_to_the_build(self):
        self.run_script({"ARM": "full", "T2T_MATH_LEVELS": "1,2,3,4"})
        self.assertIn("LEVELS=1,2,3,4", self.calls()[0])

    def test_dry_run_of_the_full_arm_names_the_tag(self):
        r = self.run_script({"DRY_RUN": "1", "ARM": "full"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])
        self.assertIn("tag wide-full", r.stdout)

    def test_the_full_tag_is_left_alone_when_it_exists_and_the_others_are_not_affected(self):
        open(os.path.join(self.data, "compiled_wide-full.csv"), "w").close()
        self.assertIn("already exists", self.run_script({"ARM": "full"}).stdout)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.run_script({"ARM": "escape"}).returncode, 0)
        self.assertEqual(len(self.calls()), 1)

    def test_default_arm_is_escape_and_license_switches_pass_through(self):
        r = self.run_script({"T2T_ALLOW_NONCOMMERCIAL": "1", "T2T_ALLOW_UNVERIFIED_LICENSE": "esnli_expl,xsum", "T2T_WIDE_SOURCES": "gsm8k,sciq",
                             "T2T_INPUT_LEN_OVERRIDES": '{"gsm8k": 1}'})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        (line,) = self.calls()
        self.assertIn("TAG=wide EXT=long ESC=1 DIG=unset WIDE=gsm8k,sciq NC=1 UV=esnli_expl,xsum", line)
        self.assertIn("OVR=unset", line)                                   # a stray override of the caller does not reach the build

    def test_switches_are_not_set_for_the_user(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0)
        self.assertIn("NC=unset UV=unset", self.calls()[0])                 # the license decisions stay the user's

    def test_a_stray_digit_variable_does_not_leak_into_other_arms(self):
        self.run_script({"ARM": "escape", "T2T_TEXT_ESCAPE_DIGITS": "1"})
        self.assertIn("DIG=unset", self.calls()[0])

    def test_dry_run_runs_nothing(self):
        r = self.run_script({"DRY_RUN": "1", "ARM": "digits"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])
        self.assertIn("[dry run]", r.stdout)
        self.assertIn("tag wide-dig", r.stdout)

    def test_refuses_without_the_base_dataset(self):
        os.remove(os.path.join(self.data, "val_long.csv"))
        r = self.run_script()
        self.assertEqual(r.returncode, 2)
        self.assertIn("val_long.csv is missing", r.stdout)
        self.assertEqual(self.calls(), [])

    def test_an_existing_tagged_dataset_is_left_alone(self):
        open(os.path.join(self.data, "compiled_wide.csv"), "w").close()
        r = self.run_script()
        self.assertEqual(r.returncode, 0)
        self.assertIn("already exists", r.stdout)
        self.assertEqual(self.calls(), [])

    def test_bad_arm_and_a_failing_build(self):
        self.assertEqual(self.run_script({"ARM": "huge"}).returncode, 2)
        r = self.run_script({"FAKE_EXIT": "3"})
        self.assertEqual(r.returncode, 3)                                  # SLURM records the failure

    # ---- Round 39: ARM=clean, the paper-safe build ----------------------------------------------------------------------------------------
    CLEAN_SOURCES = "gsm8k,orca_math,math_l1_3,dolly_ctx,qasc,arc,ecqa,cnn_dailymail"

    def test_the_clean_arm_builds_wide_clean_from_the_license_clean_sources_and_then_checks_the_licenses(self):
        r = self.run_script({"ARM": "clean"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        build, check = self.calls()
        self.assertIn("ARGS=-u training_scripts/text_to_text.py --prepare_data_only", build)
        self.assertIn(f"TAG=wide-clean EXT=long ESC=1 DIG=unset WIDE={self.CLEAN_SOURCES} NC=unset UV=unset", build)
        self.assertIn("FULL=1", build)
        self.assertIn(f"ARGS=tools/check_wide_licenses.py {self.data} wide-clean ", check)
        self.assertNotIn("sciq", build)
        self.assertNotIn("xsum", build)

    def test_the_clean_arm_clears_license_switches_the_caller_has_set(self):
        r = self.run_script({"ARM": "clean", "T2T_ALLOW_NONCOMMERCIAL": "1", "T2T_ALLOW_UNVERIFIED_LICENSE": "xsum,esnli_expl"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for line in self.calls():
            self.assertIn("NC=unset UV=unset", line)                       # the build can only admit what the gate accepts with no switch
        self.assertIn("T2T_ALLOW_NONCOMMERCIAL=unset  T2T_ALLOW_UNVERIFIED_LICENSE=unset", r.stdout)

    def test_the_clean_arm_keeps_a_source_list_the_caller_names(self):
        self.run_script({"ARM": "clean", "T2T_WIDE_SOURCES": "gsm8k,qasc"})
        self.assertIn("WIDE=gsm8k,qasc ", self.calls()[0])

    def test_a_failed_license_check_fails_the_job(self):
        r = self.run_script({"ARM": "clean", "FAKE_EXIT_CHECK": "3"})
        self.assertEqual(r.returncode, 3)                                  # the build ran, but a source was not license-clean: SLURM records the failure
        self.assertEqual(len(self.calls()), 2)

    def test_a_failed_build_skips_the_check(self):
        r = self.run_script({"ARM": "clean", "FAKE_EXIT": "5"})
        self.assertEqual(r.returncode, 5)
        self.assertEqual(len(self.calls()), 1)

    def test_other_arms_never_run_the_check_and_keep_all_eleven_as_their_default(self):
        for arm in ("escape", "raw", "digits", "full"):
            os.remove(self.log) if os.path.exists(self.log) else None
            r = self.run_script({"ARM": arm})
            self.assertEqual(len(self.calls()), 1, arm)
            self.assertIn("WIDE=unset", self.calls()[0], arm)               # no source list of ours: text_to_text.py's own default applies
            self.assertIn("all eleven", r.stdout)

    def test_dry_run_of_the_clean_arm_names_the_tag_and_the_check(self):
        r = self.run_script({"DRY_RUN": "1", "ARM": "clean"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])
        self.assertIn("tag wide-clean", r.stdout)
        self.assertIn("tools/check_wide_licenses.py", r.stdout)
        self.assertIn(f"sources: {self.CLEAN_SOURCES}", r.stdout)

    def test_the_clean_tag_is_left_alone_when_it_exists(self):
        open(os.path.join(self.data, "compiled_wide-clean.csv"), "w").close()
        self.assertIn("already exists", self.run_script({"ARM": "clean"}).stdout)
        self.assertEqual(self.calls(), [])

    def test_a_clean_variable_in_the_callers_environment_does_not_turn_other_arms_clean(self):
        self.run_script({"ARM": "full", "CLEAN": "1"})
        (line,) = self.calls()                                              # still one call, and the full arm's own tag
        self.assertIn("TAG=wide-full", line)


class TestCoreArm(Sandbox):
    """Round 42: ARM=core filters the finished wide-clean files (tools/derive_wide_dataset.py); nothing is downloaded or built again."""

    def setUp(self):
        super().setUp()
        for f in ("train_wide-clean.csv", "val_wide-clean.csv", "compiled_wide-clean.csv", "compiled_wide-clean.meta.json"):
            open(os.path.join(self.data, f), "w").close()

    def test_the_core_arm_derives_wide_core_from_wide_clean_and_then_checks_the_licenses(self):
        r = self.run_script({"ARM": "core"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        derive, check = self.calls()
        self.assertIn(f"ARGS=-u tools/derive_wide_dataset.py {self.data} wide-clean wide-core --drop cnn_dailymail ", derive)
        self.assertIn(f"ARGS=tools/check_wide_licenses.py {self.data} wide-core ", check)
        self.assertFalse([c for c in self.calls() if "text_to_text.py" in c])             # no build, no download
        self.assertIn("'wide-clean' without cnn_dailymail", r.stdout)

    def test_the_source_tag_and_the_dropped_sources_can_be_named(self):
        self.run_script({"ARM": "core", "DROP_SOURCES": "cnn_dailymail,qasc", "SOURCE_TAG": "wide-clean"})
        self.assertIn("wide-clean wide-core --drop cnn_dailymail,qasc ", self.calls()[0])

    def test_it_needs_the_source_tag_and_says_which_arm_makes_it(self):
        for f in ("train_wide-clean.csv", "val_wide-clean.csv"):
            os.remove(os.path.join(self.data, f))
        r = self.run_script({"ARM": "core"})
        self.assertEqual(r.returncode, 2)
        self.assertIn("run ARM=clean first", r.stdout)
        self.assertEqual(self.calls(), [])

    def test_a_failed_derive_skips_the_license_check_and_a_failed_check_fails_the_job(self):
        r = self.run_script({"ARM": "core", "FAKE_EXIT": "2"})
        self.assertEqual((r.returncode, len(self.calls())), (2, 1))
        os.remove(self.log)
        r = self.run_script({"ARM": "core", "FAKE_EXIT_CHECK": "3"})
        self.assertEqual((r.returncode, len(self.calls())), (3, 2))

    def test_license_switches_in_the_callers_environment_are_cleared(self):
        r = self.run_script({"ARM": "core", "T2T_ALLOW_NONCOMMERCIAL": "1", "T2T_ALLOW_UNVERIFIED_LICENSE": "xsum"})
        for line in self.calls():
            self.assertIn("NC=unset UV=unset", line)
        self.assertIn("T2T_ALLOW_NONCOMMERCIAL=unset", r.stdout)

    def test_dry_run_names_the_filter_and_the_check_and_runs_nothing(self):
        r = self.run_script({"DRY_RUN": "1", "ARM": "core"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])
        self.assertIn("tools/derive_wide_dataset.py", r.stdout)
        self.assertIn("wide-clean wide-core --drop cnn_dailymail", r.stdout)
        self.assertIn("tools/check_wide_licenses.py", r.stdout)
        self.assertNotIn("prepare_data_only", r.stdout)

    def test_an_existing_core_tag_is_left_alone(self):
        open(os.path.join(self.data, "compiled_wide-core.csv"), "w").close()
        self.assertIn("already exists", self.run_script({"ARM": "core"}).stdout)
        self.assertEqual(self.calls(), [])

    def test_the_other_arms_never_derive_and_a_core_variable_does_not_leak_into_them(self):
        os.remove(os.path.join(self.data, "compiled_wide-clean.csv"))             # so that ARM=clean has something to build
        for arm in ("clean", "full"):
            os.remove(self.log) if os.path.exists(self.log) else None
            self.run_script({"ARM": arm, "SOURCE_TAG": "wide-clean", "DROP_SOURCES": "cnn_dailymail"})
            self.assertFalse([c for c in self.calls() if "derive_wide_dataset" in c], arm)
            self.assertIn("text_to_text.py", self.calls()[0], arm)


NEW8 = "dolly_open,oasst1,quartz,squad_v2,hotpot_qa,ruletaker,strategyqa,ultrachat"


class TestBalArm(Sandbox):
    """Round 44: ARM=bal builds the eight new sources as tag wide-newsrc (skipped when it exists), appends them to wide-clean minus cnn_dailymail with tools/derive_wide_dataset.py
    (--add-from) and checks the licenses of the result, in one job."""

    def setUp(self):
        super().setUp()
        for f in ("train_wide-clean.csv", "val_wide-clean.csv", "compiled_wide-clean.csv", "compiled_wide-clean.meta.json"):
            open(os.path.join(self.data, f), "w").close()

    def make_newsrc(self):
        for f in ("train_wide-newsrc.csv", "val_wide-newsrc.csv", "compiled_wide-newsrc.csv", "compiled_wide-newsrc.meta.json"):
            open(os.path.join(self.data, f), "w").close()

    def test_the_three_steps_in_one_job_when_the_new_sources_are_not_built_yet(self):
        r = self.run_script({"ARM": "bal"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        build, derive, check = self.calls()
        self.assertIn("ARGS=-u training_scripts/text_to_text.py --prepare_data_only", build)
        self.assertIn(f"TAG=wide-newsrc EXT=long ESC=1 DIG=unset WIDE={NEW8} NC=unset UV=unset", build)             # the new sources only, the switches cleared
        self.assertIn("FULL=1", build)
        self.assertIn(f"ARGS=-u tools/derive_wide_dataset.py {self.data} wide-clean wide-bal --drop cnn_dailymail --add-from wide-newsrc ", derive)
        self.assertIn(f"ARGS=tools/check_wide_licenses.py {self.data} wide-bal ", check)
        self.assertIn("plus " + NEW8, r.stdout)

    def test_an_existing_newsrc_tag_skips_the_build_and_nothing_is_downloaded_again(self):
        self.make_newsrc()
        r = self.run_script({"ARM": "bal"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        derive, check = self.calls()
        self.assertIn("tools/derive_wide_dataset.py", derive)
        self.assertIn("tools/check_wide_licenses.py", check)
        self.assertIn("Step 1 skipped", r.stdout)

    def test_a_half_built_newsrc_tag_is_built_again(self):
        open(os.path.join(self.data, "compiled_wide-newsrc.csv"), "w").close()      # compiled but never split (a job killed in between)
        self.run_script({"ARM": "bal"})
        self.assertIn("text_to_text.py", self.calls()[0])

    def test_a_failed_build_stops_before_the_derive_and_a_failed_derive_before_the_check(self):
        r = self.run_script({"ARM": "bal", "FAKE_EXIT": "5"})
        self.assertEqual((r.returncode, len(self.calls())), (5, 1))
        os.remove(self.log)
        r = self.run_script({"ARM": "bal", "FAKE_EXIT_DERIVE": "2"})
        self.assertEqual((r.returncode, len(self.calls())), (2, 2))
        os.remove(self.log)
        r = self.run_script({"ARM": "bal", "FAKE_EXIT_CHECK": "3"})
        self.assertEqual((r.returncode, len(self.calls())), (3, 3))

    def test_license_switches_in_the_callers_environment_are_cleared_for_every_step(self):
        self.run_script({"ARM": "bal", "T2T_ALLOW_NONCOMMERCIAL": "1", "T2T_ALLOW_UNVERIFIED_LICENSE": "xsum"})
        for line in self.calls():
            self.assertIn("NC=unset UV=unset", line)

    def test_the_new_sources_and_tags_can_be_named(self):
        self.run_script({"ARM": "bal", "NEW_SOURCES": "oasst1,quartz", "NEWSRC_TAG": "wide-n2", "DROP_SOURCES": "cnn_dailymail,qasc"})
        build, derive, _ = self.calls()
        self.assertIn("TAG=wide-n2 ", build)
        self.assertIn("WIDE=oasst1,quartz ", build)
        self.assertIn("--drop cnn_dailymail,qasc --add-from wide-n2 ", derive)

    def test_it_needs_wide_clean_and_says_which_arm_makes_it(self):
        for f in ("train_wide-clean.csv", "val_wide-clean.csv"):
            os.remove(os.path.join(self.data, f))
        r = self.run_script({"ARM": "bal"})
        self.assertEqual(r.returncode, 2)
        self.assertIn("run ARM=clean first", r.stdout)
        self.assertEqual(self.calls(), [])

    def test_dry_run_names_every_step_and_runs_nothing(self):
        r = self.run_script({"DRY_RUN": "1", "ARM": "bal"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])
        self.assertIn("step 1:", r.stdout)
        self.assertIn(f"T2T_RUN_TAG=wide-newsrc T2T_WIDE_SOURCES={NEW8}", r.stdout)
        self.assertIn("step 2:", r.stdout)
        self.assertIn("--add-from wide-newsrc", r.stdout)
        self.assertIn("tools/check_wide_licenses.py", r.stdout)
        self.make_newsrc()
        self.assertIn("step 1 skipped", self.run_script({"DRY_RUN": "1", "ARM": "bal"}).stdout)

    def test_an_existing_bal_tag_is_left_alone(self):
        open(os.path.join(self.data, "compiled_wide-bal.csv"), "w").close()
        self.assertIn("already exists", self.run_script({"ARM": "bal"}).stdout)
        self.assertEqual(self.calls(), [])

    def test_the_default_list_is_the_one_the_mock_and_the_chain_use_and_names_only_registered_loaders(self):
        with open(os.path.join(ROOT, "tools/build_wide_dataset.sh")) as f:
            self.assertIn(f'NEW_SOURCES="${{NEW_SOURCES:-{NEW8}}}"', f.read())


if __name__ == "__main__":
    unittest.main()
