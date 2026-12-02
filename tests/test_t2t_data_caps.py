"""
Tests for the per-source input-length override and the run tag in text_to_text.py (CHANGELOG_text_to_text.md, Round 22):
  - T2T_INPUT_LEN_OVERRIDES: parse_input_len_overrides, input_len_cap, _mkrow
  - T2T_RUN_TAG: parse_run_tag, the tagged CSV / progress / checkpoint names, seed_progress
  - the compiled-CSV guard (check_compiled_caps, compile_dataset), so an override can never be silently ignored

Module-level constants are read from the environment at import, so those tests run text_to_text in a subprocess with the variables set.
    ~/t2tenv/bin/python test_t2t_data_caps.py -v
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, os.path.join(ROOT, "models", "Encoders"))
sys.path.insert(0, os.path.join(ROOT, "models", "Experts"))
sys.path.insert(0, os.path.join(ROOT, "training_scripts"))

import text_to_text as t2t  # noqa: E402


def run_child(code, env_extra, scratch):
    """Run `code` in a fresh interpreter with text_to_text imported under the given environment; returns the JSON it prints last."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("T2T_")}
    env.update({"T2T_SCRATCH_DIR": scratch, **env_extra})
    prog = "import sys, json\n" + f"sys.path[:0] = {[ROOT, os.path.join(ROOT, 'models'), os.path.join(ROOT, 'models', 'Encoders'), os.path.join(ROOT, 'models', 'Experts'), os.path.join(ROOT, 'training_scripts')]!r}\n" \
           + "import text_to_text as t2t\n" + textwrap.dedent(code)
    proc = subprocess.run([sys.executable, "-I", "-c", prog], env=env, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        raise AssertionError(f"child failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


REAL_PROGRESS = os.path.join(ROOT, "text_to_text_progress.json")
_before = None


def setUpModule():
    global _before
    _before = open(REAL_PROGRESS, "rb").read() if os.path.isfile(REAL_PROGRESS) else None


def tearDownModule():
    """Tripwire: no test here may create, change or delete the project's real progress file (an earlier draft of one did)."""
    after = open(REAL_PROGRESS, "rb").read() if os.path.isfile(REAL_PROGRESS) else None
    assert after == _before, "a test changed the project's text_to_text_progress.json"


class TestParseOverrides(unittest.TestCase):
    def test_empty_means_no_overrides(self):
        for raw in ("", "   ", None):
            self.assertEqual(t2t.parse_input_len_overrides(raw), {})

    def test_valid(self):
        self.assertEqual(t2t.parse_input_len_overrides('{"logi_glue": 384, "asqa": 200}'), {"logi_glue": 384, "asqa": 200})

    def test_bad_values_raise(self):
        for raw in ('{"logi_glue": 0}', '{"logi_glue": -5}', '{"logi_glue": 3.5}', '{"logi_glue": "384"}', '{"logi_glue": true}',
                    '[384]', '384', 'not json'):
            with self.assertRaises((ValueError, TypeError), msg=raw):   # json.JSONDecodeError is a ValueError
                t2t.parse_input_len_overrides(raw)


class TestRunTag(unittest.TestCase):
    def test_suffix(self):
        self.assertEqual(t2t.parse_run_tag(""), "")
        self.assertEqual(t2t.parse_run_tag(None), "")
        self.assertEqual(t2t.parse_run_tag("  "), "")
        self.assertEqual(t2t.parse_run_tag("long"), "_long")
        self.assertEqual(t2t.parse_run_tag("len-384"), "_len-384")

    def test_rejects_unsafe_names(self):
        for bad in ("a b", "a/b", "../x", "x" * 25, "a_b", "ü"):
            with self.assertRaises(ValueError, msg=bad):
                t2t.parse_run_tag(bad)


class TestCapsGuard(unittest.TestCase):
    def test_same_caps_pass(self):
        t2t.check_compiled_caps(t2t.LEGACY_CAPS, dict(t2t.LEGACY_CAPS), "x.csv", tagged=False)

    def test_different_caps_raise_with_hint(self):
        want = {"max_input_len": 96, "input_len_overrides": {"logi_glue": 384}}
        with self.assertRaises(RuntimeError) as cm:
            t2t.check_compiled_caps(t2t.LEGACY_CAPS, want, "x.csv", tagged=False)
        self.assertIn("T2T_RUN_TAG", str(cm.exception))
        with self.assertRaises(RuntimeError) as cm:
            t2t.check_compiled_caps(t2t.LEGACY_CAPS, want, "x_long.csv", tagged=True)
        self.assertIn("Delete", str(cm.exception))

    def test_legacy_caps_are_the_old_defaults(self):
        self.assertEqual(t2t.LEGACY_CAPS, {"max_input_len": 96, "input_len_overrides": {}})


class TestSeedProgress(unittest.TestCase):
    def test_stage2_branch_keeps_stage1(self):
        base = {"completed": ["tune", "screen", "train_stage1", "train_stage2"]}
        self.assertEqual(t2t.seed_progress(base, drop=("train_stage2",))["completed"], ["tune", "screen", "train_stage1"])

    def test_training_stages_do_not_carry_over(self):
        base = {"completed": ["tune", "screen", "train_stage1", "train_stage2"], "other": 1}
        self.assertEqual(t2t.seed_progress(base), {"completed": ["tune", "screen"], "other": 1})

    def test_empty(self):
        self.assertEqual(t2t.seed_progress({}), {"completed": []})


class TestEnvWiring(unittest.TestCase):
    """Constants and behaviour that are fixed at import time."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_defaults_are_unchanged(self):
        out = run_child("""
            print(json.dumps({"suffix": t2t.RUN_SUFFIX, "overrides": t2t.INPUT_LEN_OVERRIDES,
                              "train": t2t.TRAIN_CSV.split('/')[-1], "val": t2t.VAL_CSV.split('/')[-1],
                              "compiled": t2t.COMPILED_CSV.split('/')[-1], "progress": t2t.PROGRESS_PATH.split('/')[-1],
                              "p1": t2t.STAGE1_PREFIX, "p2": t2t.STAGE2_PREFIX,
                              "cap_logi": t2t.input_len_cap("logi_glue"), "caps": t2t.data_caps_signature()}))
        """, {}, self.tmp)
        self.assertEqual(out["suffix"], "")
        self.assertEqual(out["overrides"], {})
        self.assertEqual((out["train"], out["val"], out["compiled"]), ("train.csv", "val.csv", "compiled.csv"))
        self.assertEqual(out["progress"], "text_to_text_progress.json")
        self.assertEqual((out["p1"], out["p2"]), ("t2t_stage1", "t2t_stage2"))
        self.assertEqual(out["cap_logi"], 96)
        self.assertEqual(out["caps"], t2t.LEGACY_CAPS)

    def test_tag_and_override_wiring(self):
        out = run_child("""
            long_in = " ".join(f"w{i}" for i in range(300))
            row_logi = t2t._mkrow(long_in, "True", "logi_glue")
            row_other = t2t._mkrow(long_in, "True", "trivia_qa")
            print(json.dumps({"suffix": t2t.RUN_SUFFIX, "train": t2t.TRAIN_CSV.split('/')[-1], "meta": t2t.COMPILED_META.split('/')[-1],
                              "progress": t2t.PROGRESS_PATH.split('/')[-1], "p1": t2t.STAGE1_PREFIX, "p2": t2t.STAGE2_PREFIX,
                              "n_logi": len(row_logi["input"].split()), "n_other": len(row_other["input"].split())}))
        """, {"T2T_RUN_TAG": "long", "T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 384}'}, self.tmp)
        self.assertEqual(out["suffix"], "_long")
        self.assertEqual(out["train"], "train_long.csv")
        self.assertEqual(out["meta"], "compiled_long.meta.json")
        self.assertEqual(out["progress"], "text_to_text_progress_long.json")
        self.assertEqual((out["p1"], out["p2"]), ("t2t_stage1_long", "t2t_stage2_long"))
        self.assertEqual(out["n_logi"], 300)        # under the 384 override
        self.assertEqual(out["n_other"], 96)        # untouched sources keep the global cap

    def test_stage2_branch_names_and_progress_seeding(self):
        out = run_child("""
            import os
            real_progress_name = t2t.PROGRESS_PATH.split('/')[-1]                                  # the name the tag produces
            t2t.BASE_PROGRESS_PATH = os.path.join(t2t.DATA_DIR, "base_for_test.json")
            t2t.RUN_PROGRESS_PATH = os.path.join(t2t.DATA_DIR, "run_for_test.json")
            t2t.S1_PROGRESS_PATH = t2t.RUN_PROGRESS_PATH                                        # no stage-1 tag in this test
            t2t.PROGRESS_PATH = os.path.join(t2t.DATA_DIR, "branch_progress_for_test.json")      # never the project's real file
            for p in (t2t.BASE_PROGRESS_PATH, t2t.RUN_PROGRESS_PATH, t2t.S1_PROGRESS_PATH):
                assert p.startswith(t2t.DATA_DIR)           # never the project's real progress files
            os.makedirs(t2t.DATA_DIR, exist_ok=True)
            json.dump({"completed": ["tune", "screen", "train_stage1", "train_stage2"]}, open(t2t.BASE_PROGRESS_PATH, "w"))
            from_base = t2t.load_progress()                  # no run progress yet: stage 1 is not carried over
            json.dump({"completed": ["tune", "screen", "train_stage1"]}, open(t2t.RUN_PROGRESS_PATH, "w"))
            from_run = t2t.load_progress()                   # the run's finished stage 1 is
            print(json.dumps({"p1": t2t.STAGE1_PREFIX, "p2": t2t.STAGE2_PREFIX, "progress": real_progress_name,
                              "from_base": from_base["completed"], "from_run": from_run["completed"]}))
        """, {"T2T_RUN_TAG": "long", "T2T_STAGE2_TAG": "l2"}, self.tmp)
        self.assertEqual((out["p1"], out["p2"]), ("t2t_stage1_long", "t2t_stage2_long_l2"))
        self.assertEqual(out["progress"], "text_to_text_progress_long_l2.json")
        self.assertEqual(out["from_base"], ["tune", "screen"])
        self.assertEqual(out["from_run"], ["tune", "screen", "train_stage1"])

    def test_override_truncates_at_its_own_cap(self):
        out = run_child("""
            long_in = " ".join(f"w{i}" for i in range(300))
            print(json.dumps({"n": len(t2t._mkrow(long_in, "True", "logi_glue")["input"].split())}))
        """, {"T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 200}'}, self.tmp)
        self.assertEqual(out["n"], 200)

    def test_compile_refuses_a_csv_built_with_other_caps(self):
        """An existing legacy compiled.csv plus a new override must raise, not silently reuse the old rows."""
        os.makedirs(os.path.join(self.tmp, "text_to_text_data"))
        with open(os.path.join(self.tmp, "text_to_text_data", "compiled.csv"), "w") as f:
            f.write("input,target,source,aux\n")
        run_child("""
            print(json.dumps(t2t.compile_dataset() is None))
        """, {}, self.tmp)           # defaults: matches the legacy caps, so it returns
        with self.assertRaises(AssertionError) as cm:
            run_child("""
                t2t.compile_dataset()
                print(json.dumps("reached"))
            """, {"T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 384}'}, self.tmp)
        self.assertIn("T2T_RUN_TAG", str(cm.exception))

    def test_compile_rejects_unknown_source_name(self):
        with self.assertRaises(AssertionError) as cm:
            run_child("""
                t2t.compile_dataset()
                print(json.dumps("reached"))
            """, {"T2T_INPUT_LEN_OVERRIDES": '{"logiglue": 384}'}, self.tmp)
        self.assertIn("unknown source", str(cm.exception))

    def test_tagged_compile_writes_meta_and_progress_is_seeded(self):
        out = run_child("""
            import os
            # fake loaders: two rows per source, one over-long logi_glue row
            long_in = " ".join(f"w{i}" for i in range(300))
            def fake(source):
                return lambda cfg: [t2t._mkrow(long_in if source == "logi_glue" else "q", "a", source),
                                    t2t._mkrow("short " + source, "a", source)]
            t2t.SOURCE_LOADERS.clear()
            t2t.SOURCE_LOADERS.update({s: fake(s) for s in ("logi_glue", "trivia_qa")})
            t2t.compile_dataset()
            meta = json.load(open(t2t.COMPILED_META))
            rows = t2t.load_csv_rows(t2t.COMPILED_CSV)
            longest = max(len(r["input"].split()) for r in rows if r["source"] == "logi_glue")
            t2t.compile_dataset()    # second call: caps match, skips
            # a tagged run starts from the base progress, minus the training stages. The base file is a temporary one:
            # BASE_PROGRESS_PATH is the project's real text_to_text_progress.json by default and a test must never touch it.
            t2t.BASE_PROGRESS_PATH = os.path.join(t2t.DATA_DIR, "base_progress_for_test.json")
            # PROGRESS_PATH is the project's real tagged progress file by default; once a real "long" run exists it would be read instead
            t2t.PROGRESS_PATH = os.path.join(t2t.DATA_DIR, "progress_for_test.json")
            assert not t2t.BASE_PROGRESS_PATH.startswith(t2t.PROJECT_DIR + os.sep + "text_to_text_progress")
            json.dump({"completed": ["tune", "screen", "train_stage1"]}, open(t2t.BASE_PROGRESS_PATH, "w"))
            seeded = t2t.load_progress()
            print(json.dumps({"meta": meta, "files": sorted(os.listdir(t2t.DATA_DIR)), "longest": longest, "seeded": seeded}))
        """, {"T2T_RUN_TAG": "long", "T2T_INPUT_LEN_OVERRIDES": '{"logi_glue": 384}'}, self.tmp)
        self.assertEqual(out["meta"]["caps"], {"max_input_len": 96, "input_len_overrides": {"logi_glue": 384}})
        self.assertEqual(out["meta"]["rows"], 4)
        self.assertIn("compiled_long.csv", out["files"])
        self.assertIn("compiled_long.meta.json", out["files"])
        self.assertNotIn("compiled.csv", out["files"])          # the untagged dataset is never touched
        self.assertEqual(out["longest"], 300)
        self.assertEqual(out["seeded"]["completed"], ["tune", "screen"])


if __name__ == "__main__":
    unittest.main()
