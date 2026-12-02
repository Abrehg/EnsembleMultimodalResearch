"""
Tests for R2T_MIX=v2 in reasoning_to_text.py (CHANGELOG_reasoning_to_text.md Round 7): the phases, sources, tiers and progress files of the v2 mixes, the reward
branches of the new sources, the data path through the script's own entry points (ensure_dataset_ready, load_rows, phase_train_rows, replay), the speed knobs and the
full-size switch, and two real train() runs on the CPU (trm_text from text rows; vae_image over the image stage's store). The module's constants are read from the
environment at import, so each scenario runs in a child process with its own environment; the Hub, the OCR stage's DocVQA folder and the image stage's store are the
fakes of test_r2t_data.py / test_img2t_data.py in temporary folders. Defaults (no R2T_MIX) are checked too.
    <environment with torch, pillow, pyarrow, datasets, sentencepiece> test_reasoning_v2.py -v
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _real_state():
    w = os.path.join(ROOT, "weights")
    files = sorted(f for f in os.listdir(w) if f.startswith(("img2t_", "reasoning_"))) if os.path.isdir(w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith(("image_to_text_progress", "reasoning_to_text_progress")) and n.endswith(".json")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real image / reasoning weights or progress files"


PREAMBLE = textwrap.dedent('''
    import json, os, sys
    sys.path[:0] = [{root!r}, {root!r}+'/tests', {root!r}+'/tools', {root!r}+'/training_scripts']
    import reasoning_to_text as rt
    import r2t_data as R
    import test_r2t_data as T
    import test_img2t_data as TD
    TMP = {tmp!r}
    def fake_env(**caps):
        env, hub, pages, ocr = T.make_env(TMP, **caps)
        env.mix = rt.MIX                       # the production env (rt.v2_env) carries the mix; the fake one must too (v3 phases)
        rt._V2_ENV["env"] = env
        return env
    def small_model(**extra):
        rt.HYPERPARAMS["epochs"] = 1
        rt.HYPERPARAMS["global"].update({{"d_model": 64, "image_size": 32, "half_precision_encoder": False, "eval_every_batches": 4, "checkpoint_every_batches": 2,
                                          "doc_image_size": 64, **extra}})
        os.makedirs(rt.STUDY_DIR, exist_ok=True)
        with open(os.path.join(rt.STUDY_DIR, "reasoning_to_text_best_hparams.json"), "w") as f:
            json.dump({{"batch_size": 2, "learning_rate": 1e-3, "weight_decay": 0.01, "warmup_steps": 0, "label_smoothing": 0.0}}, f)
''')


class Child(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r2t_v2_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def env(self, **over):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("R2T_", "IMG2T_", "T2T_", "OCR2T_"))}
        e.update({"R2T_SCRATCH_DIR": os.path.join(self.tmp, "scratch") + os.sep, "R2T_STATE_DIR": os.path.join(self.tmp, "state"),
                  "R2T_WEIGHTS_DIR": os.path.join(self.tmp, "weights"), "R2T_ALLOW_RANDOM_ENCODER": "1", "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""})
        e.update({k: str(v) for k, v in over.items()})
        return e

    def run_child(self, code, timeout=900, **env):
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        full = PREAMBLE.format(root=ROOT, tmp=self.tmp) + textwrap.dedent(code)
        return subprocess.run([sys.executable, "-c", full], capture_output=True, text=True, env=self.env(**env), timeout=timeout)

    def json_of(self, r):
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("JSON:")][-1]
        return json.loads(line[5:])


class TestConfig(Child):
    def test_defaults_are_the_original_mixes(self):
        r = self.run_child('''
            print("JSON:" + json.dumps({"mix": rt.MIX, "trm_text": rt.PHASES["trm_text"]["sources"], "stages": list(rt.PHASES["trm_text"]["stages"]),
                                        "progress": os.path.basename(rt.PROGRESS_PATH), "train_dir": os.path.basename(rt.TRAIN_DIR), "full_res": rt.FULL_RES,
                                        "image_sources": rt.IMAGE_SOURCES, "mods": sorted(rt.phase_modalities("vae_image"))}))
        ''')
        d = self.json_of(r)
        self.assertIsNone(d["mix"])
        self.assertEqual(d["trm_text"], ["logi_glue", "numinamath", "gsm8k", "truthfulqa", "commonsenseqa"])
        self.assertEqual(d["stages"], ["traj_gen", "tune", "train"])
        self.assertEqual(d["progress"], "reasoning_to_text_progress_trm_text.json")
        self.assertEqual(d["train_dir"], "train")
        self.assertFalse(d["full_res"])
        self.assertEqual(d["image_sources"], ["geoqa", "ai2d", "scienceqa", "chartqa"])
        self.assertEqual(d["mods"], ["ocr", "text", "vision"])

    def test_v2_phases_sources_stages_and_modalities(self):
        r = self.run_child('''
            out = {"mix": rt.MIX, "progress": os.path.basename(rt.PROGRESS_PATH), "train_dir": rt.TRAIN_DIR, "val_dir": rt.VAL_DIR, "phases": {}}
            for p, c in rt.PHASES.items():
                out["phases"][p] = {"sources": c["sources"], "stages": list(c["stages"]), "vae": c["vae"], "pred": c["predecessor"], "replay": list(c["replay"]),
                                    "mods": sorted(rt.phase_modalities(p)), "progress": os.path.basename(rt.phase_progress_path(p))}
            out["traj"] = {s: (s in rt.REASONING_SOURCES) for s in ("truthfulqa", "commonsenseqa", "vqav2", "textvqa", "metamath", "finqa", "clevr", "docvqa", "step_check", "eurus")}
            out["caps"] = {k: rt.HYPERPARAMS["data"][k] for k in ("openmath2_cap", "numinamath_base_cap", "numinamath_extra_cap", "metamath_cap", "rl_image_cap")}
            print("JSON:" + json.dumps(out))
        ''', R2T_MIX="v2", R2T_PHASE="vae_text")
        d = self.json_of(r)
        self.assertEqual(d["mix"], "v2")
        self.assertEqual(d["progress"], "reasoning_to_text_progress_vae_text_v2.json")
        self.assertEqual((d["train_dir"], d["val_dir"]), ("v2:vae_text:train", "v2:vae_text:val"))
        ph = d["phases"]
        self.assertEqual(set(ph), {"trm_text", "trm_ocr", "vae_text", "vae_image", "rl"})
        self.assertEqual(len(ph["trm_text"]["sources"]), 12)
        self.assertEqual(len(ph["vae_text"]["sources"]), 17)
        self.assertEqual(ph["trm_text"]["stages"], ["tune", "train"])                         # no traj_gen: the datasets' own solutions
        self.assertEqual(ph["trm_ocr"]["stages"], ["train"])
        self.assertEqual([ph[p]["vae"] for p in ("trm_text", "trm_ocr", "vae_text", "vae_image", "rl")], [False, False, True, True, True])
        self.assertEqual(ph["vae_text"]["pred"], "trm_ocr")
        self.assertEqual(ph["trm_text"]["mods"], ["text"])
        self.assertEqual(ph["trm_ocr"]["mods"], ["ocr", "text"])
        self.assertEqual(ph["vae_text"]["mods"], ["ocr", "text"])                              # replays the OCR rows
        self.assertEqual(ph["vae_image"]["mods"], ["ocr", "text", "vision"])
        self.assertTrue(all(c["progress"].endswith("_v2.json") for c in ph.values()))
        self.assertEqual(d["traj"], {"truthfulqa": False, "commonsenseqa": False, "vqav2": False, "textvqa": False, "metamath": True, "finqa": True, "clevr": True, "docvqa": True,
                                     "step_check": True, "eurus": True})
        self.assertEqual(d["caps"], {"openmath2_cap": 100000, "numinamath_base_cap": 60000, "numinamath_extra_cap": 30000, "metamath_cap": 40000, "rl_image_cap": 60000})

    def test_overrides_reach_the_v2_caps(self):
        r = self.run_child('''
            print("JSON:" + json.dumps({"cap": rt.HYPERPARAMS["data"]["openmath2_cap"], "epochs": rt.HYPERPARAMS["epochs"]}))
        ''', R2T_MIX="v2", R2T_OVERRIDES=json.dumps({"data.openmath2_cap": 123, "epochs": 3}))
        self.assertEqual(self.json_of(r), {"cap": 123, "epochs": 3})

    def test_new_reward_branches(self):
        r = self.run_child('''
            m = rt.compute_reward_metric
            out = {"math": [m("metamath", "\\\\frac{1}{2}", "0.5", "0.5"), m("openmath2", "12.0", "12", "12"), m("deepscaler", "$\\\\boxed{7}$", "7", "7"), m("aqua_rat", "C", "C", "C"),
                            m("eurus", "8", "9", "9")],
                   "tat": [m("finqa", "14.1%", "14.1%", "14.1%"), m("tat_qa", "$8.6 million", "8.6 million", "8.6 million|8.6"), m("tatdqa", "2019, 2018", "2019, 2018", "2019, 2018"),
                           m("rendered_tatqa", "9", "8", "8")],
                   "vqa": [m("vqav2", "yes", "yes", "yes|yes|yes|no"), m("textvqa", "stop", "halt", "stop|stop|halt"), m("vqav2", "maybe", "yes", "yes|yes")],
                   "exact": [m("drop", "3", "3", "3|three"), m("step_check", "yes", "yes", "yes"), m("ruletaker", "entailment", "entailment", "entailment"),
                             m("strategyqa", "false", "False", "False"), m("clevr", "3", "3", "3"), m("gqa", "Red", "red", "red")]}
            print("JSON:" + json.dumps(out))
        ''', R2T_MIX="v2")
        d = self.json_of(r)
        self.assertEqual(d["math"], [1.0, 1.0, 1.0, 1.0, 0.0])
        self.assertEqual(d["tat"], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(d["vqa"][0], 1.0)
        self.assertAlmostEqual(d["vqa"][1], 2 / 3)
        self.assertEqual(d["vqa"][2], 0.0)
        self.assertEqual(d["exact"], [1.0] * 6)

    def test_option_errors(self):
        for env, msg in (({"R2T_MIX": "v4"}, "R2T_MIX"), ({"R2T_FULL_RES": "2"}, "R2T_FULL_RES must be 0 or 1"), ({"R2T_FULL_RES_MAX_SIDE": "800"}, "without R2T_FULL_RES=1")):
            r = self.run_child('print("imported")', **env)
            self.assertNotEqual(r.returncode, 0, env)
            self.assertIn(msg, r.stderr)
        r = self.run_child('print("JSON:" + json.dumps([rt.FULL_RES, rt.FULL_RES_MAX_SIDE]))', R2T_FULL_RES="1", R2T_FULL_RES_MAX_SIDE="800")
        self.assertEqual(self.json_of(r), [True, 800])

    def test_full_res_image_tensor(self):
        r = self.run_child('''
            from PIL import Image
            shapes = [list(rt._load_image_tensor(Image.new("RGB", wh), 32).shape) for wh in ((50, 30), (400, 200))]
            print("JSON:" + json.dumps(shapes))
        ''', R2T_FULL_RES="1", R2T_FULL_RES_MAX_SIDE="100")
        self.assertEqual(self.json_of(r), [[1, 3, 30, 50], [1, 3, 50, 100]])
        r = self.run_child('''
            from PIL import Image
            print("JSON:" + json.dumps(list(rt._load_image_tensor(Image.new("RGB", (50, 30)), 32).shape)))
        ''')
        self.assertEqual(self.json_of(r), [1, 3, 32, 32])


class TestDataPath(Child):
    def test_ensure_load_replay_and_val_through_the_script(self):
        r = self.run_child('''
            env = fake_env()
            out = {}
            rt.ensure_v2_ready("trm_text"); rt.ensure_v2_ready("trm_ocr")
            for phase in ("trm_text", "vae_text"):
                rows = rt.load_rows(f"v2:{phase}:train")
                out[phase] = {"n": len(rows), "tiers": sorted({r["tier"] for r in rows}), "sources": len({r["source"] for r in rows})}
            out["val_vae"] = len(rt.load_rows("v2:vae_text:val"))
            out["val_trm"] = len(rt.load_rows("v2:trm_text:val"))
            replay = rt.replay_rows("vae_text", out["vae_text"]["n"], 0.25, 1)
            out["replay"] = {"n": len(replay), "sources": sorted({r["source"] for r in replay})}
            out["replay_images"] = all(r["image"] is not None for r in replay)
            out["trajectory_text_row"] = [r for r in rt.load_rows("v2:trm_text:train") if r["source"] == "metamath"][0]["trajectory"][:20]
            try:
                rt.replay_rows("trm_ocr", 100, 0.25, 1)
                out["trm_ocr_replay"] = "ok"
            except Exception as e:
                out["trm_ocr_replay"] = str(e)[:60]
            print("JSON:" + json.dumps(out))
        ''', R2T_MIX="v2", R2T_PHASE="vae_text")
        d = self.json_of(r)
        self.assertEqual(d["trm_text"]["tiers"], ["base"])
        self.assertEqual(d["vae_text"]["tiers"], ["base", "extra"])
        self.assertEqual(d["trm_text"]["sources"], 12)
        self.assertEqual(d["vae_text"]["sources"], 17)
        self.assertGreater(d["vae_text"]["n"], d["trm_text"]["n"])
        self.assertGreater(d["val_vae"], d["val_trm"])
        self.assertEqual(d["replay"]["n"], round(d["vae_text"]["n"] * 0.25))
        self.assertTrue(set(d["replay"]["sources"]) <= {"docvqa", "rendered_logic", "rendered_math", "tatdqa", "rendered_drop", "rendered_finqa", "rendered_tatqa", "step_check"})
        self.assertTrue(d["replay_images"])
        self.assertTrue(d["trajectory_text_row"])
        self.assertEqual(d["trm_ocr_replay"], "ok")                       # trm_ocr replays trm_text, which is built

    def test_a_missing_replay_build_is_an_error(self):
        r = self.run_child('''
            env = fake_env()
            try:
                rt.replay_rows("vae_text", 100, 0.25, 1)
                print("JSON:" + json.dumps("no error"))
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_MIX="v2", R2T_PHASE="vae_text")
        self.assertIn("no finished v2 build", self.json_of(r))

    def test_the_image_phase_needs_the_image_stage_store(self):
        r = self.run_child('''
            env = fake_env()
            try:
                rt.ensure_v2_ready("vae_image")
                print("JSON:" + json.dumps("no error"))
            except RuntimeError as e:
                print("JSON:" + json.dumps(str(e)))
        ''', R2T_MIX="v2", R2T_PHASE="vae_image")
        self.assertIn("set IMG2T_SOURCES", self.json_of(r))

    def test_traj_gen_is_a_noop_under_v2(self):
        r = self.run_child('''
            rt.generate_trajectories("cpu")
            print("JSON:" + json.dumps("done"))
        ''', R2T_MIX="v2")
        self.assertEqual(self.json_of(r), "done")
        self.assertIn("no Qwen trajectories", r.stdout)

    def test_the_progress_guard_names_are_separate_from_v1(self):
        r = self.run_child('''
            print("JSON:" + json.dumps([os.path.basename(rt.phase_progress_path(p)) for p in ("trm_text", "rl")]))
        ''', R2T_MIX="v2")
        self.assertEqual(self.json_of(r), ["reasoning_to_text_progress_trm_text_v2.json", "reasoning_to_text_progress_rl_v2.json"])


class TestTrain(Child):
    def test_trm_text_trains_on_the_v2_text_rows(self):
        r = self.run_child('''
            env = fake_env(numinamath_base_cap=10, metamath_cap=8, openmath2_cap=8, ruletaker_cap=8, drop_cap=8)
            small_model()
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=False)
            print("JSON:" + json.dumps(sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_trm_text_"))[:3]))
        ''', R2T_MIX="v2", R2T_PHASE="trm_text", R2T_CKPT_EVERY="3", R2T_EVAL_EVERY="4", R2T_REPLAY="0")
        files = self.json_of(r)
        self.assertTrue(files)
        out = r.stdout
        self.assertIn("mix v2 | image input: 32 x 32 squash | checkpoint every 3 step(s), evaluation every 4 step(s)", out)
        self.assertRegex(out, r"\[epoch 0\] trained \d+ rows per rank in [\d.]+ min \([\d.]+ rows/s per rank")
        self.assertRegex(out, r"\[data\] train rows: \d+ own \+ 0 replay")
        self.assertIn("[reward-sample]", out)

    def test_rl_builds_its_own_text_sets_and_trains_on_the_mixed_pool(self):
        """The mock of 2026-11-10 found that the rl stage never built its RL text sets (the original rl reuses vae_image's data): without the launcher's --prepare_data_only step it
        stopped with 'holds no finished v2 build'. Here reasoning_rl is called with nothing but the image store and the replay phases built."""
        r = self.run_child('''
            env = fake_env()
            world = TD.World(os.path.join(TMP, "world"), sources=list(R.IMAGE_SOURCES_V2), cap=4, val_cap=2, extra=2)
            world.build()
            env.img = (world.ext_dir, world.mode)
            rt.ensure_v2_ready("trm_text"); rt.ensure_v2_ready("trm_ocr")
            assert not R.folder_done(env, "rl_text")
            small_model()
            rt.HYPERPARAMS["rl"].update({"iters": 2, "batch_size": 2})
            rt.reasoning_rl("cpu")
            print("JSON:" + json.dumps({"rl_text_built": R.folder_done(env, "rl_text"),
                                        "weights": sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_rl_"))[:2]}))
        ''', R2T_MIX="v2", R2T_PHASE="rl", R2T_COLD_START="1", R2T_FULL_RES="1")
        d = self.json_of(r)
        self.assertTrue(d["rl_text_built"])
        self.assertTrue(d["weights"])
        self.assertRegex(r.stdout, r"\[rl\] iter 2/2|reasoning_rl")
        self.assertIn("[reasoning] mix v2 | image input: full size", r.stdout)

    def test_vae_image_trains_on_the_image_store_base_and_extra_with_full_size_input(self):
        r = self.run_child('''
            env = fake_env()
            world = TD.World(os.path.join(TMP, "world"), sources=list(R.IMAGE_SOURCES_V2), cap=8, val_cap=4, extra=4)
            world.build()
            env.img = (world.ext_dir, world.mode)
            small_model()
            rt.ensure_dataset_ready()
            rt.train("cpu", vae_enabled=True)
            print("JSON:" + json.dumps(sorted(f for f in os.listdir(rt.WEIGHTS_DIR) if f.startswith("reasoning_vae_image_"))[:3]))
        ''', R2T_MIX="v2", R2T_PHASE="vae_image", R2T_COLD_START="1", R2T_REPLAY="0", R2T_FULL_RES="1")
        self.assertTrue(self.json_of(r))
        self.assertIn("image input: full size", r.stdout)
        self.assertRegex(r.stdout, r"\[data\] train rows: (\d+) own \+ 0 replay \| val rows: (\d+)")
        n_own = int(__import__("re").search(r"train rows: (\d+) own", r.stdout).group(1))
        self.assertGreater(n_own, 56)                                              # more than the 7 sources x 8 base rows: the extra slice is in
        for src in ("clevr", "gqa", "vqav2", "textvqa", "chartqa", "geoqa", "clevr_math"):
            self.assertIn(f"[reward-sample] {src}:", r.stdout)


if __name__ == "__main__":
    unittest.main()
