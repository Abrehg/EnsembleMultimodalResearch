"""
Tests for the phased curriculum of reasoning_to_text.py (CHANGELOG_reasoning_to_text.md, Round 1):
  trm_text -> trm_ocr -> vae_text -> vae_image -> rl, lineage and fail-fast rules, safe weight loading (a schema mismatch never
  deletes a file), the NuminaMath / GSM8K loaders, rendered OCR pages, replay, trajectory generation limits, the stage driver and the
  fixed-selector switch.

Everything runs in temporary directories (R2T_SCRATCH_DIR, R2T_STATE_DIR and R2T_WEIGHTS_DIR are set before the import), no network, no
GPU. A module-level tripwire fails the run if any real progress file or the real weights directory changes.
    ~/t2tenv/bin/python test_reasoning_phases.py -v
"""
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

_TMP = tempfile.mkdtemp(prefix="r2t_test_")
os.environ["R2T_SCRATCH_DIR"] = os.path.join(_TMP, "scratch") + os.sep
os.environ["R2T_STATE_DIR"] = os.path.join(_TMP, "state")
os.environ["R2T_WEIGHTS_DIR"] = os.path.join(_TMP, "weights")
for k in ("R2T_PHASE", "R2T_SELECTOR", "R2T_INIT_PREFIX", "R2T_COLD_START", "R2T_REPLAY", "T2T_DECODER_TOKEN_MEMORY"):
    os.environ.pop(k, None)

import reasoning_to_text as R  # noqa: E402
from models.Experts.ExpRegistry import ExpertRegistry  # noqa: E402
from models.Experts.Reasoning import ReasoningExpert, ReasoningVAE  # noqa: E402
from models.Experts.TextOutput import TextOutputExpert  # noqa: E402


def _real_state():
    """Names of the real progress files and weights, to prove the tests never touch them."""
    real_weights = os.path.join(ROOT, "weights")
    files = sorted(os.listdir(real_weights)) if os.path.isdir(real_weights) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT)
            if n.startswith(("reasoning_to_text_progress", "text_to_text_progress"))}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real progress files or weights"


class StubModule(nn.Module):
    """The store_weights / load_weights interface of the project's components, with one tiny layer."""
    def __init__(self, extra=False):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        if extra:
            self.new = nn.Linear(4, 4)

    def store_weights(self, path, filename):
        torch.save(self.state_dict(), os.path.join(path, filename))

    def load_weights(self, filepath, map_location="cpu", strict=True):
        self.load_state_dict(torch.load(filepath, map_location=map_location), strict=strict)


def wname(component, tag="best", epoch=1, loss=1.0):
    return f"{component}_{tag}_epoch_{epoch:04d}_complete_valLoss{loss:.4f}.pt"


class TempWeights(unittest.TestCase):
    def setUp(self):
        self.wdir = tempfile.mkdtemp(prefix="w_", dir=_TMP)
        self._p = mock.patch.object(R, "WEIGHTS_DIR", self.wdir)
        self._p.start()

    def tearDown(self):
        self._p.stop()


class TestPhaseDefinitions(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(R.parse_phase(None), "trm_text")
        self.assertEqual(R.parse_phase(" vae_image "), "vae_image")
        with self.assertRaises(ValueError):
            R.parse_phase("vae")
        self.assertEqual(R.parse_selector(None), "learned")
        self.assertEqual(R.parse_selector("FIXED"), "fixed")
        with self.assertRaises(ValueError):
            R.parse_selector("both")

    def test_lineage_is_the_curriculum(self):
        chain = ["trm_text", "trm_ocr", "vae_text", "vae_image", "rl"]
        self.assertEqual(list(R.PHASES), chain)
        self.assertEqual([R.PHASES[p]["predecessor"] for p in chain], [None, "trm_text", "trm_ocr", "vae_text", "vae_image"])
        self.assertEqual([R.PHASES[p]["vae"] for p in chain], [False, False, True, True, True])

    def test_stages(self):
        self.assertEqual(R.PHASES["trm_text"]["stages"], ("traj_gen", "tune", "train"))
        self.assertEqual(R.PHASES["trm_ocr"]["stages"], ("traj_gen", "train"))
        self.assertEqual(R.PHASES["vae_text"]["stages"], ("train",))

    def test_every_source_has_a_loader_and_a_class(self):
        for phase, cfg in R.PHASES.items():
            for src in cfg["sources"]:
                self.assertIn(src, R.SOURCE_LOADERS, (phase, src))
                self.assertTrue((src in R.REASONING_SOURCES) != (src in R.NO_REASONING_SOURCES), src)

    def test_vae_text_shares_the_text_data_and_rl_the_image_data(self):
        self.assertEqual(R.PHASES["vae_text"]["data_phase"], "trm_text")
        self.assertEqual(R.PHASES["rl"]["data_phase"], "vae_image")
        self.assertEqual(R.PHASES["vae_text"]["sources"], R.PHASES["trm_text"]["sources"])

    def test_modalities(self):
        self.assertEqual(R.phase_modalities("trm_text"), {"text"})
        self.assertEqual(R.phase_modalities("trm_ocr"), {"text", "ocr"})
        self.assertEqual(R.phase_modalities("vae_text"), {"text", "ocr"})            # replays OCR rows
        self.assertEqual(R.phase_modalities("vae_image"), {"text", "ocr", "vision"})
        self.assertEqual(R.phase_modalities("rl"), {"text", "ocr", "vision"})

    def test_prefixes_and_paths(self):
        self.assertEqual([R.phase_prefix(p) for p in R.PHASES],
                         ["reasoning_trm_text", "reasoning_trm_ocr", "reasoning_vae_text", "reasoning_vae_image", "reasoning_rl"])
        self.assertTrue(R.phase_progress_path("vae_text").endswith("reasoning_to_text_progress_vae_text.json"))
        self.assertTrue(R.phase_progress_path("vae_text").startswith(os.environ["R2T_STATE_DIR"]))
        self.assertEqual(os.path.basename(R.phase_data_dir("vae_text")), "trm_text")

    def test_default_phase_is_the_first_one(self):
        self.assertEqual(R.PHASE, "trm_text")
        self.assertEqual(R.STAGE_PREFIX, "reasoning_trm_text")
        self.assertTrue(R.TRAIN_DIR.endswith(os.path.join("trm_text", "train")))
        self.assertEqual(R.STAGES, ["traj_gen", "tune", "train"])

    def test_env_selects_the_phase_at_import(self):
        code = ("import sys, json; sys.path[:0] = %r\nimport reasoning_to_text as R\n"
                "print(json.dumps([R.PHASE, R.STAGE_PREFIX, R.TRAIN_DIR.split('/')[-2], R.SELECTOR, R.STAGES]))") % (
            [ROOT, os.path.join(ROOT, "models"), os.path.join(ROOT, "models", "Encoders"), os.path.join(ROOT, "models", "Experts"), os.path.join(ROOT, "training_scripts")],)
        env = dict(os.environ, R2T_PHASE="vae_text", R2T_SELECTOR="fixed")
        out = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0, out.stderr[-1500:])
        self.assertEqual(json.loads(out.stdout.strip().splitlines()[-1]),
                         ["vae_text", "reasoning_vae_text", "trm_text", "fixed", ["train"]])
        bad = subprocess.run([sys.executable, "-I", "-c", code], env=dict(os.environ, R2T_PHASE="nope"), capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("R2T_PHASE", bad.stderr)


class TestOverrides(unittest.TestCase):
    def test_dotted_keys_replace_values_with_the_right_type(self):
        import copy
        target = copy.deepcopy(R.HYPERPARAMS)
        hp = R.apply_overrides(json.dumps({"epochs": 3, "data.numinamath_cap": 50, "reward.brier_coef": 1, "rl.iters": 7,
                                           "hp.batch_size": 4, "hp.learning_rate": 1e-4}), target=target)
        self.assertEqual((target["epochs"], target["data"]["numinamath_cap"], target["rl"]["iters"]), (3, 50, 7))
        self.assertIsInstance(target["reward"]["brier_coef"], float)
        self.assertEqual(hp, {"batch_size": 4, "learning_rate": 1e-4})
        self.assertEqual(R.HYPERPARAMS["epochs"], 5)                         # the module's own table was not touched

    def test_a_cap_that_was_none_accepts_a_number(self):
        import copy
        target = copy.deepcopy(R.HYPERPARAMS)
        R.apply_overrides({"data.logi_glue_cap": 10}, target=target)
        self.assertEqual(target["data"]["logi_glue_cap"], 10)

    def test_typos_and_wrong_types_raise(self):
        for bad in ({"epoch": 3}, {"data.nope": 1}, {"hp.nope": 1}, {"epochs": "three"}, {"epochs": 2.5}, {"data": 3}, {"reward.brier_coef": True}):
            with self.assertRaises((KeyError, ValueError), msg=str(bad)):
                R.apply_overrides(bad, target=__import__("copy").deepcopy(R.HYPERPARAMS))

    def test_hp_overrides_win_over_the_tuned_file_and_the_defaults(self):
        with mock.patch.object(R, "_HP_OVERRIDES", {"batch_size": 3}):
            self.assertEqual(R.load_best_hparams()["batch_size"], 3)
        self.assertEqual(R.load_best_hparams()["batch_size"], R.HYPERPARAMS["defaults"]["batch_size"])
        self.assertIsNot(R.load_best_hparams(), R.HYPERPARAMS["defaults"])      # a copy: callers cannot change the table by accident

    def test_the_study_folder_follows_the_state_folder(self):
        self.assertTrue(R.STUDY_DIR.startswith(os.environ["R2T_STATE_DIR"]))


class TestRowsAndLoaders(unittest.TestCase):
    def test_extract_boxed(self):
        self.assertEqual(R.extract_boxed(r"so the answer is \boxed{42}."), "42")
        self.assertEqual(R.extract_boxed(r"\boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(R.extract_boxed(r"first \boxed{1} then \boxed{x^{2}+1}"), "x^{2}+1")     # the last one
        self.assertIsNone(R.extract_boxed("no box here"))
        self.assertIsNone(R.extract_boxed(r"\boxed{unclosed"))
        self.assertIsNone(R.extract_boxed(r"\boxed{}"))

    def test_input_caps_per_source(self):
        long_text = " ".join(f"w{i}" for i in range(500))
        self.assertEqual(len(R._mkrow(long_text, ["a"], "logi_glue")["input"].split()), 384)
        self.assertEqual(len(R._mkrow(long_text, ["a"], "numinamath")["input"].split()), 256)
        self.assertEqual(len(R._mkrow(long_text, ["a"], "truthfulqa")["input"].split()), 96)
        row = R._mkrow("q", ["a"], "gsm8k", trajectory="steps", traj_answer="a")
        self.assertEqual((row["trajectory"], row["traj_answer"]), ("steps", "a"))
        self.assertIsNone(R._mkrow("", ["a"], "gsm8k"))

    def test_numinamath_reservoir_boxed_target_and_own_trajectory(self):
        data = [{"problem": f"What is {i}+1?", "solution": f"We add. \\boxed{{{i + 1}}}"} for i in range(50)]
        data += [{"problem": "no box", "solution": "just text"}, {"problem": "", "solution": "x \\boxed{1}"}]
        with mock.patch("datasets.load_dataset", lambda *a, **k: iter(data)):
            rows = R.load_numinamath(10)
            again = R.load_numinamath(10)
            everything = R.load_numinamath(None)
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["input"] for r in rows], [r["input"] for r in again])        # seeded
        self.assertEqual(len(everything), 50)
        for r in rows:
            n = int(r["input"].split()[2].split("+")[0])
            self.assertEqual(r["target"], str(n + 1))
            self.assertIn("We add.", r["trajectory"])
            self.assertEqual(r["traj_answer"], r["target"])

    def test_gsm8k(self):
        data = [{"question": "Tom has 3 apples and buys 4 more. How many?", "answer": "3+4=<<3+4=7>>7\n#### 7"},
                {"question": "Big number", "answer": "x\n#### 1,234"}, {"question": "broken", "answer": "no marker"}]
        with mock.patch("datasets.load_dataset", lambda *a, **k: data):
            rows = R.load_gsm8k(None)
        self.assertEqual([r["target"] for r in rows], ["7", "1234"])
        self.assertEqual(rows[0]["trajectory"], "3+4=7")
        self.assertEqual(rows[0]["traj_answer"], "7")

    def test_rewards(self):
        self.assertEqual(R.compute_reward_metric("gsm8k", "7", "7", ""), 1.0)
        self.assertEqual(R.compute_reward_metric("gsm8k", "7.0", "7", ""), 1.0)         # numeric equality
        self.assertEqual(R.compute_reward_metric("gsm8k", "7.2", "7", ""), 0.0)         # no tolerance on exact integer answers
        self.assertEqual(R.compute_reward_metric("rendered_math", "1000", "1030", ""), 0.0)
        self.assertEqual(R.compute_reward_metric("chartqa", "1000", "1030", ""), 1.0)   # ChartQA's relaxed accuracy: 5%
        self.assertEqual(R.compute_reward_metric("docvqa", "the total", "the total", "the total|total"), 1.0)
        self.assertEqual(R.compute_reward_metric("docvqa", "nothing", "the total", "the total|total"), 0.0)


class TestRendering(unittest.TestCase):
    def test_render_page_fits_and_overflows(self):
        short = R.render_page("The cow needs the lion. If something needs the lion then it is big.", size=896)
        self.assertIsNotNone(short)
        img = R._as_pil(short)
        self.assertEqual(img.size, (896, 896))
        px = img.convert("L")
        self.assertLess(min(px.getdata()), 128)                         # some black text was drawn
        self.assertIsNone(R.render_page(" ".join(["word"] * 5000), size=896))      # does not fit: dropped

    def test_split_question(self):
        page, q = R._split_question("Context: theory: a. b. statement: c.\nQuestion: Is it true?\nOptions:\n - True\n - False")
        self.assertTrue(page.startswith("Context:") and "Question" not in page)
        self.assertTrue(q.startswith("Question: Is it true?"))
        page, q = R._split_question("just a passage")
        self.assertEqual((page, q), ("just a passage", "Answer the question about the page."))

    def test_rendered_rows_keep_labels_and_drop_unfittable_pages(self):
        src = [{"input": f"Context: fact {i}.\nQuestion: Is it?\nOptions:\n - True\n - False", "target": "True", "trajectory": "", "traj_answer": ""}
               for i in range(5)]
        src.append({"input": "Context: " + " ".join(["word"] * 6000) + "\nQuestion: Is it?", "target": "False", "trajectory": "", "traj_answer": ""})
        rows = R._render_rows(src, "rendered_logic", None, R._split_question)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["target"] == "True" and r["source"] == "rendered_logic" and r["image"]["bytes"] for r in rows))
        self.assertEqual(len(R._render_rows(src, "rendered_logic", 2, R._split_question)), 2)

    def test_row_image_tensor_modalities(self):
        page = R.render_page("hello world", size=896)
        ocr = R._row_image_tensor({"source": "rendered_math", "image": page}, 224, "cpu")
        self.assertEqual((tuple(ocr.shape), ocr.modality), ((1, 3, 896, 896), "ocr"))
        from PIL import Image
        vis = R._row_image_tensor({"source": "geoqa", "image": Image.new("RGB", (300, 200), "white")}, 224, "cpu")
        self.assertEqual((tuple(vis.shape), vis.modality), ((1, 3, 224, 224), "vision"))
        self.assertIsNone(R._row_image_tensor({"source": "gsm8k", "image": None}, 224, "cpu"))


class TestSafeWeightLoading(TempWeights):
    def save(self, module, component, tag="latest"):
        module.store_weights(self.wdir, wname(component, tag))

    def test_schema_mismatch_loads_with_strict_false_and_keeps_the_file(self):
        self.save(StubModule(extra=False), "x_combine")
        target = StubModule(extra=True)
        path, _ = R._load_weights_with_fallback(target, "x_combine", "cpu")
        self.assertIsNotNone(path)
        self.assertTrue(os.path.isfile(path))                           # NOT deleted
        self.assertTrue(torch.equal(target.lin.weight, torch.load(path)["lin.weight"]))

    def test_unexpected_keys_are_a_schema_mismatch_too(self):
        self.save(StubModule(extra=True), "x_router")
        path, _ = R._load_weights_with_fallback(StubModule(extra=False), "x_router", "cpu")
        self.assertTrue(os.path.isfile(path))

    def test_a_corrupt_file_is_deleted_and_the_next_tag_is_used(self):
        self.save(StubModule(), "x_combine", "best")
        bad = os.path.join(self.wdir, wname("x_combine", "latest", epoch=5))
        with open(bad, "wb") as f:
            f.write(b"this is not a torch checkpoint")
        good_module = StubModule()
        path, _ = R._load_weights_with_fallback(good_module, "x_combine", "cpu")
        self.assertFalse(os.path.exists(bad))
        self.assertIn("_best_", path)

    def test_an_unknown_error_is_raised_and_the_file_is_kept(self):
        class Boom(StubModule):
            def load_weights(self, *a, **k):
                raise ValueError("something nobody anticipated")
        self.save(StubModule(), "x_combine")
        with self.assertRaises(ValueError):
            R._load_weights_with_fallback(Boom(), "x_combine", "cpu")
        self.assertEqual(len(os.listdir(self.wdir)), 1)

    def test_error_classifiers(self):
        self.assertTrue(R._is_schema_mismatch(RuntimeError("Missing key(s) in state_dict: ffn_gate")))
        self.assertTrue(R._is_schema_mismatch(ValueError("Expert name/order mismatch.")))
        self.assertFalse(R._is_schema_mismatch(RuntimeError("size mismatch for weight")))
        self.assertTrue(R._looks_corrupt(EOFError()))
        self.assertTrue(R._looks_corrupt(RuntimeError("PytorchStreamReader failed reading zip archive")))
        self.assertFalse(R._looks_corrupt(RuntimeError("Missing key(s) in state_dict")))
        self.assertFalse(R._looks_corrupt(ValueError("boom")))
        self.assertTrue(R._looks_corrupt(IndexError("pop from empty list")))
        import pickle
        self.assertFalse(R._looks_corrupt(pickle.UnpicklingError("Weights only load failed. Unsupported global: numpy.core")))


def tiny_model(with_vae=False):
    torch.manual_seed(0)
    reg = ExpertRegistry(route_dim=8)
    reasoning = ReasoningExpert(d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, max_steps=2)
    if with_vae:
        reasoning.set_vae(ReasoningVAE(32))
    reg.add_expert("reasoning", reasoning)
    reg.add_expert("text_output", TextOutputExpert(vocab_size=100, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1))
    model = nn.Module()
    model.expert_registry = reg
    model.combine, model.router = StubModule(), StubModule()
    return model


class TestWarmStart(TempWeights):
    def save_phase(self, phase, model, tag="best"):
        prefix = R.phase_prefix(phase)
        model.expert_registry.store_weights(self.wdir, wname(f"{prefix}_expert_registry", tag))
        model.combine.store_weights(self.wdir, wname(f"{prefix}_combine", tag))
        model.router.store_weights(self.wdir, wname(f"{prefix}_router", tag))

    def test_first_phase_without_init_prefix_starts_from_scratch(self):
        m = tiny_model()
        with mock.patch.object(R, "INIT_PREFIX", None):
            R.warm_start_model(m, "cpu", "trm_text", 32)

    def test_first_phase_loads_text_output_combine_router_from_the_prefix(self):
        src = tiny_model()
        for comp, mod in (("text_output", src.expert_registry.get_expert("text_output")), ("combine", src.combine), ("router", src.router)):
            mod.store_weights(self.wdir, wname(f"t2t_stage2_long_l1_{comp}"))
        dst = tiny_model()
        with torch.no_grad():
            dst.combine.lin.weight.add_(5.0)
        with mock.patch.object(R, "INIT_PREFIX", "t2t_stage2_long_l1"):
            R.warm_start_model(dst, "cpu", "trm_text", 32)
        self.assertTrue(torch.equal(dst.combine.lin.weight, src.combine.lin.weight))
        self.assertTrue(torch.equal(dst.expert_registry.get_expert("text_output").output_proj.weight,
                                    src.expert_registry.get_expert("text_output").output_proj.weight))

    def test_missing_init_prefix_files_stop_the_run(self):
        with mock.patch.object(R, "INIT_PREFIX", "nothing_here"), self.assertRaises(RuntimeError) as cm:
            R.warm_start_model(tiny_model(), "cpu", "trm_text", 32)
        self.assertIn("nothing_here_text_output", str(cm.exception))

    def test_a_later_phase_needs_its_predecessor(self):
        with mock.patch.object(R, "INIT_PREFIX", None), self.assertRaises(RuntimeError) as cm:
            R.warm_start_model(tiny_model(), "cpu", "trm_ocr", 32)
        self.assertIn("R2T_PHASE=trm_text", str(cm.exception))
        with mock.patch.object(R, "COLD_START", True), mock.patch.object(R, "INIT_PREFIX", None):
            R.warm_start_model(tiny_model(), "cpu", "trm_ocr", 32)                  # allowed when asked for

    def test_a_trm_predecessor_loads_everything_without_attaching_a_vae(self):
        src = tiny_model(with_vae=False)
        self.save_phase("trm_ocr", src)
        dst = tiny_model()
        with torch.no_grad():
            dst.expert_registry.get_expert("reasoning").trm.layers[0].linear1.weight.zero_() if hasattr(
                dst.expert_registry.get_expert("reasoning").trm, "layers") else None
        with mock.patch.object(R, "INIT_PREFIX", "ignored_for_later_phases"):
            R.warm_start_model(dst, "cpu", "vae_text", 32)
        self.assertIsNone(dst.expert_registry.get_expert("reasoning").vae)            # attached later by train()
        a = dict(src.expert_registry.state_dict())
        b = dict(dst.expert_registry.state_dict())
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertTrue(torch.equal(dst.router.lin.weight, src.router.lin.weight))

    def test_a_vae_predecessor_attaches_the_vae_before_loading(self):
        src = tiny_model(with_vae=True)
        self.save_phase("vae_text", src)
        dst = tiny_model(with_vae=False)
        R.warm_start_model(dst, "cpu", "vae_image", 32)
        vae = dst.expert_registry.get_expert("reasoning").vae
        self.assertIsNotNone(vae)
        self.assertTrue(torch.equal(vae.mu_proj.weight, src.expert_registry.get_expert("reasoning").vae.mu_proj.weight))

    def test_nothing_in_the_weights_directory_is_deleted(self):
        src = tiny_model()
        self.save_phase("trm_text", src)
        before = sorted(os.listdir(self.wdir))
        R.warm_start_model(tiny_model(), "cpu", "trm_ocr", 32)
        self.assertEqual(sorted(os.listdir(self.wdir)), before)


class TestWinnerEnv(unittest.TestCase):
    def test_sets_the_decoder_environment_from_the_winner_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "stage0_winner.json")
            with open(path, "w") as f:
                json.dump({"config_env": {"T2T_DECODER_FFN_GATE": "1", "T2T_DECODER_LOGIT_CAP": 30.0, "X": None}}, f)
            env = {}
            R.apply_stage0_winner_env(path, env)
            self.assertEqual(env, {"T2T_DECODER_FFN_GATE": "1", "T2T_DECODER_LOGIT_CAP": "30.0"})
            env = {"R2T_IGNORE_STAGE0_CONFIG": "1"}
            self.assertIsNone(R.apply_stage0_winner_env(path, env))
            self.assertEqual(env, {"R2T_IGNORE_STAGE0_CONFIG": "1"})
            self.assertIsNone(R.apply_stage0_winner_env(os.path.join(d, "missing.json"), {}))


class TestDataPipeline(unittest.TestCase):
    """Compile, split, replay and trajectory generation on fake loaders, in the temporary data folder."""

    @classmethod
    def setUpClass(cls):
        def mk(source, n, traj=False):
            return lambda cfg: [R._mkrow(f"{source} question {i}", [f"a{i}"], source,
                                         trajectory=("steps" if traj else ""), traj_answer=(f"a{i}" if traj else ""))
                                for i in range(n)]

        def forbidden(name):
            def f(cfg):
                raise AssertionError(f"loader {name} must not run in the trm_text phase")
            return f
        cls.fakes = {"logi_glue": mk("logi_glue", 12), "numinamath": mk("numinamath", 10, traj=True), "gsm8k": mk("gsm8k", 8, traj=True),
                     "truthfulqa": mk("truthfulqa", 6), "commonsenseqa": mk("commonsenseqa", 6)}
        for name in R.OCR_SOURCES + R.IMAGE_SOURCES:
            cls.fakes[name] = forbidden(name)
        with mock.patch.dict(R.SOURCE_LOADERS, cls.fakes):
            R.compile_dataset()
            R.split_dataset()

    def test_only_the_phase_sources_were_compiled_and_split(self):
        train, val = R.load_rows(R.TRAIN_DIR), R.load_rows(R.VAL_DIR)
        self.assertEqual({r["source"] for r in train + val}, set(R.TEXT_SOURCES))
        self.assertEqual(len(train) + len(val), 42)
        self.assertTrue(os.path.isdir(R.COMPILED_DIR))
        self.assertIn(os.path.join("trm_text", "compiled"), R.COMPILED_DIR)

    def test_phase_train_rows_without_replay(self):
        rows, n_own, n_replay = R.phase_train_rows()
        self.assertEqual((n_own, n_replay, len(rows)), (len(R.load_rows(R.TRAIN_DIR)), 0, n_own))

    def test_replay_rows(self):
        from datasets import Dataset
        for phase, n in (("trm_ocr", 40), ("trm_text", 100)):
            rows = [R._mkrow(f"{phase} q{i}", ["a"], "logi_glue") for i in range(n)]
            for i, r in enumerate(rows):
                r["row_id"] = i
            os.makedirs(R.phase_data_dir(phase), exist_ok=True)
            if not os.path.isdir(os.path.join(R.phase_data_dir(phase), "train")) or phase == "trm_ocr":
                Dataset.from_list(rows).save_to_disk(os.path.join(R.phase_data_dir(phase), "train"))
        self.assertEqual(R.replay_rows("trm_text", 100, 0.25, 0), [])                     # the first phase replays nothing
        self.assertEqual(R.replay_rows("vae_text", 100, 0.0, 0), [])                      # fraction 0 switches it off
        got = R.replay_rows("vae_text", 20, 0.5, 0)                                       # one source: 10 rows from trm_ocr
        self.assertEqual(len(got), 10)
        self.assertTrue(all(r["input"].startswith("trm_ocr") for r in got))
        got = R.replay_rows("vae_image", 40, 0.5, 0)                                      # two sources: trm_text and trm_ocr, 10 each
        self.assertEqual(len(got), 20)
        self.assertEqual(len([r for r in got if r["input"].startswith("trm_ocr")]), 10)
        with mock.patch.object(R, "PHASE", "vae_text"), mock.patch.object(R, "REPLAY_FRACTION", 0.5):
            rows, n_own, n_replay = R.phase_train_rows()
        self.assertEqual(n_replay, int(round(n_own * 0.5)))

    def test_trajectory_generation_skips_rows_with_a_trajectory_and_honours_max_rows(self):
        calls = []

        def fake_generate(model, processor, question, image, max_new_tokens):
            calls.append(question)
            return "chain", "answer"
        jsonl = R.TRAJECTORY_JSONL
        if os.path.exists(jsonl):
            os.remove(jsonl)
        with mock.patch.object(R, "_load_qwen", lambda model_id: (object(), object())), \
                mock.patch.object(R, "_qwen_generate_trajectory", fake_generate), \
                mock.patch.dict(R.HYPERPARAMS["trajectory"], {"max_rows": 5}):
            R.generate_trajectories("cpu")
            self.assertEqual(len(calls), 5)
            R.generate_trajectories("cpu")                                                # resumes with the next five
            self.assertEqual(len(calls), 10)
            R.generate_trajectories("cpu")                                                # only 2 logi_glue rows are left
            self.assertEqual(len(calls), 12)
            R.generate_trajectories("cpu")
            self.assertEqual(len(calls), 12)
        self.assertTrue(all(q.startswith("logi_glue") for q in calls))                    # numinamath / gsm8k rows never go to Qwen
        self.assertEqual(len(set(calls)), 12)


class TestGroupAwareSplit(unittest.TestCase):
    """Logic audit of 2026-10-24: the questions of one DocVQA page, chart or diagram share an image; a row-level split put the same page in
    training and validation, so the validation loss (and the chosen checkpoint) rewarded remembering pages."""

    @staticmethod
    def page(seed):
        import numpy as np
        from PIL import Image
        return Image.fromarray(np.random.RandomState(seed).randint(0, 255, (48, 48, 3), dtype="uint8"))

    def test_the_same_image_gets_the_same_group_and_different_images_differ(self):
        a, b = R.image_group(self.page(1)), R.image_group(self.page(1))
        c = R.image_group(self.page(2))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(R.image_group(None), "")
        self.assertEqual(R.image_group({"bytes": None}), "")

    def test_a_bytes_struct_from_arrow_is_fingerprinted_like_the_image(self):
        import io
        buf = io.BytesIO()
        self.page(3).save(buf, format="PNG")
        self.assertEqual(R.image_group({"bytes": buf.getvalue()}), R.image_group(self.page(3)))

    def test_no_group_is_on_both_sides(self):
        import random
        rows = [{"input": f"q{g}-{i}", "group": f"g{g}"} for g in range(30) for i in range(4)]
        train, val = R.split_by_group(rows, 0.1, random.Random(5))
        self.assertEqual(len(train) + len(val), 120)
        self.assertEqual({r["group"] for r in train} & {r["group"] for r in val}, set())
        self.assertTrue(12 <= len(val) <= 16, len(val))

    def test_rows_without_a_group_are_split_row_by_row_as_before(self):
        import random
        rows = [{"input": f"q{i}", "group": ""} for i in range(100)]
        train, val = R.split_by_group(rows, 0.1, random.Random(5))
        self.assertEqual((len(train), len(val)), (90, 10))

    def test_deterministic_for_a_seeded_rng(self):
        import random
        rows = [{"input": f"q{g}-{i}", "group": f"g{g}"} for g in range(30) for i in range(4)]
        a = R.split_by_group(rows, 0.1, random.Random(5))
        b = R.split_by_group(rows, 0.1, random.Random(5))
        self.assertEqual([r["input"] for r in a[1]], [r["input"] for r in b[1]])

    def test_compile_tags_every_row_and_split_uses_it(self):
        src = open(os.path.join(ROOT, "reasoning_to_text.py")).read()
        self.assertIn('row["group"] = image_group(row.get("image"))', src)
        self.assertIn("split_by_group(srows, val_frac, rng)", src)


class TestStageDriver(unittest.TestCase):
    def setUp(self):
        self.state = tempfile.mkdtemp(prefix="s_", dir=_TMP)
        self.calls = []
        self.patches = [
            mock.patch.object(R, "STATE_DIR", self.state),
            mock.patch.object(R, "generate_trajectories", lambda d: self.calls.append("traj_gen")),
            mock.patch.object(R, "tune", lambda d: self.calls.append("tune")),
            mock.patch.object(R, "train", lambda d, vae_enabled, rank=0, world_size=1: self.calls.append(f"train(vae={vae_enabled})")),
            mock.patch.object(R, "reasoning_rl", lambda d, rank=0, world_size=1: self.calls.append("rl")),
            mock.patch.object(R, "init_wandb", lambda *a, **k: None),
            mock.patch.object(R, "finish_wandb", lambda *a, **k: None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def run_phase(self, phase, times=1):
        class A:
            wandb_key = "_"
        progress = os.path.join(self.state, f"reasoning_to_text_progress_{phase}.json")
        with mock.patch.object(R, "PHASE", phase), mock.patch.object(R, "PHASE_CFG", R.PHASES[phase]), \
                mock.patch.object(R, "PROGRESS_PATH", progress):
            for _ in range(times):
                R.run_stages(A, "cpu")
        return progress

    def mark_done(self, phase):
        with open(os.path.join(self.state, f"reasoning_to_text_progress_{phase}.json"), "w") as f:
            json.dump({"completed": list(R.PHASES[phase]["stages"])}, f)

    def test_first_phase_runs_one_stage_per_submission(self):
        progress = self.run_phase("trm_text", times=4)
        self.assertEqual(self.calls, ["traj_gen", "tune", "train(vae=False)"])
        self.assertEqual(json.load(open(progress))["completed"], ["traj_gen", "tune", "train"])

    def test_a_later_phase_is_refused_until_its_predecessor_finished(self):
        with self.assertRaises(RuntimeError) as cm:
            self.run_phase("trm_ocr")
        self.assertIn("R2T_PHASE=trm_text", str(cm.exception))
        self.assertEqual(self.calls, [])
        self.mark_done("trm_text")
        self.run_phase("trm_ocr", times=3)
        self.assertEqual(self.calls, ["traj_gen", "train(vae=False)"])

    def test_vae_phases_train_with_the_vae_and_the_rl_phase_runs_the_rl_stage(self):
        self.mark_done("trm_ocr")
        self.run_phase("vae_text")
        self.assertEqual(self.calls, ["train(vae=True)"])
        self.mark_done("vae_image")
        self.calls.clear()
        self.run_phase("rl")
        self.assertEqual(self.calls, ["rl"])

    def test_cold_start_overrides_the_predecessor_check(self):
        with mock.patch.object(R, "COLD_START", True):
            self.run_phase("vae_image")
        self.assertEqual(self.calls, ["traj_gen"])

    def test_predecessor_complete_reads_only_the_train_mark(self):
        self.assertTrue(R.predecessor_complete("trm_text", self.state))
        self.assertFalse(R.predecessor_complete("trm_ocr", self.state))
        with open(os.path.join(self.state, "reasoning_to_text_progress_trm_text.json"), "w") as f:
            json.dump({"completed": ["traj_gen", "tune"]}, f)
        self.assertFalse(R.predecessor_complete("trm_ocr", self.state))
        self.mark_done("trm_text")
        self.assertTrue(R.predecessor_complete("trm_ocr", self.state))


class TestFixedSelectorAndTokenMemory(unittest.TestCase):
    def test_row_needs_reasoning(self):
        text_row, reasoning_row = {"source": "truthfulqa"}, {"source": "gsm8k"}
        self.assertFalse(R.row_needs_reasoning(text_row))
        self.assertTrue(R.row_needs_reasoning(reasoning_row))
        with mock.patch.object(R, "SELECTOR", "fixed"):
            self.assertTrue(R.row_needs_reasoning(text_row))

    def test_the_selection_loss_is_off_with_the_fixed_selector(self):
        torch.manual_seed(0)
        expert = TextOutputExpert(vocab_size=32000, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1)
        reg = nn.Module()
        reg.get_expert = lambda name: expert
        state = torch.randn(1, 5, 32)
        codec = R.SpmCodec(max_len=8)
        calls = []

        def fake_selection(model, route_vec, needs):
            calls.append(1)
            return torch.zeros(())
        with mock.patch.object(R, "selection_loss", fake_selection):
            R.compute_task_loss(None, reg, state, torch.zeros(1, 8), "yes", codec, "cpu", R.HYPERPARAMS["reward"], 0.0, False)
            self.assertEqual(len(calls), 1)
            with mock.patch.object(R, "SELECTOR", "fixed"):
                R.compute_task_loss(None, reg, state, torch.zeros(1, 8), "yes", codec, "cpu", R.HYPERPARAMS["reward"], 0.0, False)
            self.assertEqual(len(calls), 1)                                               # not called again

    def test_encode_to_state_routes_the_image_to_its_encoder_and_attaches_token_memory(self):
        seen = {}

        class M:
            def encode(self, x, modality, encodings=None):
                seen.setdefault("modalities", []).append(modality)
                return (encodings or []) + [torch.randn(1, 3, 8)]

            def combine(self, encodings, return_memory=False):
                out = (torch.randn(1, 4, 8), 4, torch.ones(1, 4, dtype=torch.bool))
                return out + (torch.randn(1, 7, 8),) if return_memory else out

            def router(self, combined):
                return torch.zeros(1, 2), combined + 0.0
        ocr = torch.zeros(1, 3, 4, 4)
        ocr.modality = "ocr"
        _, state = R.encode_to_state(M(), "q", ocr)
        self.assertEqual(seen["modalities"], ["ocr", "text"])
        self.assertFalse(hasattr(state, "token_memory"))
        seen.clear()
        _, state = R.encode_to_state(M(), "q", torch.zeros(1, 3, 4, 4))
        self.assertEqual(seen["modalities"], ["vision", "text"])
        seen.clear()
        _, state = R.encode_to_state(M(), "q")
        self.assertEqual(seen["modalities"], ["text"])
        with mock.patch.object(R, "TOKEN_MEMORY", True):
            _, state = R.encode_to_state(M(), "q")
        self.assertEqual(tuple(state.token_memory.shape), (1, 7, 8))

    def test_reasoning_keeps_the_token_memory_on_the_refined_state(self):
        class Reasoner(nn.Module):
            def forward(self, state):
                return None, state * 2.0
        state = torch.ones(1, 3, 4)
        state.token_memory = torch.zeros(1, 5, 4)
        out = R._apply_reasoning(Reasoner(), state)
        self.assertTrue(torch.equal(out, state * 2.0))
        self.assertIs(out.token_memory, state.token_memory)
        plain = R._apply_reasoning(Reasoner(), torch.ones(1, 3, 4))
        self.assertFalse(hasattr(plain, "token_memory"))


if __name__ == "__main__":
    unittest.main()
