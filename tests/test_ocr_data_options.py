"""
Tests for the extended data options of the OCR stage (CHANGELOG_ocr_to_text.md, Round 6): OCR2T_DOCVQA_TRAIN (the DocVQA train split), OCR2T_CORD
(generated questions over receipts), OCR2T_RENDERED (rendered passages), OCR2T_DATA_MAX_SHARDS, the page-bytes image path, the streaming build, the
progress guard. The Hub is replaced by fake parquet shards in a temporary folder (no network); the real weights/ and progress files are compared
before and after.
    <environment with torch, datasets, pyarrow, pillow> test_ocr_data_options.py -v
"""
import csv
import io
import json
import os
os.environ.setdefault("STAGE_GATES", "off")        # CHANGELOG_stage_gates.md: tests and smokes run with random or fabricated encoders
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_TMP = tempfile.mkdtemp(prefix="ocr_ext_test_")
os.environ["OCR2T_SCRATCH_DIR"] = os.path.join(_TMP, "scratch") + os.sep
os.environ["OCR2T_STATE_DIR"] = os.path.join(_TMP, "state")
os.environ["OCR2T_WEIGHTS_DIR"] = os.path.join(_TMP, "weights")
for k in ("OCR2T_INIT_PREFIX", "OCR2T_REPLAY", "OCR2T_REPLAY_SOURCES", "OCR2T_OVERRIDES", "OCR2T_REPLAY_TAG", "OCR2T_T2T_DATA_DIR", "OCR2T_IGNORE_STAGE0_CONFIG",
          "OCR2T_DOCVQA_TRAIN", "OCR2T_CORD", "OCR2T_RENDERED", "OCR2T_RENDERED_SOURCES", "OCR2T_DATA_MAX_SHARDS"):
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


# ------------------------------------------------------------------------------------------------------------------------------------ fixtures
def png(color=(255, 255, 255), size=(40, 30)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def write_parquet(path, table):
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(table, path)


def docvqa_table(rows):
    """rows: (question, [answers], docId, ucsf_document_id, page)"""
    import pyarrow as pa
    img = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    return pa.table({
        "question": [r[0] for r in rows],
        "answers": pa.array([r[1] for r in rows], type=pa.list_(pa.string())),
        "image": pa.array([{"bytes": png((i * 7 % 255, 100, 50)), "path": None} for i, _ in enumerate(rows)], type=img),
        "docId": [r[2] for r in rows], "ucsf_document_id": [r[3] for r in rows], "ucsf_document_page_no": [r[4] for r in rows]})


def cord_table(gts):
    import pyarrow as pa
    img = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    return pa.table({"image": pa.array([{"bytes": png((9, i * 20 % 255, 9), (30, 60)), "path": None} for i, _ in enumerate(gts)], type=img),
                     "ground_truth": [json.dumps(g) for g in gts]})


def receipt(items, total="12,000", subtotal="11,000", tax="1,000", cash=None, change=None):
    gt = {"gt_parse": {"menu": items, "total": {"total_price": total}, "sub_total": {"subtotal_price": subtotal, "tax_price": tax}}}
    if cash:
        gt["gt_parse"]["total"]["cashprice"] = cash
    if change:
        gt["gt_parse"]["total"]["changeprice"] = change
    return gt


class FakeHub:
    """The shard lists and files of the two repositories, on disk; counts what was fetched."""

    def __init__(self, root):
        self.root = root
        self.files = {"lmms-lab/DocVQA": [], "naver-clova-ix/cord-v2": []}
        self.fetched = []

    def add(self, repo, name, table):
        write_parquet(os.path.join(self.root, repo.replace("/", "__"), name), table)
        self.files[repo].append(name)

    def list_shards(self, repo, folder, split):
        names = sorted(n for n in self.files[repo] if n.startswith(folder) and os.path.basename(n).startswith(split + "-"))
        if not names:
            raise RuntimeError(f"{repo}: no '{split}-*.parquet' files under '{folder}'")
        return names

    def fetch(self, repo, name):
        self.fetched.append((repo, name))
        return os.path.join(self.root, repo.replace("/", "__"), name)


def docvqa_hub(root, with_cord=False):
    hub = FakeHub(root)
    # validation: two documents (pages A-1, A-2, B-1), 5 questions
    hub.add("lmms-lab/DocVQA", "DocVQA/validation-00000-of-00001.parquet", docvqa_table([
        ("val q1", ["a1"], "10", "docA", "1"), ("val q2", ["a2", "a2b"], "10", "docA", "1"), ("val q3", ["a3"], "11", "docA", "2"),
        ("val q4", ["a4"], "12", "docB", "1"), ("val q5", ["a5"], "12", "docB", "1")]))
    # train: two shards; the second holds a page (docB, 1) that is also in validation
    hub.add("lmms-lab/DocVQA", "DocVQA/train-00000-of-00002.parquet", docvqa_table([
        ("tr q1", ["t1"], "20", "docC", "1"), ("tr q2", ["t2"], "20", "docC", "1"), ("tr q3", ["t3"], "21", "docD", "3")]))
    hub.add("lmms-lab/DocVQA", "DocVQA/train-00001-of-00002.parquet", docvqa_table([
        ("tr q4", ["t4"], "22", "docE", "1"), ("tr q5 leak", ["t5"], "12", "docB", "1"), ("", ["blank question"], "23", "docF", "1")]))
    if with_cord:
        items = [{"nm": "Tea", "price": "5,000", "cnt": "1x"}, {"nm": "Cake", "price": "7,000", "cnt": "1x"}]
        hub.add("naver-clova-ix/cord-v2", "data/train-00000-of-00002-aaa.parquet", cord_table([receipt(items, cash="20,000", change="8,000"), receipt(items[:1])]))
        hub.add("naver-clova-ix/cord-v2", "data/train-00001-of-00002-bbb.parquet", cord_table([receipt([{"nm": "Soup", "price": "9,000"}])]))
        hub.add("naver-clova-ix/cord-v2", "data/validation-00000-of-00001-ccc.parquet", cord_table([receipt(items)]))
    return hub


def text_dataset(root, tag="wide-bal", n=12):
    """train_<tag>.csv / val_<tag>.csv and the meta, with squad_v2, hotpot_qa, ruletaker, dolly_ctx (a long answer) and asqa rows."""
    os.makedirs(root, exist_ok=True)
    meta = {"wide_sources": ["squad_v2", "hotpot_qa", "ruletaker", "dolly_ctx"], "licenses": {s: {"decision": "ok"} for s in ("squad_v2", "hotpot_qa", "ruletaker", "dolly_ctx")}}
    with open(os.path.join(root, f"compiled_{tag}.meta.json"), "w") as f:
        json.dump(meta, f)
    for split, count in (("train", n), ("val", n)):
        with open(os.path.join(root, f"{split}_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["input", "target", "source", "aux"])
            w.writeheader()
            for i in range(count):
                w.writerow({"input": f"Who is number {i}? Context: Person {i} lives in town {i}. " + "Filler words go here. " * 3, "target": f"Person {i}", "source": "squad_v2", "aux": f"person {i}"})
                w.writerow({"input": f"Is it true {i}? Context: Anne is quiet {i}. Bob is kind.", "target": "entailment", "source": "ruletaker", "aux": ""})
                w.writerow({"input": f"Which magazine {i}? Context: Arthur's Magazine was first.", "target": "Arthur's Magazine", "source": "hotpot_qa", "aux": ""})
                w.writerow({"input": f"Write about {i}. Context: some context", "target": "word " * 60, "source": "dolly_ctx", "aux": ""})        # a long answer
                w.writerow({"input": f"No context here {i}", "target": "x", "source": "squad_v2", "aux": ""})                                      # no context marker
    return meta


# ------------------------------------------------------------------------------------------------------------------------------------ tests
class TestOptionParsing(unittest.TestCase):
    META = {"wide_sources": ["squad_v2", "hotpot_qa", "ruletaker", "dolly_ctx"]}

    def test_flags_are_strict(self):
        for off in (None, "", "  ", "0"):
            self.assertFalse(ocr.parse_flag("X", off))
        self.assertTrue(ocr.parse_flag("X", "1"))
        for bad in ("yes", "true", "2", "on"):
            with self.assertRaises(ValueError):
                ocr.parse_flag("X", bad)

    def test_rendered_off_and_default_sources(self):
        for off in (None, "", "0"):
            self.assertIsNone(ocr.parse_rendered(off, None, self.META, "wide-bal"))
        self.assertEqual(ocr.parse_rendered("2000", None, self.META, "wide-bal"), {"rows": 2000, "sources": ["squad_v2", "hotpot_qa", "ruletaker"]})
        self.assertEqual(ocr.parse_rendered("50", "ruletaker, squad_v2", self.META, "wide-bal")["sources"], ["ruletaker", "squad_v2"])

    def test_rendered_bad_values_raise(self):
        for rows in ("x", "-3", "1.5"):
            with self.assertRaises(ValueError):
                ocr.parse_rendered(rows, None, self.META, "t")
        for sources in ("dolly_ctx", "asqa", "squad_v2,squad_v2", ",", "nonsense"):
            with self.assertRaises(ValueError, msg=sources):
                ocr.parse_rendered("10", sources, self.META, "t")
        with self.assertRaises(ValueError):                 # the text dataset does not have the sources (the untagged 'long' dataset records none)
            ocr.parse_rendered("10", None, {}, "long")

    def test_max_shards(self):
        self.assertIsNone(ocr.parse_max_shards(None, True))
        self.assertIsNone(ocr.parse_max_shards("", False))
        self.assertEqual(ocr.parse_max_shards("2", True), 2)
        for bad in ("0", "-1", "x"):
            with self.assertRaises(ValueError):
                ocr.parse_max_shards(bad, True)
        with self.assertRaises(ValueError):                 # a debugging limit without an option would silently do nothing
            ocr.parse_max_shards("1", False)

    def test_every_combination_has_its_own_folder_name(self):
        rendered = {"rows": 2000, "sources": ["squad_v2", "ruletaker"]}
        slugs = set()
        for dv in (False, True):
            for cord in (False, True):
                for r in (None, rendered):
                    if not (dv or cord or r):
                        continue
                    slugs.add(ocr.data_slug(ocr.data_mode_record(dv, cord, r, "wide-bal", None)))
        self.assertEqual(len(slugs), 7)
        for s in slugs:
            self.assertRegex(s, r"^[A-Za-z0-9._+-]+(_[A-Za-z0-9._+-]+)*$")
        a = ocr.data_slug(ocr.data_mode_record(True, False, None, "t", None))
        self.assertNotEqual(a, ocr.data_slug(ocr.data_mode_record(True, False, None, "t", 1)))
        self.assertIn("shards1", ocr.data_slug(ocr.data_mode_record(True, False, None, "t", 1)))
        self.assertNotEqual(ocr.data_slug(ocr.data_mode_record(False, False, rendered, "wide-bal", None)), ocr.data_slug(ocr.data_mode_record(False, False, rendered, "wide-full", None)))


class TestDefaultsAndEnvironment(unittest.TestCase):
    def run_module(self, env_extra, code="import ocr_to_text as o; print(o.EXT_MODE, o.TRAIN_DIR, o.VAL_DIR)"):
        env = {k: v for k, v in os.environ.items() if not k.startswith("OCR2T_")}
        env.update({"OCR2T_SCRATCH_DIR": os.path.join(_TMP, "sub") + os.sep, "OCR2T_STATE_DIR": os.path.join(_TMP, "substate"), "OCR2T_WEIGHTS_DIR": os.path.join(_TMP, "subw")})
        env.update(env_extra)
        return subprocess.run([sys.executable, "-c", f"import sys; sys.path[:0] = [{ROOT!r}, {ROOT!r}+'/tests', {ROOT!r}+'/tools', {ROOT!r}+'/training_scripts']; {code}"], env=env, capture_output=True, text=True, cwd=_TMP)

    def test_with_no_option_the_data_folders_are_the_old_ones(self):
        self.assertFalse(ocr.EXT_MODE)
        self.assertIsNone(ocr.DATA_MODE)
        self.assertTrue(ocr.TRAIN_DIR.endswith(os.path.join("ocr_to_text_data", "train")))
        self.assertTrue(ocr.VAL_DIR.endswith(os.path.join("ocr_to_text_data", "val")))
        self.assertTrue(ocr.COMPILED_DIR.endswith(os.path.join("ocr_to_text_data", "compiled")))

    def test_an_option_moves_training_and_validation_to_a_folder_of_its_own(self):
        out = self.run_module({"OCR2T_DOCVQA_TRAIN": "1"})
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        flag, train, val = out.stdout.split()
        self.assertEqual(flag, "True")
        self.assertIn(os.path.join("ocr_to_text_data", "ext_dvqa-train"), train)
        self.assertTrue(train.endswith("train") and val.endswith("val"))
        self.assertTrue(os.path.basename(os.path.dirname(train)).startswith("ext_dvqa-train"))
        self.assertEqual(os.path.dirname(train), os.path.dirname(val))

    def test_a_typo_in_an_option_stops_the_import(self):
        for env in ({"OCR2T_DOCVQA_TRAIN": "yes"}, {"OCR2T_CORD": "2"}, {"OCR2T_RENDERED": "many"}, {"OCR2T_DATA_MAX_SHARDS": "1"}):
            out = self.run_module(env)
            self.assertNotEqual(out.returncode, 0, env)
            self.assertIn("ValueError", out.stderr)

    def test_rendered_needs_a_text_dataset_that_has_the_sources(self):
        out = self.run_module({"OCR2T_RENDERED": "100", "OCR2T_REPLAY_TAG": "long"})
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("OCR2T_RENDERED_SOURCES", out.stderr)
        t2t = os.path.join(_TMP, "t2t_for_env")
        text_dataset(t2t, tag="wide-bal", n=2)
        ok = self.run_module({"OCR2T_RENDERED": "100", "OCR2T_REPLAY_TAG": "wide-bal", "OCR2T_T2T_DATA_DIR": t2t})
        self.assertEqual(ok.returncode, 0, ok.stderr[-500:])


class TestPageBytes(unittest.TestCase):
    def test_bytes_and_pil_give_the_same_tensor(self):
        from PIL import Image
        data = png((10, 200, 30), (50, 20))
        a = ocr._load_doc_image_tensor(Image.open(io.BytesIO(data)), 64)
        b = ocr._load_doc_image_tensor({"bytes": data, "path": None}, 64)
        self.assertEqual(tuple(a.shape), (1, 3, 64, 64))
        self.assertTrue(torch.equal(a, b))

    def test_a_row_with_bytes_gives_a_tensor_and_a_text_row_none(self):
        row = {"input": "q", "target": "a", "source": "docvqa", "aux": "", "image": {"bytes": png(), "path": None}}
        self.assertEqual(tuple(ocr._row_image_tensor(row, 32, torch.device("cpu")).shape), (1, 3, 32, 32))
        self.assertIsNone(ocr._row_image_tensor({**row, "image": None}, 32, torch.device("cpu")))


class TestCordQuestions(unittest.TestCase):
    def test_the_printed_strings_become_the_answers(self):
        items = [{"nm": "Tea", "price": "5,000"}, {"nm": "Cake", "price": "7,000"}]
        qs = dict(ocr.cord_questions(json.dumps(receipt(items, cash="20,000", change="8,000")), max_questions=99))
        self.assertEqual(qs["What is the total price?"], "12,000")
        self.assertEqual(qs["How much cash was paid?"], "20,000")
        self.assertEqual(qs["How much change was given?"], "8,000")
        self.assertEqual(qs["What is the subtotal?"], "11,000")
        self.assertEqual(qs["How much is the tax?"], "1,000")
        self.assertEqual(qs["What is the first item on the receipt?"], "Tea")
        self.assertEqual(qs["What is the price of Tea?"], "5,000")
        self.assertEqual(qs["What is the price of Cake?"], "7,000")

    def test_a_single_item_menu_is_a_dict_and_missing_parts_are_skipped(self):
        gt = {"gt_parse": {"menu": {"nm": "Soup", "price": "9,000"}, "total": {"total_price": "9,000"}}}
        qs = dict(ocr.cord_questions(gt, max_questions=99))
        self.assertEqual(set(qs), {"What is the total price?", "What is the first item on the receipt?", "What is the price of Soup?"})

    def test_a_repeated_item_name_has_no_price_question_and_odd_values_are_skipped(self):
        items = [{"nm": "Tea", "price": "5,000"}, {"nm": "Tea", "price": "6,000"}, {"nm": "Rice", "price": ["1", "2"]}, {"nm": "x" * 60, "price": "1"}]
        qs = dict(ocr.cord_questions(receipt(items), max_questions=99))
        self.assertFalse(any(q.startswith("What is the price of") for q in qs), qs)
        self.assertEqual(qs["What is the first item on the receipt?"], "Tea")

    def test_malformed_input_gives_nothing(self):
        for bad in ("not json", "[]", json.dumps({"gt_parse": []}), json.dumps({}), None, 5):
            self.assertEqual(ocr.cord_questions(bad), [], bad)

    def test_the_cap_is_a_seeded_subset(self):
        items = [{"nm": f"Item{i}", "price": f"{i},000"} for i in range(8)]
        gt = json.dumps(receipt(items, cash="1", change="2"))
        full = ocr.cord_questions(gt, max_questions=99)
        a, b, c = ocr.cord_questions(gt, seed=1), ocr.cord_questions(gt, seed=1), ocr.cord_questions(gt, seed=2)
        self.assertEqual(len(a), ocr.CORD_MAX_QUESTIONS)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(set(a) <= set(full))


class TestPlainHttpDownloads(unittest.TestCase):
    """Round 8: the cluster's huggingface_hub 0.34.4 + hf_xet stalled on the last byte of a 1 GB shard behind the proxy (no error, no retry)."""

    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("HF_HUB_DISABLE_XET", None)
        from huggingface_hub import constants
        saved = {k: getattr(constants, k, None) for k in ("HF_HUB_DISABLE_XET", "HF_HUB_DOWNLOAD_TIMEOUT")}
        self.addCleanup(lambda: [setattr(constants, k, v) for k, v in saved.items() if v is not None])

    def test_xet_is_disabled_and_the_read_timeout_is_raised(self):
        from huggingface_hub import constants
        constants.HF_HUB_DOWNLOAD_TIMEOUT = 10
        ocr.use_plain_http_downloads()
        self.assertEqual(os.environ["HF_HUB_DISABLE_XET"], "1")
        self.assertTrue(constants.HF_HUB_DISABLE_XET)
        self.assertEqual(constants.HF_HUB_DOWNLOAD_TIMEOUT, 60)

    def test_a_longer_timeout_already_set_is_kept(self):
        from huggingface_hub import constants
        constants.HF_HUB_DOWNLOAD_TIMEOUT = 300
        ocr.use_plain_http_downloads()
        self.assertEqual(constants.HF_HUB_DOWNLOAD_TIMEOUT, 300)

    def test_an_explicit_choice_to_use_xet_is_respected(self):
        from huggingface_hub import constants
        os.environ["HF_HUB_DISABLE_XET"] = "0"
        constants.HF_HUB_DISABLE_XET = False
        ocr.use_plain_http_downloads()
        self.assertEqual(os.environ["HF_HUB_DISABLE_XET"], "0")
        self.assertFalse(constants.HF_HUB_DISABLE_XET)

    def test_every_shard_download_forces_it_first(self):
        order = []
        with mock.patch.object(ocr, "use_plain_http_downloads", side_effect=lambda *a, **k: order.append("plain")), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=lambda **k: order.append("download") or "/x") as dl:
            self.assertEqual(ocr.fetch_shard("owner/repo", "DocVQA/train-00000-of-00001.parquet"), "/x")
        self.assertEqual(order, ["plain", "download"])
        self.assertEqual(dl.call_args.kwargs["repo_type"], "dataset")


class TestPrepareLauncher(unittest.TestCase):
    """Round 8: ocr_prepare_data.sh runs the data build as a SLURM job. Run here with a stub `python` that records what it was given."""
    SH = os.path.join(ROOT, "ocr_prepare_data.sh")

    def stub_env(self, tmp, status=0, **options):
        bindir = os.path.join(tmp, "bin")
        os.makedirs(bindir)
        record = os.path.join(tmp, "record.txt")
        with open(os.path.join(bindir, "python"), "w") as f:
            f.write("#!/bin/bash\n"
                    f"{{ echo \"ARGS: $*\"; echo \"CWD: $PWD\"; echo \"XET: $HF_HUB_DISABLE_XET\"; echo \"TIMEOUT: $HF_HUB_DOWNLOAD_TIMEOUT\"; "
                    f"echo \"PROXY: $https_proxy\"; echo \"DOCVQA: $OCR2T_DOCVQA_TRAIN CORD: $OCR2T_CORD RENDERED: $OCR2T_RENDERED\"; }} > {record}\n"
                    f"exit {status}\n")
        os.chmod(os.path.join(bindir, "python"), 0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2T_", "HF_HUB_"))}
        env.update({"PROJECT_DIR": ROOT, "ENV_BIN": bindir})
        env.update(options)
        return env, record

    def run_sh(self, env):
        import subprocess
        return subprocess.run(["bash", self.SH], env=env, capture_output=True, text=True, cwd=_TMP)

    def test_syntax_and_no_secrets(self):
        import subprocess, re
        self.assertEqual(subprocess.run(["bash", "-n", self.SH]).returncode, 0)
        text = open(self.SH).read()
        self.assertIn("No tokens or keys are used or stored here", text)
        self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{20,}|wandb_v1|api_key\s*=|--token\s+\S{8,}", text))

    def test_it_uses_the_same_environment_as_the_stage_launcher(self):
        text, stage = open(self.SH).read(), open(os.path.join(ROOT, "ocr_to_text.sh")).read()
        self.assertIn("${CONDA_ENVS:?", text)
        self.assertIn("/mulEnv/bin", text)
        self.assertIn('VENV_NAME="mulEnv"', stage)
        self.assertIn('PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"', text)
        self.assertIn("module purge", text)
        for line in ("#SBATCH --qos=dcs-48hr", "#SBATCH --gres=gpu:1", "#SBATCH --mem=48G", "#SBATCH --time=04:00:00", "#SBATCH --cpus-per-task=8"):
            self.assertIn(line, text)

    def test_without_an_option_it_refuses_and_runs_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, record = self.stub_env(tmp)
            out = self.run_sh(env)
            self.assertEqual(out.returncode, 1)
            self.assertIn("none of OCR2T_DOCVQA_TRAIN", out.stdout)
            self.assertFalse(os.path.exists(record))

    def test_with_options_it_runs_the_prepare_step_in_the_project_with_plain_http_and_the_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, record = self.stub_env(tmp, OCR2T_DOCVQA_TRAIN="1", OCR2T_CORD="1", OCR2T_RENDERED="2000")
            out = self.run_sh(env)
            self.assertEqual(out.returncode, 0, out.stdout[-300:] + out.stderr[-300:])
            got = open(record).read()
            self.assertIn("ARGS: -u ocr_to_text.py --prepare_data_only", got)
            self.assertIn(f"CWD: {os.path.realpath(ROOT)}", got.replace("/private", "") if os.path.realpath(ROOT) != ROOT else got)
            self.assertIn("XET: 1", got)
            self.assertIn("TIMEOUT: 60", got)
            self.assertIn("PROXY: http://proxy:8888", got)
            self.assertIn("DOCVQA: 1 CORD: 1 RENDERED: 2000", got)
            self.assertIn("exit status 0", out.stdout)

    def test_a_single_option_is_enough_and_the_exit_status_is_passed_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, record = self.stub_env(tmp, status=7, OCR2T_CORD="1")
            out = self.run_sh(env)
            self.assertEqual(out.returncode, 7)
            self.assertIn("exit status 7", out.stdout)

    def test_the_stage_launcher_points_to_it(self):
        self.assertIn("ocr_prepare_data.sh", open(os.path.join(ROOT, "ocr_to_text.sh")).read())


class TestShrinkPage(unittest.TestCase):
    def test_a_big_receipt_photo_gets_a_smaller_jpeg_with_the_same_proportions(self):
        from PIL import Image
        big = png((200, 30, 30), (2000, 3000))
        small = ocr.shrink_page({"bytes": big, "path": None})
        im = Image.open(io.BytesIO(small["bytes"]))
        self.assertEqual(im.format, "JPEG")
        self.assertEqual(max(im.size), ocr.CORD_MAX_SIDE)
        self.assertAlmostEqual(im.size[0] / im.size[1], 2000 / 3000, delta=0.01)
        self.assertLess(len(small["bytes"]), len(big))
        self.assertIsNone(small["path"])

    def test_a_page_already_small_keeps_its_size(self):
        from PIL import Image
        im = Image.open(io.BytesIO(ocr.shrink_page({"bytes": png(size=(300, 200)), "path": None})["bytes"]))
        self.assertEqual(im.size, (300, 200))

    def test_the_stage_reads_the_shrunk_page_like_any_other(self):
        small = ocr.shrink_page({"bytes": png((200, 30, 30), (2000, 3000)), "path": None})
        self.assertEqual(tuple(ocr._load_doc_image_tensor(small, 64).shape), (1, 3, 64, 64))

    def test_the_questions_of_one_receipt_share_one_small_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cord.parquet")
            items = [{"nm": "Tea", "price": "5,000"}, {"nm": "Cake", "price": "7,000"}]
            import pyarrow as pa
            img = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
            write_parquet(path, pa.table({"image": pa.array([{"bytes": png((9, 9, 9), (1500, 2500)), "path": None}], type=img),
                                          "ground_truth": [json.dumps(receipt(items))]}))
            rows = list(ocr.cord_rows(path, "train"))
        self.assertGreater(len(rows), 2)
        self.assertEqual(len({r["image"]["bytes"] for r in rows}), 1)
        self.assertTrue(rows[0]["image"]["bytes"][:2] == b"\xff\xd8")                 # a JPEG
        self.assertLess(len(rows[0]["image"]["bytes"]), 60000)


def a_truetype_file():
    """A real TrueType file of this machine (the first of the module's own candidates), or None."""
    return next((p for p in ocr.font_candidates() if os.path.isfile(p)), None)


class TestPageFont(unittest.TestCase):
    """Round 6, found on the cluster (job: the one-shard check): Pillow 9.4 has no sized default font, and its bitmap default cannot draw an en dash, so a real
    SQuAD passage stopped the build with a UnicodeEncodeError; the pages would have been 8 px bitmap text anyway. Pillow 12 here has a Unicode default font,
    so the old Pillow is simulated."""

    def setUp(self):
        ocr._FONT_CACHE.clear()
        self.addCleanup(ocr._FONT_CACHE.clear)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(ocr.FONT_ENV, None)

    def old_pillow(self):
        from PIL import ImageFont

        def load_default(size=None):
            if size is not None:
                raise TypeError("load_default() got an unexpected keyword argument 'size'")
            return ImageFont.load_default_imagefont()
        return mock.patch.object(ImageFont, "load_default", load_default)

    def test_the_premise_a_bitmap_font_cannot_draw_an_en_dash(self):
        from PIL import Image, ImageDraw, ImageFont
        draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        with self.assertRaises(UnicodeEncodeError):
            draw.textlength("2007 \u2013 2010", font=ImageFont.load_default_imagefont())

    @unittest.skipUnless(a_truetype_file(), "no TrueType file on this machine")
    def test_an_old_pillow_gets_a_truetype_font_and_renders_text_beyond_latin_1(self):
        from PIL import Image
        with self.old_pillow():
            page = ocr.render_page("Visitors \u2013 numbering 12.7 million \u2013 came from the \u201cEuropean\u201d continent, caf\u00e9")
        self.assertIsNotNone(page)
        im = Image.open(io.BytesIO(page["bytes"])).convert("L")
        self.assertEqual(im.size, (896, 896))
        self.assertLess(min(im.getdata()), 100)                     # dark text pixels: not a blank page
        self.assertIn(ocr.page_font(22)[1], ocr.font_candidates())

    @unittest.skipUnless(a_truetype_file(), "no TrueType file on this machine")
    def test_the_explicit_font_wins_over_everything(self):
        os.environ[ocr.FONT_ENV] = a_truetype_file()
        with self.old_pillow():
            self.assertEqual(ocr.page_font(22)[1], a_truetype_file())

    def test_a_missing_explicit_font_is_an_error_that_names_the_variable(self):
        os.environ[ocr.FONT_ENV] = os.path.join(_TMP, "no_such_font.ttf")
        with self.assertRaises(FileNotFoundError) as cm:
            ocr.page_font(22)
        self.assertIn(ocr.FONT_ENV, str(cm.exception))

    def test_no_font_at_all_fails_loudly_instead_of_drawing_bitmap_pages(self):
        with self.old_pillow(), mock.patch.object(ocr, "font_candidates", return_value=[os.path.join(_TMP, "nothing.ttf")]):
            with self.assertRaises(RuntimeError) as cm:
                ocr.page_font(22)
        self.assertIn(ocr.FONT_ENV, str(cm.exception))
        self.assertIn("DejaVuSans", str(cm.exception))

    def test_the_environments_own_fonts_folder_is_tried_first(self):
        with tempfile.TemporaryDirectory() as prefix, mock.patch.object(sys, "prefix", prefix):
            first = ocr.font_candidates()[0]
        self.assertEqual(first, os.path.join(prefix, "fonts", "DejaVuSans.ttf"))

    def test_the_build_checks_the_font_before_it_fetches_a_shard(self):
        root = tempfile.mkdtemp(dir=_TMP)
        hub = docvqa_hub(os.path.join(root, "hub"))
        mode = ocr.data_mode_record(True, False, {"rows": 4, "sources": ["squad_v2"]}, "wide-bal", None)
        out = os.path.join(root, "out", "ext_x")
        with mock.patch.object(ocr, "page_font", side_effect=RuntimeError("no TrueType font")), mock.patch("builtins.print"):
            with self.assertRaises(RuntimeError):
                ocr.build_extended_dataset(mode, os.path.join(out, "train"), os.path.join(out, "val"), t2t_dir=root, tag="wide-bal", meta={},
                                           list_shards=hub.list_shards, fetch=hub.fetch)
        self.assertEqual(hub.fetched, [])                           # nothing was downloaded

    def test_the_marker_records_the_font_when_pages_were_rendered(self):
        root = tempfile.mkdtemp(dir=_TMP)
        hub = docvqa_hub(os.path.join(root, "hub"))
        t2t = os.path.join(root, "t2t")
        meta = text_dataset(t2t, "wide-bal", n=12)
        mode = ocr.data_mode_record(True, False, {"rows": 4, "sources": ["squad_v2"]}, "wide-bal", None)
        out = os.path.join(root, "out", "ext_x")
        with mock.patch("builtins.print"):
            ocr.build_extended_dataset(mode, os.path.join(out, "train"), os.path.join(out, "val"), t2t_dir=t2t, tag="wide-bal", meta=meta,
                                       list_shards=hub.list_shards, fetch=hub.fetch)
        with open(os.path.join(out, "DONE.json")) as f:
            self.assertTrue(json.load(f)["font"])


class TestRenderedRows(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(dir=_TMP)
        self.meta = text_dataset(self.dir, "wide-bal", n=12)

    def rows(self, split, rows=5, sources=("squad_v2", "ruletaker", "hotpot_qa")):
        return list(ocr.rendered_rows(self.dir, "wide-bal", self.meta, split, {"rows": rows, "sources": list(sources)}))

    def test_the_passage_is_the_page_and_the_question_stays_text(self):
        from PIL import Image
        r = next(x for x in self.rows("train") if x["source"] == "rendered_squad_v2")
        self.assertTrue(r["input"].startswith("Who is number"))
        self.assertNotIn("Context", r["input"])
        self.assertEqual(r["target"][:6], "Person")
        img = Image.open(io.BytesIO(r["image"]["bytes"]))
        self.assertEqual(img.size, (896, 896))
        self.assertIn("person", r["aux"])               # the text dataset's alias is kept

    def test_caps_per_source_and_a_tenth_for_validation(self):
        train, val = self.rows("train", rows=5), self.rows("val", rows=20)
        for src in ("rendered_squad_v2", "rendered_ruletaker", "rendered_hotpot_qa"):
            self.assertEqual(sum(r["source"] == src for r in train), 5)
            self.assertEqual(sum(r["source"] == src for r in val), 2)

    def test_long_answers_missing_contexts_and_unfit_passages_are_skipped(self):
        self.assertEqual({r["source"] for r in self.rows("train", sources=("squad_v2", "ruletaker", "hotpot_qa"))}, {"rendered_squad_v2", "rendered_ruletaker", "rendered_hotpot_qa"})
        self.assertFalse(any(r["input"].startswith("No context") for r in self.rows("train", rows=99)))      # no marker
        self.assertFalse(any(len(r["target"].split()) > 24 for r in self.rows("train", rows=99)))
        self.assertIsNone(ocr.render_page("word " * 4000))                                                    # too long for one page
        self.assertIsNotNone(ocr.render_page("a short passage"))

    def test_a_long_answer_never_becomes_a_page_row(self):
        self.assertEqual(self.rows("train", rows=99, sources=("dolly_ctx",)), [])          # its answers are 60 words; a page answer is short

    def test_the_same_rows_come_back_every_time(self):
        a = [(r["input"], r["target"], r["doc"]) for r in self.rows("train")]
        b = [(r["input"], r["target"], r["doc"]) for r in self.rows("train")]
        self.assertEqual(a, b)

    def test_context_split(self):
        self.assertEqual(ocr.split_context("Q? Context: the passage"), ("Q?", "the passage"))
        self.assertIsNone(ocr.split_context("no marker"))
        self.assertIsNone(ocr.split_context(" Context: passage only"))


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(dir=_TMP)
        self.out = os.path.join(self.root, "out", "ext_x")
        self.train, self.val = os.path.join(self.out, "train"), os.path.join(self.out, "val")

    def build(self, hub, docvqa_train=True, cord=False, rendered=None, max_shards=None, t2t=None, meta=None):
        mode = ocr.data_mode_record(docvqa_train, cord, rendered, "wide-bal", max_shards)
        with mock.patch("builtins.print"):
            return mode, ocr.build_extended_dataset(mode, self.train, self.val, t2t_dir=t2t, tag="wide-bal", meta=meta, list_shards=hub.list_shards, fetch=hub.fetch)

    def load(self, path):
        with mock.patch.object(ocr, "EXT_MODE", True):
            return ocr.load_rows(path)

    def test_the_official_validation_split_is_the_validation_set_and_a_shared_page_leaves_training(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        _, counts = self.build(hub)
        val, train = self.load(self.val), self.load(self.train)
        self.assertEqual(sorted(r["input"] for r in val), [f"val q{i}" for i in range(1, 6)])
        self.assertEqual(sorted(r["input"] for r in train), ["tr q1", "tr q2", "tr q3", "tr q4"])      # "tr q5 leak" shares page (docB, 1) with validation; the blank question is dropped
        self.assertEqual(counts["train"]["_docvqa_skipped_page_in_validation"], 1)
        self.assertEqual(counts["val"]["docvqa"], 5)
        self.assertEqual(counts["train"]["docvqa"], 4)

    def test_rows_have_the_fields_of_the_old_dataset_and_pages_stay_bytes(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        self.build(hub)
        row = next(r for r in self.load(self.val) if r["input"] == "val q2")
        self.assertEqual(set(row), {"input", "target", "source", "aux", "image", "doc"})
        self.assertEqual((row["target"], row["aux"], row["source"], row["doc"]), ("a2", "a2|a2b", "docvqa", "10"))
        self.assertIsInstance(row["image"], dict)                       # compressed bytes, not a decoded PIL image
        self.assertTrue(row["image"]["bytes"][:4] == b"\x89PNG")
        self.assertEqual(tuple(ocr._load_doc_image_tensor(row["image"], 48).shape), (1, 3, 48, 48))

    def test_doc_side_is_stable_and_about_the_fraction(self):
        sides = [ocr.doc_side(f"doc{i}", 0.05) for i in range(4000)]
        self.assertEqual(sides, [ocr.doc_side(f"doc{i}", 0.05) for i in range(4000)])
        self.assertAlmostEqual(sides.count("val") / 4000, 0.05, delta=0.015)
        self.assertEqual({ocr.doc_side("same", 0.5) for _ in range(5)}.__len__(), 1)

    def test_the_questions_of_a_page_share_one_image_object_in_memory(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        self.build(hub)
        val = self.load(self.val)
        page10 = [r for r in val if r["doc"] == "10"]                   # "val q1" and "val q2": one page, two questions
        self.assertEqual(len(page10), 2)
        self.assertIs(page10[0]["image"], page10[1]["image"])
        other = next(r for r in val if r["doc"] == "11")
        self.assertIsNot(other["image"], page10[0]["image"])
        self.assertEqual(len({id(r["image"]) for r in val}), 3)         # three distinct pages for five questions

    def test_without_the_train_split_the_validation_split_is_divided_by_document(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"), with_cord=True)
        with mock.patch.object(ocr, "EXT_VAL_FRACTION", 0.5):
            _, counts = self.build(hub, docvqa_train=False, cord=True)
        val, train = self.load(self.val), self.load(self.train)
        docs_val = {r["doc"] for r in val if r["source"] == "docvqa"}
        docs_train = {r["doc"] for r in train if r["source"] == "docvqa"}
        self.assertFalse(docs_val & docs_train)                          # whole documents on one side
        self.assertEqual(sum(1 for r in val + train if r["source"] == "docvqa"), 5)
        self.assertFalse(any(r["input"].startswith("tr q") for r in train))   # the train shards are not read

    def test_cord_receipts_train_and_validate_on_their_own_splits(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"), with_cord=True)
        _, counts = self.build(hub, cord=True)
        cord_train = [r for r in self.load(self.train) if r["source"] == "cord"]
        cord_val = [r for r in self.load(self.val) if r["source"] == "cord"]
        self.assertTrue(cord_train and cord_val)
        self.assertEqual(counts["train"]["cord"], len(cord_train))
        self.assertTrue(all(r["doc"].startswith("cord-train-") for r in cord_train))
        self.assertTrue(all(r["doc"].startswith("cord-validation-") for r in cord_val))
        self.assertTrue(any(r["input"] == "What is the total price?" and r["target"] == "12,000" for r in cord_train))
        self.assertEqual(len({r["doc"] for r in cord_train}), 3)         # three train receipts over two shards: three distinct documents (an index per receipt, a new range per shard)

    def test_rendered_passages_are_added_from_the_text_dataset(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        t2t = os.path.join(self.root, "t2t")
        meta = text_dataset(t2t, "wide-bal", n=12)
        _, counts = self.build(hub, rendered={"rows": 4, "sources": ["squad_v2", "ruletaker"]}, t2t=t2t, meta=meta)
        train, val = self.load(self.train), self.load(self.val)
        self.assertEqual(sum(r["source"] == "rendered_squad_v2" for r in train), 4)
        self.assertEqual(sum(r["source"] == "rendered_ruletaker" for r in train), 4)
        self.assertEqual(sum(r["source"] == "rendered_squad_v2" for r in val), 1)

    def test_max_shards_reads_only_the_first_shard_of_each_split(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"), with_cord=True)
        self.build(hub, cord=True, max_shards=1)
        names = [n for _, n in hub.fetched]
        self.assertNotIn("DocVQA/train-00001-of-00002.parquet", names)
        self.assertTrue(any("train-00000-of-00002-aaa" in n for n in names))
        self.assertFalse(any("train-00001-of-00002-bbb" in n for n in names))

    def test_a_finished_build_of_the_same_mode_is_not_repeated(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        mode, first = self.build(hub)
        n = len(hub.fetched)
        _, second = self.build(hub)
        self.assertEqual(len(hub.fetched), n)
        self.assertEqual(first, second)
        self.assertTrue(ocr._ext_done(self.out, mode, self.train, self.val))

    def test_a_different_mode_or_a_missing_marker_rebuilds(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"), with_cord=True)
        self.build(hub)
        n = len(hub.fetched)
        self.build(hub, cord=True)                                       # another mode into the same folders
        self.assertGreater(len(hub.fetched), n)
        self.assertTrue(any(r["source"] == "cord" for r in self.load(self.train)))
        os.remove(os.path.join(self.out, "DONE.json"))                   # a build that died before its marker is not finished
        n = len(hub.fetched)
        self.build(hub, cord=True)
        self.assertGreater(len(hub.fetched), n)

    def test_a_leftover_partial_folder_does_not_get_in_the_way(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        os.makedirs(self.train + ".partial")
        open(os.path.join(self.train + ".partial", "junk"), "w").close()
        self.build(hub)
        self.assertFalse(os.path.exists(self.train + ".partial"))
        self.assertEqual(len(self.load(self.train)), 4)

    def test_the_build_streams_and_never_collects_pages_in_a_list(self):
        import inspect
        src = inspect.getsource(ocr.build_extended_dataset)
        self.assertIn("Dataset.from_generator", src)
        self.assertNotIn("from_list", src)
        self.assertNotIn("list(load_from_disk", src)

    def test_no_work_folder_is_left_behind(self):
        hub = docvqa_hub(os.path.join(self.root, "hub"))
        self.build(hub)
        self.assertEqual(sorted(os.listdir(self.out)), ["DONE.json", "train", "val"])


class TestWiring(unittest.TestCase):
    def test_ensure_dataset_ready_builds_the_extended_dataset_in_extended_mode_only(self):
        with mock.patch.object(ocr, "EXT_MODE", True), mock.patch.object(ocr, "DATA_MODE", {"m": 1}), \
                mock.patch.object(ocr, "build_extended_dataset") as build, mock.patch.object(ocr, "compile_dataset") as comp, mock.patch.object(ocr, "split_dataset") as split:
            ocr.ensure_dataset_ready()
        build.assert_called_once()
        self.assertEqual(build.call_args[0][0], {"m": 1})
        comp.assert_not_called()
        split.assert_not_called()
        with mock.patch.object(ocr, "build_extended_dataset") as build, mock.patch.object(ocr, "compile_dataset") as comp, mock.patch.object(ocr, "split_dataset") as split:
            ocr.ensure_dataset_ready()
        build.assert_not_called()
        comp.assert_called_once()
        split.assert_called_once()

    def test_the_default_loader_still_decodes_pages(self):
        src = open(os.path.join(ROOT, "ocr_to_text.py")).read()
        self.assertIn("if EXT_MODE:\n        from datasets import Image", src)

    def test_the_options_are_documented_in_the_launcher_and_the_module(self):
        sh = open(os.path.join(ROOT, "ocr_to_text.sh")).read()
        doc = open(os.path.join(ROOT, "ocr_to_text.py")).read()
        for name in ("OCR2T_DOCVQA_TRAIN", "OCR2T_CORD", "OCR2T_RENDERED", "OCR2T_DATA_MAX_SHARDS", "OCR2T_FONT"):
            self.assertIn(name, sh)
            self.assertIn(name, doc)


class TestDataModeGuard(unittest.TestCase):
    MODE = {"docvqa": "train+validation", "cord": True, "rendered": None, "max_shards": None}

    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(dir=_TMP), "progress.json")
        p = mock.patch.object(ocr, "PROGRESS_PATH", self.path)
        p.start()
        self.addCleanup(p.stop)

    def write(self, obj):
        with open(self.path, "w") as f:
            json.dump(obj, f)

    def read(self):
        with open(self.path) as f:
            return json.load(f)

    def test_without_options_nothing_is_written_or_checked_unless_a_mode_was_recorded(self):
        with mock.patch.object(ocr, "DATA_MODE", None):
            ocr.check_data_mode()                                          # no progress file at all
            self.assertFalse(os.path.exists(self.path))
            self.write({"completed": ["tune"]})
            ocr.check_data_mode()
            self.assertEqual(self.read(), {"completed": ["tune"]})
            self.write({"completed": [], "data_mode": self.MODE})
            with self.assertRaises(RuntimeError) as cm:
                ocr.check_data_mode()
            self.assertIn("--reset_progress", str(cm.exception))

    def test_a_fresh_run_records_its_options_and_a_resume_with_the_same_options_continues(self):
        with mock.patch.object(ocr, "DATA_MODE", self.MODE):
            ocr.check_data_mode()
            self.assertEqual(self.read()["data_mode"], self.MODE)
            self.write({"completed": ["tune"], "data_mode": self.MODE})
            ocr.check_data_mode()
            self.assertEqual(self.read()["completed"], ["tune"])

    def test_other_options_or_a_run_finished_on_plain_data_stop(self):
        with mock.patch.object(ocr, "DATA_MODE", self.MODE):
            self.write({"completed": ["tune"], "data_mode": {**self.MODE, "cord": False}})
            with self.assertRaises(RuntimeError):
                ocr.check_data_mode()
            self.write({"completed": ["tune"]})
            with self.assertRaises(RuntimeError):
                ocr.check_data_mode()

    def test_a_non_main_rank_checks_but_does_not_write(self):
        with mock.patch.object(ocr, "DATA_MODE", self.MODE):
            ocr.check_data_mode(write=False)
            self.assertFalse(os.path.exists(self.path))


if __name__ == "__main__":
    unittest.main()
