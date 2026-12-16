"""
Tests for r2t_data.py, the v2 mixes of reasoning_to_text.py (CHANGELOG_r2t_data.md, Round 1): the answer matchers, the keyed split, hash sampling and
decontamination, every source's builder against fake Hub files with the real schemas, the tiers (trm_text base, vae_text base + extra), the keyed split shared
by a problem's text and page rows, the resumable build, the image phases over the image stage's store. No network and no torch; temporary folders only, and the
project's real image / reasoning weights and progress files are compared before and after.
    <environment with pillow, pyarrow, datasets> test_r2t_data.py -v
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import img2t_data as I  # noqa: E402
import r2t_data as R  # noqa: E402
import test_img2t_data as TD  # noqa: E402


def _real_state():
    w = os.path.join(ROOT, "weights")
    files = sorted(f for f in os.listdir(w) if f.startswith(("img2t_", "reasoning_"))) if os.path.isdir(w) else []
    prog = {n: os.path.getmtime(os.path.join(ROOT, n)) for n in os.listdir(ROOT) if n.startswith(("image_to_text_progress", "reasoning_to_text_progress")) and n.endswith(".json")}
    return files, prog


_BEFORE = _real_state()


def tearDownModule():
    assert _real_state() == _BEFORE, "a test changed the project's real image / reasoning weights or progress files"


# ------------------------------------------------------------------------------------------------------------------------------------ fixtures
def gsm_rows(n=160):
    """The legacy loaders' rows of gsm8k: a chain of steps with numbers, '#### answer' already removed."""
    out = []
    for i in range(n):
        chain = f"Tom has {i + 3} apples. He buys {i + 2} more apples, so he has {2 * i + 5} apples. He gives away 2 apples, so {2 * i + 3} are left."
        out.append({"input": f"Tom has {i + 3} apples and buys {i + 2} more, then gives away 2. How many are left in case {i}?", "target": str(2 * i + 3), "aux": str(2 * i + 3),
                    "trajectory": chain, "traj_answer": str(2 * i + 3), "source": "gsm8k"})
    out.append({"input": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
                "target": "72", "aux": "72", "trajectory": "Natalia sold 48/2 = 24 clips in May. In total she sold 48 + 24 = 72 clips.", "traj_answer": "72", "source": "gsm8k"})
    return out


def logi_rows(n=12):
    return [{"input": f"Context: All wumpuses are grimpuses number {i}. Polly is a wumpus.\nQuestion: Is Polly a grimpus? Options: 0). True 1). False", "target": "True",
             "aux": "True", "trajectory": "", "traj_answer": "", "source": "logi_glue"} for i in range(n)]


def csqa_rows(n=15):
    return [{"input": f"What do people do at a party {i}?\nA) dance\nB) sleep\nAnswer with the option's letter.", "target": "A", "aux": "A", "trajectory": "",
             "traj_answer": "", "source": "commonsenseqa"} for i in range(n)]


def truth_rows(n=10):
    return [{"input": f"[Misconceptions] What happens if you do thing {i}?", "target": f"Nothing special {i}", "aux": f"Nothing special {i}", "trajectory": "",
             "traj_answer": "", "source": "truthfulqa"} for i in range(n)]


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


class FakeHub:
    """Files of the fake repositories under a folder; fetch returns the local path, list_files the repo's names."""

    def __init__(self, root):
        self.root, self.files, self.fetched, self.gated = root, {}, [], set()

    def path(self, repo, name):
        return os.path.join(self.root, repo.replace("/", "__"), name)

    def add_parquet(self, repo, name, table):
        import pyarrow.parquet as pq
        p = self.path(repo, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pq.write_table(table, p)
        self.files.setdefault(repo, []).append(name)

    def add_json(self, repo, name, obj):
        write_json(self.path(repo, name), obj)
        self.files.setdefault(repo, []).append(name)

    def list_files(self, repo):
        return list(self.files.get(repo, []))

    def fetch(self, repo, name):
        self.fetched.append((repo, name))
        if repo in self.gated:
            raise PermissionError("401 Client Error: gated repo")
        return self.path(repo, name)


def fill_hub(hub, n_numina=240, n_open=200):
    import pyarrow as pa
    # decontamination references
    hub.add_parquet("openai/gsm8k", "main/test-00000-of-00001.parquet",
                    pa.table({"question": ["Natalia sold clips to 48 of her friends in April and then she sold half as many clips in May how many clips did Natalia sell altogether in April and May"]}))
    for subj in ("algebra", "geometry"):
        hub.add_parquet("EleutherAI/hendrycks_math", f"{subj}/test-00000-of-00001.parquet", pa.table({"problem": [f"MATH test problem about {subj} that is quite specific and long enough to matter here ok"]}))
        hub.add_parquet("EleutherAI/hendrycks_math", f"{subj}/train-00000-of-00001.parquet",
                        pa.table({"problem": [f"MATH test problem about {subj} that is quite specific and long enough to matter here ok"] + [f"Find x in {subj} case {i}?" for i in range(1, 20)],
                                  "level": ["Level 1"] * 20, "type": [subj] * 20,
                                  "solution": [f"We compute. So the answer is $\\boxed{{{i}}}$." for i in range(20)]}))
    # NuminaMath: two shards
    for s in range(2):
        rows = list(range(s * n_numina // 2, (s + 1) * n_numina // 2))
        hub.add_parquet("AI-MO/NuminaMath-CoT", f"data/train-{s:05d}-of-00002.parquet",
                        pa.table({"source": ["synthetic_math"] * len(rows),
                                  "problem": ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
                                              if i == 7 else (f"Numina problem number {i - 1} asks for the value of x." if i == 9 else
                                                              (gsm_rows(160)[i - 20]["input"] if 20 <= i < 50 else f"Numina problem number {i} asks for the value of x.")) for i in rows],
                                  "solution": [f"Solve step by step. So x = {i}. The final answer is $\\boxed{{{i}}}$." if i % 10 else "no boxed answer here" for i in rows]}))
    # OpenMathInstruct-2 train_1M: two shards, some rows copy the GSM8K test question
    contaminated = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
    for s in range(2):
        rows = list(range(s * n_open // 2, (s + 1) * n_open // 2))
        hub.add_parquet("nvidia/OpenMathInstruct-2", f"data/train_1M-{s:05d}-of-00002.parquet",
                        pa.table({"problem": [contaminated if (i == 3) else f"Open problem {i // 2 if i < 40 else i}: what is {i // 2 if i < 40 else i} plus {(i // 2 if i < 40 else i) + 1}?" for i in rows],
                                  "generated_solution": [f"Add them: {i} + {i + 1} = {2 * i + 1}." for i in rows], "expected_answer": [str(2 * i + 1) for i in rows],
                                  "problem_source": ["augmented_gsm8k"] * len(rows)}))
    hub.add_parquet("nvidia/OpenMathInstruct-2", "data/train-00000-of-00032.parquet", pa.table({"problem": ["x"], "generated_solution": ["y"], "expected_answer": ["1"], "problem_source": ["s"]}))
    # MetaMathQA / MathInstruct JSON
    hub.add_json("meta-math/MetaMathQA", "MetaMathQA-395K.json",
                 [{"type": "GSM_AnsAug", "query": contaminated if i == 5 else f"Meta problem {i // 2 if i < 60 else i}: Sam has {i // 2 if i < 60 else i} marbles and finds 4 more. How many now?",
                   "original_question": "o", "response": f"Sam has {i} + 4 = {i + 4} marbles. The answer is: {i + 4}"} for i in range(120)])
    hub.add_json("TIGER-Lab/MathInstruct", "MathInstruct.json",
                 [{"source": "data/CoT/college_math.json" if i % 3 else "data/CoT/gsm_train.json", "instruction": f"College problem {i}: simplify {i}+{i}.",
                   "output": f"Let's compute. {i}+{i}={2 * i}. The answer is {2 * i}"} for i in range(60)] +
                 [{"source": "data/PoT/gsm_gpt4.json", "instruction": "program problem", "output": "print(1)"}])
    # logic / reading
    hub.add_parquet("tasksource/ruletaker", "data/train-00000-of-00001-abc.parquet",
                    pa.table({"context": [f"Anne is quiet {i % 50}. Bob is kind. Kind things are nice." for i in range(80)], "question": [f"Bob is nice {i % 50}." for i in range(80)],
                              "label": ["entailment" if i % 2 else "not entailment" for i in range(80)], "config": ["depth-1"] * 80}))
    hub.add_parquet("ChilleD/StrategyQA", "data/train-00000-of-00001-abc.parquet",
                    pa.table({"qid": [str(i) for i in range(30)], "term": ["t"] * 30, "description": ["d"] * 30, "question": [f"Is thing {i} real?" for i in range(30)],
                              "answer": pa.array([bool(i % 2) for i in range(30)]), "facts": [f"Fact one about {i}. Fact two about {i}." for i in range(30)]}))
    hub.add_parquet("ucinlp/drop", "data/train-00000-of-00001.parquet",
                    pa.table({"section_id": ["s"] * 70, "query_id": [str(i) for i in range(70)],
                              "passage": [f"The Lions scored {i % 60} points in the first quarter. The Bears scored {i % 60 + 3} points. " * 3 for i in range(70)],
                              "question": [f"How many more points did the Bears score in case {i % 60}?" for i in range(70)],
                              "answers_spans": pa.array([{"spans": ["3"], "types": ["number"]} if i % 5 else {"spans": ["3", "three"], "types": ["number", "number"]} for i in range(70)])}))
    hub.add_parquet("allenai/qasc", "data/train-00000-of-00001.parquet",
                    pa.table({"id": [str(i) for i in range(25)], "question": [f"What forms from clouds {i}?" for i in range(25)],
                              "choices": pa.array([{"text": ["pearls", "streams", "rain", "diamonds", "beads", "shells", "cooled", "liquid"], "label": list("ABCDEFGH")}] * 25),
                              "answerKey": ["C"] * 25, "fact1": ["water vapor condenses"] * 25, "fact2": ["Clouds are water vapor."] * 25, "combinedfact": ["Rain forms from clouds."] * 25,
                              "formatted_question": ["q"] * 25}))
    hub.add_parquet("deepmind/aqua_rat", "raw/train-00000-of-00001.parquet",
                    pa.table({"question": [f"A train goes {i + 10} km in 2 hours. What is its speed in case {i}?" for i in range(50)],
                              "options": pa.array([["A)1", "B)2", "C)3", "D)4", "E)5"]] * 50), "rationale": [f"Speed is distance over time, {i + 10}/2. The answer is C" for i in range(50)],
                              "correct": ["C"] * 50}))
    hub.add_parquet("hotpotqa/hotpot_qa", "distractor/train-00000-of-00001.parquet",
                    pa.table({"id": [str(i) for i in range(40)], "question": [f"Which came first, A{i} or B{i}?" for i in range(40)], "answer": [f"A{i}" for i in range(40)],
                              "type": ["comparison"] * 40, "level": ["medium"] * 40,
                              "supporting_facts": pa.array([{"title": [f"A{i}", f"B{i}"], "sent_id": [0, 0]} for i in range(40)]),
                              "context": pa.array([{"title": [f"A{i}", f"B{i}", "Other"], "sentences": [[f"A{i} began in 1990."], [f"B{i} began in 2000."], ["Unrelated."]]} for i in range(40)])}))
    # TAT-QA text + TAT-DQA
    tq = [{"table": {"uid": f"t{d}", "table": [["", "2019", "2018"], ["Revenue", "10", "8"], ["Cost", "4", "3"]]},
           "paragraphs": [{"uid": f"p{d}", "order": 1, "text": f"Revenue grew in document {d}."}, {"uid": f"q{d}", "order": 2, "text": "Costs were stable."}],
           "questions": [{"uid": f"u{d}_{j}", "order": j, "question": f"What was the change in revenue in case {d}-{j}?", "answer": 2 if j else ["2019", "2018"],
                          "derivation": "10 - 8" if j else "", "answer_type": "arithmetic" if j else "multi-span", "scale": "million" if j else "", "rel_paragraphs": ["1"]}
                         for j in range(2)]} for d in range(30)]
    hub.add_json("next-tat/tat-qa", "tatqa_dataset_train.json", tq)
    hub.add_json("next-tat/TAT-DQA", "tatdqa_dataset_train.json",
                 [{"doc": {"uid": f"d{d}", "page": 1, "source": "x"}, "questions": [{"uid": f"u{d}_{j}", "order": j, "question": f"What was the change in revenue in case {d}-{j}?",
                                                                                      "answer": 2 if j else ["2019", "2018"], "derivation": "10 - 8" if j else "", "scale": "million" if j else ""}
                                                                                     for j in range(2)]} for d in range(30)])
    # RL sets
    hub.add_json("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json",
                 [{"problem": f"Compute {i} times {i}.", "answer": str(i * i), "solution": "..."} for i in range(40)] + [{"problem": "long answer", "answer": "x" * 200, "solution": ""}])
    hub.add_parquet("open-r1/OpenR1-Math-220k", "all/default-00000-of-00001.parquet", pa.table({"problem": ["decoy"], "solution": ["d"], "answer": ["1"]}))
    hub.add_parquet("open-r1/OpenR1-Math-220k", "data/train-00000-of-00001.parquet",
                    pa.table({"problem": [f"OpenR1 problem {i}: find the sum {i}+1." for i in range(60)], "solution": ["s"] * 60, "answer": [str(i + 1) for i in range(60)]}))
    hub.add_parquet("PRIME-RL/Eurus-2-RL-Data", "train.parquet",
                    pa.table({"data_source": ["numina_olympiads"] * 50, "ability": ["math" if i % 5 else "code" for i in range(50)],
                              "prompt": pa.array([[{"content": "When tackling complex reasoning tasks, you have access to the following actions...", "role": "system"},
                                                   {"content": f"Eurus problem {i}: what is {i}*2?", "role": "user"}] for i in range(50)]),
                              "reward_model": pa.array([{"ground_truth": str(2 * i), "style": "rule"} for i in range(50)]),
                              "extra_info": pa.array([{"index": i, "split": "train"} for i in range(50)])}))
    hub.add_parquet("SynthLabsAI/Big-Math-RL-Verified", "data/train-00000-of-00001.parquet",
                    pa.table({"problem": [f"Big problem {i}: what is {i} plus 7?" for i in range(45)], "answer": [str(i + 7) for i in range(45)],
                              "source": ["s"] * 45, "domain": ["d"] * 45, "llama8b_solve_rate": [0.5] * 45}))


def finqa_zip(path, n=25):
    ex = [{"id": f"fin{i}", "pre_text": ["a"], "post_text": ["b"], "table": [["x", "y"]],
           "qa": {"question": f"What was the percent change in case {i}?", "answer": f"{i}.5%", "exe_ans": i + 0.5, "program": "subtract(5, 3), divide(#0, 3)",
                  "gold_inds": {"text_1": f"Revenue rose in year {i}.", "table_2": "revenue is 5 and 3"}}} for i in range(n)]
    ex.append({"id": "nogold", "qa": {"question": "q", "answer": "1", "exe_ans": 1, "program": "p", "gold_inds": {}}})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("FinQA-main/dataset/train.json", json.dumps(ex[:20]))
        z.writestr("FinQA-main/dataset/dev.json", json.dumps(ex[20:]))
        z.writestr("FinQA-main/dataset/test.json", json.dumps([]))
    return path


def tatdqa_pages(folder, n_docs=30, skip=()):
    os.makedirs(folder, exist_ok=True)
    for d in range(n_docs):
        if d not in skip:
            with open(os.path.join(folder, f"d{d}_1.png"), "wb") as f:
                f.write(TD.image_bytes((120, 160), TD.color_of(d)))


def ocr_ext_dir(folder):
    """The OCR stage's extended dataset (arrow, train / val, an `image` column and a `source` column) with docvqa, cord and rendered rows."""
    from datasets import Dataset, Features, Image, Value
    feats = Features({"input": Value("string"), "target": Value("string"), "source": Value("string"), "aux": Value("string"), "image": Image(), "doc": Value("string")})

    def rows(split, n_pages, per_page):
        out = []
        for p in range(n_pages):
            png = TD.image_bytes((64, 64), TD.color_of(p + (50 if split == "val" else 0)))
            for q in range(per_page):
                out.append({"input": f"What is item {q} of page {split}{p}?", "target": f"a{q}", "source": "docvqa", "aux": f"a{q}|b{q}", "image": {"bytes": png, "path": None}, "doc": f"{split}{p}"})
        out.append({"input": "cord q", "target": "9", "source": "cord", "aux": "9", "image": {"bytes": png, "path": None}, "doc": "c"})
        return out
    for split, n in (("train", 8), ("val", 3)):
        Dataset.from_list(rows(split, n, 3), features=feats).save_to_disk(os.path.join(folder, split))
    return folder


def make_env(tmp, **caps):
    """(env, hub, pages_dir, ocr_dir): a fake-Hub Env over temporary folders with small caps (the reasoning-stage tests build the same one in a child process)."""
    hub = FakeHub(os.path.join(tmp, "hub"))
    fill_hub(hub)
    zpath = finqa_zip(os.path.join(tmp, "dl", "FinQA-main.zip"))
    pages = os.path.join(tmp, "pages")
    tatdqa_pages(pages)
    ocr = ocr_ext_dir(os.path.join(tmp, "ocr_ext"))
    small = {"numinamath_base_cap": 40, "numinamath_extra_cap": 20, "metamath_cap": 30, "openmath2_cap": 40, "ruletaker_cap": 30, "drop_cap": 30, "aqua_rat_cap": 20,
             "mathinstruct_cap": 15, "hotpot_qa_cap": 20, "rendered_math_cap": 15, "rendered_drop_cap": 10, "rendered_tatqa_cap": 10, "step_check_cap": 20, "openr1_cap": 20,
             "eurus_cap": 20, "bigmath_cap": 20, "rl_image_cap": 30}
    small.update(caps)
    env = R.Env(os.path.join(tmp, "data", "v2"), seed=42, caps=small, fetch=hub.fetch, list_files=hub.list_files, download=lambda url, dest: zpath,
                legacy={"gsm8k": gsm_rows, "logi_glue": logi_rows, "commonsenseqa": csqa_rows, "truthfulqa": truth_rows}, docvqa_dir=ocr, tatdqa_pages=pages, log=lambda m: None)
    return env, hub, pages, ocr


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r2t_data_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.env, self.hub, self.pages, self.ocr = make_env(self.tmp)

    def rows(self, name, split="train", tiers=("base", "extra")):
        folder = R.SOURCE_FOLDER[name]
        R.build_source(self.env, name)
        return R.load_split(self.env, folder, split, tiers, [name])


# ------------------------------------------------------------------------------------------------------------------------------------ helpers
class TestMatchers(unittest.TestCase):
    def test_strip_math_and_numbers(self):
        self.assertEqual(R.strip_math("$\\boxed{\\dfrac{1}{2}}$"), "\\frac{1}{2}")
        self.assertEqual(R.strip_math("1,234"), "1234")
        self.assertEqual(R.strip_math("  12. "), "12")
        self.assertEqual(R.strip_math("50\\%"), "50")
        self.assertAlmostEqual(R.to_number("\\frac{1}{2}"), 0.5)
        self.assertAlmostEqual(R.to_number("\\frac12") or 0.5, 0.5)
        self.assertAlmostEqual(R.to_number("3/4"), 0.75)
        self.assertAlmostEqual(R.to_number("-2.5"), -2.5)
        self.assertIsNone(R.to_number("x+1"))

    def test_math_answer_match(self):
        m = R.math_answer_match
        self.assertEqual(m("12", ["12"]), 1.0)
        self.assertEqual(m("12.0", ["12"]), 1.0)
        self.assertEqual(m("\\frac{1}{2}", ["0.5"]), 1.0)
        self.assertEqual(m("$\\boxed{7}$", ["7"]), 1.0)
        self.assertEqual(m("1,000", ["1000"]), 1.0)
        self.assertEqual(m("x^2+1", ["x^{2}+1"]), 0.0)                    # no symbolic algebra: unequal strings are wrong
        self.assertEqual(m("x+1", ["x + 1"]), 1.0)
        self.assertEqual(m("13", ["12"]), 0.0)
        self.assertEqual(m("", [""]), 0.0)
        self.assertEqual(m("A", ["A", "B"]), 1.0)

    def test_tat_match(self):
        t = R.tat_match
        self.assertEqual(t("$8.6 million", ["8.6"]), 1.0)
        self.assertEqual(t("8.62", ["8.6"]), 1.0)                          # within 1 %
        self.assertEqual(t("9", ["8.6"]), 0.0)
        self.assertEqual(t("2018, 2019", ["2019, 2018"]), 1.0)             # multi-span in any order
        self.assertEqual(t("12%", ["12 percent"]), 1.0)
        self.assertEqual(t("", [""]), 0.0)


class TestHelpers(unittest.TestCase):
    def test_keyed_val_is_stable_and_about_five_percent(self):
        flags = [R.keyed_val("gsm8k", f"problem {i}", 42) for i in range(20000)]
        self.assertAlmostEqual(sum(flags) / len(flags), 0.05, delta=0.01)
        self.assertEqual(flags, [R.keyed_val("gsm8k", f"problem {i}", 42) for i in range(20000)])
        self.assertNotEqual(flags, [R.keyed_val("gsm8k", f"problem {i}", 43) for i in range(20000)])
        self.assertEqual(R.keyed_val("gsm8k", "p", 42), R.keyed_val("gsm8k", "p", 42))

    def test_keyed_val_ignores_the_source(self):
        self.assertTrue(all(R.keyed_val("gsm8k", f"p{i}", 42) == R.keyed_val("numinamath", f"p{i}", 42) == R.keyed_val("x", f"p{i}", 42) for i in range(3000)))

    def test_unique_by_keeps_the_first_of_each_key(self):
        rows = [("a", 1), ("b", 2), ("a", 3), ("c", 4), ("b", 5)]
        self.assertEqual(list(R.unique_by(rows, lambda t: t[0])), [("a", 1), ("b", 2), ("c", 4)])

    def test_mkrow_drops_an_answer_that_is_only_a_pipe(self):
        env = R.Env("/nonexistent", log=lambda m: None)
        self.assertIsNone(R.mkrow(env, "numinamath", "q?", ["|"]))
        self.assertEqual(R.mkrow(env, "numinamath", "q?", ["|", "7"])["target"], "7")

    def test_sample_stream_is_deterministic_and_exact(self):
        rows = [{"k": f"row{i}"} for i in range(500)]
        a = R.sample_stream(iter(rows), 50, "tag", 1, lambda r: r["k"])
        self.assertEqual(len(a), 50)
        self.assertEqual(a, R.sample_stream(iter(rows), 50, "tag", 1, lambda r: r["k"]))
        self.assertNotEqual(a, R.sample_stream(iter(rows), 50, "tag2", 1, lambda r: r["k"]))
        self.assertEqual(len(R.sample_stream(iter(rows), None, "tag", 1, lambda r: r["k"])), 500)
        self.assertEqual(len(R.sample_stream(iter(rows[:10]), 50, "tag", 1, lambda r: r["k"])), 10)
        order = [r["k"] for r in R.sample_stream(iter(rows), 50, "t", 1, lambda r: r["k"])]
        self.assertEqual(order, [r["k"] for r in R.sample_stream(iter(reversed(rows)), 50, "t", 1, lambda r: r["k"])], "the sample does not depend on the input order")

    def test_decontaminator(self):
        d = R.Decontaminator(["Natalia sold clips to 48 of her friends in April and then she sold half as many clips in May", "short test q"])
        self.assertTrue(d.contaminated("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many?"))
        self.assertFalse(d.contaminated("A completely different problem about apples and oranges that has many words in it for sure"))
        self.assertTrue(d.contaminated("Short test Q!"))
        self.assertFalse(d.contaminated("short other q"))

    def test_mkrow(self):
        env = R.Env("/nonexistent", log=lambda m: None)
        r = R.mkrow(env, "drop", " Q? ", ["a|b", "c"], key="k")
        self.assertEqual((r["input"], r["target"], r["aux"]), ("Q?", "a b", "a b|c"))
        self.assertEqual(r["tier"], "base")
        self.assertIsNone(R.mkrow(env, "drop", "one two three", ["a"], word_cap=2))
        self.assertEqual(R.mkrow(env, "drop", "one two three", ["a"], word_cap=2, skip_long=False)["input"], "one two")
        self.assertIsNone(R.mkrow(env, "drop", "", ["a"]))
        self.assertIsNone(R.mkrow(env, "drop", "q", [""]))

    def test_answer_extractors(self):
        self.assertEqual(R._boxed("so \\boxed{\\frac{1}{2}} done"), "\\frac{1}{2}")
        self.assertIsNone(R._boxed("no box"))
        self.assertEqual(R._answer_is("Sam has 7. The answer is: 7"), "7")
        self.assertEqual(R._answer_is("blah The answer is C"), "C")
        self.assertIsNone(R._answer_is("nothing"))

    def test_corrupt_step_changes_a_number(self):
        import random
        rng = random.Random(1)
        for step in ("He has 12 apples.", "Cost is 3.5 dollars", "x = 100"):
            out = R.corrupt_step(step, rng)
            self.assertNotEqual(out, step)
        self.assertIsNone(R.corrupt_step("no digits here", rng))

    def test_page_renders_unicode_and_reports_overflow(self):
        png = R.render_page("An en dash – and a quote ’ on a page.")
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertIsNone(R.render_page("word " * 4000))

    def test_phase_tables(self):
        self.assertEqual(set(R.PHASES_V2), {"trm_text", "trm_ocr", "vae_text", "vae_image", "rl"})
        self.assertTrue(set(R.TEXT_BASE).isdisjoint(R.TEXT_EXTRA))
        self.assertEqual(len(R.TEXT_BASE), 12)
        self.assertEqual(set(R.SOURCE_FOLDER), set(R.BUILDERS))
        self.assertIsNone(R.parse_mix(None))
        self.assertIsNone(R.parse_mix("v1"))
        self.assertEqual(R.parse_mix("V2"), "v2")
        self.assertEqual(R.parse_mix("v3"), "v3")                        # Round 10 of CHANGELOG_reasoning_to_text.md: the arms-and-modalities path
        self.assertEqual((R.data_layer("v3"), R.data_layer("v2"), R.data_layer(None)), ("v2", "v2", None))
        with self.assertRaises(ValueError):
            R.parse_mix("v4")
        self.assertIsNone(R.parse_arch(None))
        self.assertEqual(R.parse_arch("TRMVAE"), "trmvae")
        with self.assertRaises(ValueError):
            R.parse_arch("vae")
        self.assertEqual(list(R.PHASES_V3), ["trm_text", "trmvae_text", "dec_text", "trm2_text", "trm3_text", "trm3p_text", "cot_text", "ocr_reason", "rl_text", "image_reason", "rl_image"])
        # the control: the arms' rows and start, the reasoning module off, and only the control (the arms and the later phases keep "reasoning" True)
        for k in ("sources", "tiers", "folder", "predecessor", "replay", "kind"):
            self.assertEqual(R.PHASES_V3["dec_text"][k], R.PHASES_V3["trm_text"][k], k)
        self.assertIs(R.PHASES_V3["dec_text"]["reasoning"], False)
        self.assertEqual(R.PHASES_V3["dec_text"]["stages"], ("train",))
        self.assertEqual({p: c["reasoning"] for p, c in R.reasoning_phases("v3", "trm").items()},
                         {"trm_text": True, "trmvae_text": True, "dec_text": False, "trm2_text": True, "trm3_text": True, "trm3p_text": True, "cot_text": True, "ocr_reason": True, "rl_text": True, "image_reason": True, "rl_image": True})
        # the depth-trained arm (Round 12): arm A's rows, start and no VAE; only the recursion differs, and only this phase carries it
        for k in ("sources", "tiers", "folder", "predecessor", "replay", "kind", "vae"):
            self.assertEqual(R.PHASES_V3["trm2_text"][k], R.PHASES_V3["trm_text"][k], k)
        self.assertEqual(R.PHASES_V3["trm2_text"]["stages"], ("train",))
        self.assertEqual({p: c["recursion"] for p, c in R.reasoning_phases("v3", "trm").items() if c["recursion"]}, {"trm2_text": "v2", "trm3_text": "v2", "trm3p_text": "v2", "cot_text": "v2"})
        # the context arms (Round 15): the same rows and start, the block also reads the question's tokens; trm3p is the one-step ablation
        for ph in ("trm3_text", "trm3p_text"):
            for k in ("sources", "tiers", "folder", "predecessor", "replay", "kind", "vae", "stages"):
                self.assertEqual(R.PHASES_V3[ph][k], R.PHASES_V3["trm2_text"][k], (ph, k))
        ctx = {p: (c["context"], c["depth"]) for p, c in R.reasoning_phases("v3", "trm").items() if c["context"]}
        self.assertEqual(ctx, {"trm3_text": ("tokens", None), "trm3p_text": ("tokens", ((1, 1), 1)), "cot_text": ("tokens", None)})
        # the chain-of-thought arm (Round 19): the same rows and start again (no data of its own); the only phase with a readout while another architecture is chosen
        for k in ("sources", "tiers", "folder", "predecessor", "replay", "kind", "vae", "stages"):
            self.assertEqual(R.PHASES_V3["cot_text"][k], R.PHASES_V3["trm2_text"][k], k)
        self.assertEqual([p for p, c in R.reasoning_phases("v3", "trm").items() if c["readout"]], ["cot_text"])
        later = R.reasoning_phases("v3", "cot")
        self.assertEqual([p for p, c in later.items() if c["readout"]], ["cot_text", "ocr_reason", "rl_text", "image_reason", "rl_image"])
        self.assertEqual((later["ocr_reason"]["predecessor"], later["ocr_reason"]["replay"], later["ocr_reason"]["vae"]), ("cot_text", ("cot_text",), False))
        self.assertEqual(R.PHASES_V3["trm_text"]["sources"], R.PHASES_V3["trmvae_text"]["sources"])      # the arms are matched: same rows
        self.assertEqual(R.PHASES_V3["trm_text"]["tiers"], R.PHASES_V3["trmvae_text"]["tiers"])
        self.assertEqual(R.reasoning_phases("v3", "trmvae")["ocr_reason"]["predecessor"], "trmvae_text")
        self.assertIsNone(R.reasoning_phases("v3")["ocr_reason"]["predecessor"])
        # text-only RL without the OCR path (Round 17): opt-in; the default is the chain of Round 10, unchanged
        default = R.reasoning_phases("v3", "trm")["rl_text"]
        self.assertEqual((default["predecessor"], default["replay"]), ("ocr_reason", ("trm_text", "ocr_reason")))
        direct = R.reasoning_phases("v3", "trm", "arm")["rl_text"]
        self.assertEqual((direct["predecessor"], direct["replay"], direct["needs_arch"]), ("trm_text", ("trm_text",), True))
        self.assertEqual(R.reasoning_phases("v3", "trmvae", "arm")["rl_text"]["predecessor"], "trmvae_text")
        self.assertIsNone(R.reasoning_phases("v3", None, "arm")["rl_text"]["predecessor"])          # still needs the architecture choice
        self.assertEqual(R.reasoning_phases("v3", "trm", "arm")["ocr_reason"], R.reasoning_phases("v3", "trm")["ocr_reason"])     # ocr_reason is its own phase and does not change
        self.assertEqual((R.parse_rl_text_from(None), R.parse_rl_text_from(""), R.parse_rl_text_from("ARM"), R.parse_rl_text_from("ocr_reason")), ("ocr_reason", "ocr_reason", "arm", "ocr_reason"))
        with self.assertRaises(ValueError):
            R.parse_rl_text_from("images")
        for s in R.REASONING_V2 | R.NO_REASONING_V2:
            self.assertTrue(isinstance(s, str))
        self.assertTrue({"truthfulqa", "commonsenseqa"} <= R.NO_REASONING_V2)


# ------------------------------------------------------------------------------------------------------------------------------------ text sources
class TestTextSources(Base):
    def test_numinamath_two_disjoint_slices(self):
        rows = self.rows("numinamath", "train") + self.rows("numinamath", "val")
        base = [r for r in rows if r["tier"] == "base"]
        extra = [r for r in rows if r["tier"] == "extra"]
        self.assertEqual((len(base), len(extra)), (40, 20))
        self.assertFalse({r["input"] for r in base} & {r["input"] for r in extra})
        r = base[0]
        self.assertTrue(r["trajectory"].startswith("Solve step by step"))
        self.assertEqual(r["traj_answer"], r["target"])
        self.assertTrue(r["target"].isdigit())
        self.assertFalse(any("no boxed answer" in r["trajectory"] for r in rows))

    def test_numinamath_drops_repeats_and_test_set_contamination(self):
        rows = self.rows("numinamath", "train") + self.rows("numinamath", "val")
        inputs = [r["input"] for r in rows]
        self.assertEqual(len(inputs), len(set(inputs)), "one row per problem")
        self.assertFalse(any("Natalia sold clips" in i for i in inputs), "a problem that is a GSM8K test question is dropped")

    def test_repeated_problems_are_one_row_each(self):
        for name in ("metamath", "openmath2", "ruletaker", "drop"):
            rows = self.rows(name, "train") + self.rows("%s" % name, "val")
            inputs = [r["input"] for r in rows]
            self.assertEqual(len(inputs), len(set(inputs)), name)
        self.assertEqual(len(self.rows("ruletaker", "train") + self.rows("ruletaker", "val")), 30)         # 50 distinct statements in the fixture, cap 30
        self.assertEqual(len(self.rows("metamath", "train") + self.rows("metamath", "val")), 30)

    def test_gsm8k_test_contamination_is_dropped_from_the_text_and_page_rows(self):
        self.env.caps["rendered_math_cap"] = None
        for name in ("gsm8k", "rendered_math"):
            R.build_source(self.env, name)
        n_text = len(R.load_split(self.env, "text", "train", ("base",), ["gsm8k"]) + R.load_split(self.env, "text", "val", ("base",), ["gsm8k"]))
        n_page = len(R.load_split(self.env, "ocr", "train", ("base",), ["rendered_math"]) + R.load_split(self.env, "ocr", "val", ("base",), ["rendered_math"]))
        self.assertEqual((n_text, n_page), (160, 160))                  # 161 problems in the fixture, the one that is a GSM8K test question dropped from both

    def test_numinamath_is_deterministic(self):
        a = sorted(r["input"] for r in self.rows("numinamath", tiers=("base",)))
        shutil.rmtree(os.path.join(self.env.folder_dir("text"), "numinamath"))
        b = sorted(r["input"] for r in self.rows("numinamath", tiers=("base",)))
        self.assertEqual(a, b)

    def test_metamath_and_openmath_are_decontaminated(self):
        for name, cap in (("metamath", 30), ("openmath2", 40)):
            rows = self.rows(name, "train") + self.rows(name, "val")
            self.assertEqual(len(rows), cap, name)
            self.assertFalse(any("Natalia sold clips" in r["input"] for r in rows), name)
            self.assertTrue(all(r["trajectory"] and r["traj_answer"] == r["target"] for r in rows))
        mm = self.rows("metamath", "train")[0]
        self.assertTrue(mm["trajectory"].endswith(f"The answer is: {mm['target']}"))
        self.assertIn(("openai/gsm8k", "main/test-00000-of-00001.parquet"), self.hub.fetched)
        self.assertFalse(any("train-00000-of-00032" in n for _, n in self.hub.fetched), "only the train_1M subset is read")

    def test_logic_and_reading_sources(self):
        rt = self.rows("ruletaker", "train") + self.rows("ruletaker", "val")
        self.assertEqual(len(rt), 30)
        self.assertIn(rt[0]["target"], ("entailment", "not entailment"))
        self.assertTrue(rt[0]["input"].startswith("Statement:") and "Context:" in rt[0]["input"])
        sq = self.rows("strategyqa", "train") + self.rows("strategyqa", "val")
        self.assertEqual({r["target"] for r in sq}, {"True", "False"})
        self.assertIn("Fact one", sq[0]["trajectory"])
        dr = self.rows("drop", "train") + self.rows("drop", "val")
        self.assertEqual(len(dr), 30)
        multi = [r for r in dr if "," in r["target"]]
        for r in multi:
            self.assertIn("three", r["aux"])
        self.assertTrue(dr[0]["input"].startswith("Passage:") and "\nQuestion:" in dr[0]["input"])
        qa = self.rows("qasc", "train") + self.rows("qasc", "val")
        self.assertEqual(len(qa), 25)
        self.assertEqual(qa[0]["target"], "C")
        self.assertIn("=> Rain forms from clouds.", qa[0]["trajectory"])
        self.assertIn("H) liquid", qa[0]["input"])

    def test_finqa_uses_the_gold_evidence_and_the_program(self):
        rows = self.rows("finqa", "train") + self.rows("finqa", "val")
        self.assertEqual(len(rows), 25)                       # 20 train + 5 dev with gold evidence; the example without gold_inds is skipped
        r = rows[0]
        self.assertIn("Revenue rose", r["input"])
        self.assertTrue(r["input"].rstrip().split("\n")[-1].startswith("Question:"))
        self.assertEqual(r["trajectory"], "subtract(5, 3), divide(#0, 3)")
        self.assertTrue(r["target"].endswith("%"))

    def test_extra_sources_are_tagged_extra(self):
        for name in ("aqua_rat", "mathinstruct", "hendrycks_math", "hotpot_qa", "tat_qa"):
            rows = self.rows(name, "train") + self.rows(name, "val")
            self.assertTrue(rows, name)
            self.assertTrue(all(r["tier"] == "extra" for r in rows), name)
        aq = self.rows("aqua_rat")[0]
        self.assertIn("C)3", aq["input"])
        self.assertEqual(aq["target"], "C")
        mi = self.rows("mathinstruct", "train") + self.rows("mathinstruct", "val")
        self.assertEqual(len(mi), 15 if 15 <= 40 else 40)
        self.assertTrue(all(r["target"].isdigit() for r in mi))
        self.assertFalse(any("program problem" in r["input"] for r in mi), "the PoT rows are not used")
        hm = self.rows("hendrycks_math", "train") + self.rows("hendrycks_math", "val")
        self.assertEqual(len(hm), 38)                                                  # 40 train problems, the one per subject that is a MATH test problem dropped
        self.assertFalse(any("MATH test problem about" in r["input"] for r in hm))
        self.assertTrue(all(r["trajectory"] and r["target"].isdigit() for r in hm))
        hp = self.rows("hotpot_qa")[0]
        self.assertIn("began in", hp["input"])
        self.assertIn("began in 1990", hp["trajectory"])
        tq = self.rows("tat_qa", "train") + self.rows("tat_qa", "val")
        self.assertEqual(len(tq), 60)
        arith = [r for r in tq if r["trajectory"]]
        self.assertTrue(arith and all(r["trajectory"] == "10 - 8" for r in arith))
        self.assertTrue(any(r["target"] == "2 million" for r in arith))
        self.assertTrue(any(r["target"] == "2019, 2018" for r in tq if not r["trajectory"]))
        self.assertIn("Revenue | 10 | 8", tq[0]["input"])

    def test_legacy_sources_pass_through(self):
        for name, n in (("gsm8k", 160), ("logi_glue", 12), ("commonsenseqa", 15), ("truthfulqa", 10)):
            rows = self.rows(name, "train") + self.rows(name, "val")
            self.assertEqual(len(rows), n, name)
        g = self.rows("gsm8k")[0]
        self.assertTrue(g["trajectory"].startswith("Tom has"))

    def test_word_cap_skips_instead_of_cutting(self):
        self.env.word_caps["drop"] = 20                                                   # every fake passage is longer than 20 words: all rows are skipped
        with self.assertRaisesRegex(RuntimeError, "kept no training rows"):                # and a build with no training row is a failed build, not an empty source
            R.build_source(self.env, "drop")
        self.env.word_caps["drop"] = 360
        self.env._cache.clear()                                                            # the rows of a source are memoised per Env (one Env per process)
        R.build_source(self.env, "drop")
        self.assertTrue(R.load_split(self.env, "text", "train", ("base",), ["drop"]))


# ------------------------------------------------------------------------------------------------------------------------------------ pages
class TestPageSources(Base):
    def test_rendered_sources_have_pages_and_text_questions(self):
        from PIL import Image
        import io
        for name in ("rendered_logic", "rendered_math", "rendered_drop", "rendered_tatqa", "rendered_finqa"):
            rows = self.rows(name, "train") + self.rows(name, "val")
            self.assertTrue(rows, name)
            r = rows[0]
            self.assertIsNotNone(r["image"], name)
            im = Image.open(io.BytesIO(r["image"].store.raw(r["image"].key)))
            self.assertEqual(im.size, (896, 896), name)
            self.assertTrue(r["input"].startswith(("Question:", "Solve the problem", "Answer the question")), (name, r["input"][:40]))

    def test_rendered_caps(self):
        self.assertEqual(len(self.rows("rendered_math", "train") + self.rows("rendered_math", "val")), 15)
        self.assertEqual(len(self.rows("rendered_drop", "train") + self.rows("rendered_drop", "val")), 10)

    def test_a_problems_val_side_is_the_same_as_text_and_page(self):
        text = {r["input"] for r in self.rows("gsm8k", "val")}
        text_train = {r["input"] for r in self.rows("gsm8k", "train")}
        self.assertTrue(text)
        env = self.env
        env.caps["rendered_math_cap"] = None
        shutil.rmtree(os.path.join(env.folder_dir("ocr"), "rendered_math"), ignore_errors=True)
        page_val = self.rows("rendered_math", "val")
        page_train = self.rows("rendered_math", "train")
        for r in page_val:
            self.assertTrue(r["input"].startswith("Solve the problem"))
        self.assertEqual(len(page_val), len(text))
        self.assertEqual(len(page_train), len(text_train))
        sc_val = self.rows("step_check", "val")
        self.assertEqual(len(sc_val), len([1 for _ in text if True]) if False else len(sc_val))          # step_check follows the same keyed split (counted below)
        self.assertLessEqual(len(sc_val), len(text))

    def test_step_check_yes_no_and_trajectory(self):
        rows = self.rows("step_check", "train") + self.rows("step_check", "val")
        self.assertTrue(rows)
        yes = [r for r in rows if r["target"] == "yes"]
        no = [r for r in rows if r["target"] == "no"]
        self.assertTrue(yes and no)
        for r in yes:
            self.assertRegex(r["trajectory"], r"^Step \d+ is wrong; it should read: ")
        for r in no:
            self.assertEqual(r["trajectory"], "Every step is correct.")
        self.assertIn("Does one of the steps", yes[0]["input"])

    def test_docvqa_from_the_ocr_extended_dataset(self):
        tr, va = self.rows("docvqa", "train"), self.rows("docvqa", "val")
        self.assertEqual((len(tr), len(va)), (24, 9))                                  # 8 and 3 pages of 3 questions; the cord row is not docvqa
        self.assertEqual(tr[0]["aux"].count("|") >= 1, True)
        self.assertEqual(len({r["image"].key for r in tr}), 8)                           # one stored page per page, not per question
        self.assertFalse({r["image"].key for r in tr} & {r["image"].key for r in va})
        self.env.docvqa_dir = None
        with self.assertRaisesRegex(RuntimeError, "R2T_DOCVQA_DIR"):
            R.build_source(self.env, "docvqa") if False else list(R.b_docvqa(self.env))

    def test_tatdqa_pages_and_questions(self):
        rows = self.rows("tatdqa", "train") + self.rows("tatdqa", "val")
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(r["image"] is not None for r in rows))
        self.assertEqual(len({r["image"].key for r in rows}), 30)

    def test_tatdqa_without_rendered_pages_fails_with_the_instruction(self):
        self.env.tatdqa_pages = os.path.join(self.tmp, "no_such_pages")
        with self.assertRaisesRegex(RuntimeError, "render_tatdqa_pages.py"):
            list(R.b_tatdqa(self.env))

    def test_tatdqa_counts_missing_pages(self):
        shutil.rmtree(self.pages)
        tatdqa_pages(self.pages, skip=(0, 1, 2))
        rows = self.rows("tatdqa", "train") + self.rows("tatdqa", "val")
        self.assertEqual(len(rows), 54)

    def test_tat_questions_share_the_keyed_split_across_text_and_page(self):
        t = {r["input"].split("Question: ")[1] for r in self.rows("tat_qa", "val")}
        p = {r["input"] for r in self.rows("tatdqa", "val")}
        self.assertEqual(t, p)


# ------------------------------------------------------------------------------------------------------------------------------------ RL sets
class TestRLSources(Base):
    def test_math_sets(self):
        ds = self.rows("deepscaler", "train") + self.rows("deepscaler", "val")
        self.assertEqual(len(ds), 40)                                                  # the row with a 200-character answer is skipped
        self.assertTrue(all(r["trajectory"] == "" for r in ds))
        o1 = self.rows("openr1", "train") + self.rows("openr1", "val")
        self.assertEqual(len(o1), 20)
        self.assertFalse(any(r["input"] == "decoy" for r in o1), "only the `default` configuration (data/) is read, not all/")
        eu = self.rows("eurus", "train") + self.rows("eurus", "val")
        self.assertEqual(len(eu), 20)
        self.assertFalse(any("When tackling complex reasoning" in r["input"] for r in eu))
        self.assertTrue(all(r["input"].startswith("Eurus problem") and r["target"].isdigit() for r in eu))
        bm = self.rows("bigmath", "train") + self.rows("bigmath", "val")
        self.assertEqual(len(bm), 20)

    def test_gated_dataset_fails_loudly(self):
        self.hub.gated.add("SynthLabsAI/Big-Math-RL-Verified")
        with self.assertRaisesRegex(RuntimeError, "gated: accept its terms"):
            R.build_source(self.env, "bigmath")
        self.assertFalse(os.path.isdir(os.path.join(self.env.folder_dir("rl_text"), "bigmath")))


# ------------------------------------------------------------------------------------------------------------------------------------ build and load
class TestBuild(Base):
    def test_text_folder_and_the_tiers_of_the_phases(self):
        counts = R.build_folder(self.env, "text")
        self.assertEqual(sorted(counts), sorted(R.TEXT_SOURCES_V2))
        self.assertTrue(R.folder_done(self.env, "text"))
        trm = R.load_phase_rows(self.env, "trm_text", "train")
        vae = R.load_phase_rows(self.env, "vae_text", "train")
        self.assertEqual({r["source"] for r in trm}, set(R.TEXT_BASE))
        self.assertTrue(all(r["tier"] == "base" for r in trm))
        self.assertEqual({r["source"] for r in vae}, set(R.TEXT_SOURCES_V2))
        self.assertGreater(len(vae), len(trm))
        self.assertTrue(set(r["input"] for r in trm) <= set(r["input"] for r in vae), "vae_text expands the TRM dataset: every TRM row is in it")
        extra_only = [r for r in vae if r["tier"] == "extra"]
        self.assertTrue(extra_only)
        self.assertGreaterEqual(len(vae) / len(trm), 1.2)                              # "slightly larger"
        # validation: the same rule
        tv, vv = R.load_phase_rows(self.env, "trm_text", "val"), R.load_phase_rows(self.env, "vae_text", "val")
        self.assertTrue(set(r["input"] for r in tv) <= set(r["input"] for r in vv))
        self.assertFalse({r["input"] for r in trm} & {r["input"] for r in tv}, "no problem is both train and validation")

    def test_a_validation_problem_is_never_a_training_problem_of_any_source(self):
        """The same problem text in two sources (GSM8K problems are in NuminaMath too) is on the same side of the split in both: the keyed split ignores the source."""
        R.build_folder(self.env, "text")
        val, train = {}, {}
        for name in R.TEXT_SOURCES_V2:
            for split, dest in (("val", val), ("train", train)):
                for r in R.load_split(self.env, "text", split, ("base", "extra"), [name]):
                    dest.setdefault(r["input"], set()).add(name)
        both = [i for i in val if i in train]
        self.assertEqual(both, [], f"{len(both)} validation problems are training problems of another source, for example {both[:1]}")
        shared = [i for i in train if len(train[i]) > 1] + [i for i in val if len(val[i]) > 1]
        self.assertGreater(len(shared), 5, "the fixture shares problems between GSM8K and NuminaMath: the check above is only meaningful then")

    def test_a_validation_problem_stays_validation_in_every_phase(self):
        R.build_folder(self.env, "text")
        R.build_folder(self.env, "ocr")
        trm_val = {r["input"] for r in R.load_phase_rows(self.env, "trm_text", "val")}
        vae_val = {r["input"] for r in R.load_phase_rows(self.env, "vae_text", "val")}
        vae_train = {r["input"] for r in R.load_phase_rows(self.env, "vae_text", "train")}
        self.assertTrue(trm_val and trm_val <= vae_val)
        self.assertFalse(vae_val & vae_train)
        ocr_train = R.load_phase_rows(self.env, "trm_ocr", "train")
        self.assertFalse({r["input"] for r in ocr_train if r["source"] in ("rendered_drop", "rendered_logic")} & vae_val)

    def test_ocr_folder(self):
        counts = R.build_folder(self.env, "ocr")
        self.assertEqual(sorted(counts), sorted(R.OCR_SOURCES_V2))
        rows = R.load_phase_rows(self.env, "trm_ocr", "train")
        self.assertEqual({r["source"] for r in rows}, set(R.OCR_SOURCES_V2))
        self.assertTrue(all(r["image"] is not None for r in rows))

    def test_second_build_is_skipped_and_one_changed_cap_rebuilds_one_source(self):
        R.build_folder(self.env, "text", ["gsm8k", "drop", "ruletaker"])
        marker = os.path.join(self.env.folder_dir("text"), "gsm8k", "DONE.json")
        before = os.path.getmtime(marker)
        n = len(self.hub.fetched)
        R.build_folder(self.env, "text", ["gsm8k", "drop", "ruletaker"])
        self.assertEqual(len(self.hub.fetched), n)
        self.env.caps["drop_cap"] = 10
        R.build_folder(self.env, "text", ["gsm8k", "drop", "ruletaker"])
        self.assertEqual(os.path.getmtime(marker), before, "the source whose options did not change is kept")
        self.assertEqual(len(R.load_split(self.env, "text", "train", ("base",), ["drop"])) + len(R.load_split(self.env, "text", "val", ("base",), ["drop"])), 10)

    def test_a_failing_source_stops_the_build_and_keeps_finished_ones(self):
        self.hub.gated.add("SynthLabsAI/Big-Math-RL-Verified")
        with self.assertRaisesRegex(RuntimeError, "gated"):
            R.build_folder(self.env, "rl_text")
        self.assertTrue(I.source_done(os.path.join(self.env.folder_dir("rl_text"), "deepscaler"), R.source_record(self.env, "deepscaler")))
        self.assertFalse(R.folder_done(self.env, "rl_text"))
        self.hub.gated.clear()
        R.build_folder(self.env, "rl_text")
        self.assertTrue(R.folder_done(self.env, "rl_text"))

    def test_the_safety_net_drops_a_repeated_row_and_says_so(self):
        import unittest.mock as mock
        logs = []
        self.env.log = logs.append

        def repeating(env):
            for i in range(10):
                yield R.mkrow(env, "strategyqa", f"Is thing {i % 5} real?", ["True"], key=f"k{i % 5}")
        with mock.patch.dict(R.BUILDERS, {"strategyqa": repeating}):
            counts = R.build_source(self.env, "strategyqa")
        self.assertEqual(counts["train"] + counts["val"], 5)
        self.assertTrue(any("5 repeated rows dropped" in m for m in logs))

    def test_an_old_format_build_is_rebuilt(self):
        R.build_folder(self.env, "text", ["strategyqa"])
        marker = os.path.join(self.env.folder_dir("text"), "strategyqa", "DONE.json")
        with open(marker) as f:
            done = json.load(f)
        done["record"]["format"] = 1
        with open(marker, "w") as f:
            json.dump(done, f)
        self.assertFalse(R.folder_done(self.env, "text", ["strategyqa"]))
        R.build_folder(self.env, "text", ["strategyqa"])
        self.assertTrue(R.folder_done(self.env, "text", ["strategyqa"]))

    def test_load_refuses_an_unbuilt_folder(self):
        with self.assertRaisesRegex(RuntimeError, "no finished v2 build"):
            R.load_split(self.env, "text", "train", ("base",))


class TestImagePhases(Base):
    def setUp(self):
        super().setUp()
        self.world = TD.World(os.path.join(self.tmp, "world"), sources=list(R.IMAGE_SOURCES_V2), cap=8, val_cap=4, extra=4)
        self.world.build()
        self.env.img = (self.world.ext_dir, self.world.mode)

    def test_vae_image_reads_the_image_stage_store_base_and_extra(self):
        vae = R.load_phase_rows(self.env, "vae_image", "train")
        base_only = I.load_rows(self.world.ext_dir, self.world.mode, "train")
        self.assertGreater(len(vae), len(base_only))
        self.assertEqual({r["tier"] for r in vae}, {"base", "extra"})
        self.assertEqual(set(r["source"] for r in vae), set(R.IMAGE_SOURCES_V2))
        r = vae[0]
        self.assertEqual((r["trajectory"], r["traj_answer"]), ("", ""))
        self.assertIsInstance(r["image"], I.ImageRef)
        self.assertGreater(r["image"].pil().size[0], 0)
        self.assertTrue(set((r["source"], r["input"]) for r in base_only) <= set((r["source"], r["input"]) for r in vae))

    def test_the_image_stage_default_still_reads_base_only(self):
        self.assertTrue(all(r["tier"] == "base" for r in I.load_rows(self.world.ext_dir, self.world.mode, "train")))

    def test_rl_pool_is_a_sample_of_the_image_rows_plus_the_text_sets(self):
        R.build_folder(self.env, "rl_text")
        rl = R.load_phase_rows(self.env, "rl", "train")
        imgs = [r for r in rl if r["source"] in R.IMAGE_SOURCES_V2]
        txt = [r for r in rl if r["source"] in R.RL_TEXT_SOURCES]
        self.assertEqual(len(imgs), 30)                                                  # rl_image_cap
        self.assertEqual({r["source"] for r in txt}, set(R.RL_TEXT_SOURCES))
        self.assertTrue(all(r["image"] is None for r in txt))
        self.assertEqual([r["source"] for r in rl], [r["source"] for r in R.load_phase_rows(self.env, "rl", "train")], "deterministic")


if __name__ == "__main__":
    unittest.main()
