"""
Tests for the wider stage 2 in text_to_text.py (CHANGELOG_text_to_text.md, Round 28; plan of 2026-10-24):
  - the opt-in text layer in the data path (T2T_TEXT_ESCAPE / _DIGITS, adoption from the dataset's meta, _mkrow, the reward in the original character space)
  - target caps (target_cap_for, the digit arm), the worked-solution reward, T2T_RL_MAX_TARGET_TOKENS parsing
  - the license gate and the row filter (a long target or an unknown token drops the row, never truncates it)
  - the new loaders against recorded fixtures (no network): the nine of Round 28 and, from Round 39, qasc and cnn_dailymail, the license-clean
    stand-ins for sciq and xsum (they pass the gate with no switch)
  - an extension build in a temporary scratch/state/weights folder: the base rows keep their split, stage 1 of the base tag counts as done, a
    wide stage-2 job on the new tag never starts stage 1, later stages adopt the recorded settings
Module-level constants are read from the environment at import, so most tests run text_to_text in a subprocess with the variables set.
    ~/t2tenv/bin/python test_t2t_wide.py -v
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

# A stand-in for the `datasets` package: load_dataset returns recorded rows; `.shuffle(seed=)` works like the real one.
FAKE_DATASETS = r'''
import random, sys, types
class FakeDS(list):
    def shuffle(self, seed=0, **kw):
        out = FakeDS(self); random.Random(seed).shuffle(out); return out
long_q = " ".join(f"w{i}" for i in range(200))
DATA = {
 ("openai/gsm8k", "main", "train"): FakeDS([
    {"question": "Tom has 5 apples and buys 3 more. How many apples does he have?", "answer": "Tom has 5+3 = <<5+3=8>>8 apples.\n#### 8"},
    {"question": "Ann has 2 * 6 pens. How many?", "answer": "She has 2*6 = <<2*6=12>>12 pens.\n#### 12"},
    {"question": long_q, "answer": "Too long a question.\n#### 1"},
    {"question": "No final answer here?", "answer": "Nothing after the marker."}]),
 ("openai/gsm8k", "main", "test"): FakeDS([{"question": "Held out benchmark question about seventeen purple giraffes crossing the river today at noon sharp", "answer": "x\n#### 1"}]),
 ("microsoft/orca-math-word-problems-200k", None, "train"): FakeDS([
    {"question": "Held out benchmark question about seventeen purple giraffes crossing the river today at noon sharp", "answer": "leaked answer 17."},
    {"question": "What is 7 plus 8?", "answer": "7 plus 8 equals 15."},
    {"question": "What is 9 minus 4?", "answer": "9 minus 4 equals 5."},
    {"question": "Explain at length.", "answer": " ".join(["very long answer"] * 400)},
    {"question": "Explain in medium length.", "answer": " ".join(["A medium sentence of the solution is here."] * 40)}]),
 ("databricks/databricks-dolly-15k", None, "train"): FakeDS([
    {"instruction": "Summarize.", "context": "The cat sat on the mat. It was warm.", "response": "A cat sat on a warm mat.", "category": "summarization"},
    {"instruction": "Who sat?", "context": "The cat sat on the mat.", "response": "The cat.", "category": "closed_qa"},
    {"instruction": "Name a color.", "context": "", "response": "Blue.", "category": "open_qa"},
    {"instruction": "List facts.", "context": "Paris is in France.", "response": "Paris is in France.", "category": "brainstorming"},
    {"instruction": "Give me ideas for a picnic.", "context": "", "response": "Bring bread.\nBring cheese.", "category": "brainstorming"},       # Round 44: rows for dolly_open
    {"instruction": "Why is the sky blue?", "context": "  ", "response": "Because of Rayleigh scattering.", "category": "general_qa"},
    {"instruction": "An empty response?", "context": "", "response": "", "category": "open_qa"}]),
 ("allenai/sciq", None, "train"): FakeDS([
    {"question": "What do plants absorb?", "support": "Plants absorb carbon dioxide.", "correct_answer": "carbon dioxide", "distractor1": "a", "distractor2": "b", "distractor3": "c"},
    {"question": "Bare question?", "support": "", "correct_answer": "yes", "distractor1": "a", "distractor2": "b", "distractor3": "c"}]),
 ("allenai/ai2_arc", "ARC-Challenge", "train"): FakeDS([
    {"id": "1", "question": "Which warms hands fastest?", "choices": {"text": ["dry palms", "wet palms"], "label": ["A", "B"]}, "answerKey": "A"},
    {"id": "2", "question": "Broken key?", "choices": {"text": ["x", "y"], "label": ["A", "B"]}, "answerKey": "Z"}]),
 ("allenai/ai2_arc", "ARC-Easy", "train"): FakeDS([
    {"id": "3", "question": "Easy one?", "choices": {"text": ["1", "2", "3"], "label": ["1", "2", "3"]}, "answerKey": "2"}]),
 ("tasksource/ecqa", None, "train"): FakeDS([
    {"q_text": "What might a person see?", "q_op1": "mess", "q_op2": "joy", "q_op3": "jail", "q_op4": "guilt", "q_op5": "cake", "q_ans": "mess",
     "taskB": "A killing leaves a mess.\nIt is bloody.", "taskA_pos": "pos"},
    {"q_text": "No explanation?", "q_op1": "a", "q_op2": "b", "q_op3": "c", "q_op4": "d", "q_op5": "e", "q_ans": "a", "taskB": "", "taskA_pos": ""}]),
 ("esnli/esnli", None, "train"): FakeDS([
    {"premise": "A man runs.", "hypothesis": "A man moves.", "label": 0, "explanation_1": "running is moving"},
    {"premise": "A man runs.", "hypothesis": "A man sleeps.", "label": 2, "explanation_1": ""},
    {"premise": "A man runs.", "hypothesis": "A man races.", "label": 1, "explanation_1": "he may not race"}]),
 ("EdinburghNLP/xsum", None, "train"): FakeDS([
    {"document": "Floods hit the town on Monday. Repairs will take weeks.", "summary": "Floods hit a town.", "id": "1"}]),
 ("allenai/qasc", None, "train"): FakeDS([
    {"id": "1", "question": "What type of water formation is formed by clouds?", "answerKey": "F",
     "choices": {"text": ["pearls", "streams", "shells", "diamonds", "rain", "beads", "cooled", "liquid"], "label": list("ABCDEFGH")},
     "fact1": "beads of water are formed by water vapor condensing", "fact2": "Clouds are made of water vapor.", "combinedfact": "x", "formatted_question": "x"},
    {"id": "2", "question": "A row of the unlabelled test split?", "answerKey": "",
     "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "fact1": "f one", "fact2": "f two", "combinedfact": "", "formatted_question": ""},
    {"id": "3", "question": "A row without facts?", "answerKey": "B",
     "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "fact1": "", "fact2": "  ", "combinedfact": "", "formatted_question": ""}]),
 ("abisee/cnn_dailymail", "3.0.0", "train"): FakeDS([
    {"id": "1", "article": "By . Leon Watson . PUBLISHED: . 10:31 EST, 26 November 2013 . | . UPDATED: . 12:59 EST, 26 November 2013 . A survivalist is hoping to outlast the Apocalypse. He has built a bunker.",
     "highlights": "Survivalist builds a bunker .\nHe hopes to outlast the end of the world ."},
    {"id": "2", "article": "LONDON, England (Reuters) -- Harry Potter star Daniel Radcliffe gains access to a fortune.", "highlights": "Star gets a fortune ."},
    {"id": "3", "article": "An article whose highlights are empty.", "highlights": ""}]),
 ("OpenAssistant/oasst1", None, "train"): FakeDS([
    {"message_id": "p1", "parent_id": None, "role": "prompter", "lang": "en", "rank": None, "text": "What is a lighthouse?", "deleted": False, "review_result": True},
    {"message_id": "a1", "parent_id": "p1", "role": "assistant", "lang": "en", "rank": 0, "text": "A tower with a light.\nIt guides ships.", "deleted": False, "review_result": True},
    {"message_id": "b1", "parent_id": "p1", "role": "assistant", "lang": "en", "rank": 1, "text": "Second best answer.", "deleted": False, "review_result": True},
    {"message_id": "p2", "parent_id": None, "role": "prompter", "lang": "es", "rank": None, "text": "Que es un faro?", "deleted": False, "review_result": True},
    {"message_id": "a2", "parent_id": "p2", "role": "assistant", "lang": "es", "rank": 0, "text": "Una torre.", "deleted": False, "review_result": True},
    {"message_id": "q1", "parent_id": "a1", "role": "prompter", "lang": "en", "rank": None, "text": "And a beacon?", "deleted": False, "review_result": True},
    {"message_id": "c1", "parent_id": "q1", "role": "assistant", "lang": "en", "rank": 0, "text": "A deeper turn of the conversation.", "deleted": False, "review_result": True}]),
 ("allenai/quartz", None, "train"): FakeDS([
    {"id": "1", "question": "Will the pool get denser with salt?", "choices": {"text": ["less dense", "more dense"], "label": ["A", "B"]}, "answerKey": "B",
     "para": "Lower temperature and higher salinity yield the densest water."},
    {"id": "2", "question": "A row with a bad key?", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "", "para": "p"}]),
 ("allenai/quartz", None, "validation"): FakeDS([
    {"id": "3", "question": "Is ice colder than steam?", "choices": {"text": ["yes", "no"], "label": ["A", "B"]}, "answerKey": "A", "para": ""}]),
 ("hotpotqa/hotpot_qa", "distractor", "train"): FakeDS([
    {"id": "1", "question": "Which is older, A or B?", "answer": "A", "type": "comparison", "level": "easy",
     "supporting_facts": {"title": ["A", "B", "Missing"], "sent_id": [1, 0, 0]},
     "context": {"title": ["A", "B", "C"], "sentences": [["A starts.", " A was founded in 1900."], [" B was founded in 1950."], ["C is unrelated."]]}},
    {"id": "2", "question": "A question with no supporting facts?", "answer": "x", "type": "bridge", "level": "hard",
     "supporting_facts": {"title": [], "sent_id": []}, "context": {"title": ["C"], "sentences": [["C is unrelated."]]}}]),
 ("tasksource/ruletaker", None, "train"): FakeDS([
    {"context": "Anne is big. If someone is big then they are kind.", "question": "Anne is kind.", "label": "entailment", "config": "depth-1"},
    {"context": "Anne is big.", "question": "Anne is not big.", "label": "not entailment", "config": "depth-0"}]),
 ("ChilleD/StrategyQA", None, "train"): FakeDS([
    {"qid": "1", "term": "t", "description": "d", "question": "Is a cat bigger than a house?", "answer": "False", "facts": "A cat is small. A house is big."},
    {"qid": "2", "term": "t", "description": "d", "question": "Can a bird fly?", "answer": "True", "facts": ["Birds have wings.", "Wings allow flight."]},
    {"qid": "3", "term": "t", "description": "d", "question": "A question without an answer?", "answer": "", "facts": ""}]),
 ("HuggingFaceH4/ultrachat_200k", None, "train_sft"): FakeDS([
    {"prompt": "p", "prompt_id": "1", "messages": [{"role": "user", "content": "Tell me about owls."}, {"role": "assistant", "content": "Owls hunt at night.\nThey have big eyes."},
                                                   {"role": "user", "content": "More?"}, {"role": "assistant", "content": "They turn their heads."}]},
    {"prompt": "p", "prompt_id": "2", "messages": [{"role": "assistant", "content": "Starts with the wrong role."}, {"role": "user", "content": "x"}]},
    {"prompt": "p", "prompt_id": "3", "messages": [{"role": "user", "content": "Only a question?"}]}]),
}
for repo in ("EleutherAI/hendrycks_math",):
    pass
for cfg in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]:
    DATA[("EleutherAI/hendrycks_math", cfg, "train")] = FakeDS([
        {"problem": f"Solve {cfg} problem one.", "level": "Level 1", "type": cfg, "solution": "We compute $x^2 = 4$ so $x=\\boxed{2}$."},
        {"problem": f"Solve {cfg} hard problem.", "level": "Level 5", "type": cfg, "solution": "Hard."}])
    DATA[("EleutherAI/hendrycks_math", cfg, "test")] = FakeDS([{"problem": f"Benchmark {cfg} problem about triangles", "level": "Level 1", "type": cfg, "solution": "s"}])
def load_dataset(repo, *args, split=None, **kw):
    config = args[0] if args else None
    key = (repo, config, split)
    if key not in DATA:
        raise FileNotFoundError(f"no fixture for {key}")
    return DATA[key]
mod = types.ModuleType("datasets"); mod.load_dataset = load_dataset
sys.modules["datasets"] = mod
import os, tempfile, huggingface_hub                          # squad_v2 is read from its parquet file, so the download is stubbed with a file in the same layout
import pyarrow as pa, pyarrow.parquet as pq
def fake_download(repo, filename, repo_type=None, cache_dir=None, **kw):
    assert repo == "rajpurkar/squad_v2" and filename == "squad_v2/train-00000-of-00001.parquet", (repo, filename)
    rows = [("Who lived in the town?", "The cow lived in a small town. It was warm.", ["the cow"]), ("An unanswerable question?", "Some text.", []),
            ("Where was it warm?", "The cow lived in a small town. It was warm.", ["in the town", "town"])]
    answers = pa.array([{"text": a, "answer_start": [0] * len(a)} for _, _, a in rows], type=pa.struct([("text", pa.list_(pa.string())), ("answer_start", pa.list_(pa.int32()))]))
    table = pa.table({"id": [str(i) for i in range(len(rows))], "title": ["t"] * len(rows), "context": [c for _, c, _ in rows], "question": [q for q, _, _ in rows], "answers": answers})
    path = os.path.join(tempfile.mkdtemp(), "train.parquet"); pq.write_table(table, path); return path
huggingface_hub.hf_hub_download = fake_download
'''

LICENSES = r'''
LIC = {"openai/gsm8k": ["mit"], "microsoft/orca-math-word-problems-200k": ["mit"], "EleutherAI/hendrycks_math": ["mit"],
       "databricks/databricks-dolly-15k": ["cc-by-sa-3.0"], "allenai/sciq": ["cc-by-nc-3.0"], "allenai/ai2_arc": ["cc-by-sa-4.0"],
       "tasksource/ecqa": ["cdla-sharing-1.0"], "esnli/esnli": [], "EdinburghNLP/xsum": ["unknown"],
       "allenai/qasc": ["cc-by-4.0"], "abisee/cnn_dailymail": ["apache-2.0"],
       "OpenAssistant/oasst1": ["apache-2.0"], "allenai/quartz": ["cc-by-4.0"], "rajpurkar/squad_v2": ["cc-by-sa-4.0"], "hotpotqa/hotpot_qa": ["cc-by-sa-4.0"],
       "tasksource/ruletaker": ["apache-2.0"], "ChilleD/StrategyQA": ["mit"], "HuggingFaceH4/ultrachat_200k": ["mit"]}
t2t.lookup_card_license = lambda repo: LIC[repo]
'''


def run_child(code, env_extra, scratch, state=None, weights=None):
    """Run `code` in a fresh interpreter with text_to_text imported under the given environment; returns the JSON it prints last."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("T2T_")}
    env.update({"T2T_SCRATCH_DIR": scratch, "T2T_STATE_DIR": state or scratch, "T2T_WEIGHTS_DIR": weights or os.path.join(scratch, "weights"), **env_extra})
    prog = ("import sys, json\n"
            + f"sys.path[:0] = {[ROOT, os.path.join(ROOT, 'models'), os.path.join(ROOT, 'models', 'Encoders'), os.path.join(ROOT, 'models', 'Experts'), os.path.join(ROOT, 'training_scripts')]!r}\n"
            + "import text_to_text as t2t\n" + FAKE_DATASETS + LICENSES + textwrap.dedent(code))
    proc = subprocess.run([sys.executable, "-I", "-c", prog], env=env, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        raise AssertionError(f"child failed ({proc.returncode}):\n{proc.stderr[-2500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


REAL_STATE = [os.path.join(ROOT, "text_to_text_progress.json"), os.path.join(ROOT, "text_to_text_progress_long.json")]
_before = {}


def _read(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def setUpModule():
    for p in REAL_STATE:
        _before[p] = _read(p)


def tearDownModule():
    """Tripwire: no test here may create, change or delete the project's real progress files."""
    for p in REAL_STATE:
        assert _read(p) == _before[p], f"a test changed {p}"


class TestPureHelpers(unittest.TestCase):

    def test_final_answer(self):
        f = t2t.final_answer
        self.assertEqual(f("so $x=\\boxed{2}$."), "2")
        self.assertEqual(f("a \\boxed{\\frac{1}{2}} b \\boxed{3}"), "3")                    # the last box
        self.assertEqual(f("\\boxed{ \\frac{1}{2} }"), "\\frac{1}{2}")
        self.assertEqual(f("She has 12 pens. The answer is 12."), "12")
        self.assertEqual(f("The answer is $1,200.50"), "1200.5")
        self.assertEqual(f("first 3 then 72.0"), "72")
        self.assertEqual(f("The answer is 3.50."), "3.5")
        self.assertIsNone(f("no numbers"))
        self.assertIsNone(f(""))

    def test_worked_solution_reward(self):
        gold = "Tom has 5+3 = 8 apples. The answer is 8."
        self.assertAlmostEqual(t2t.worked_solution_reward(gold, gold), 1.0)
        wrong = "Tom has 5+3 = 9 apples. The answer is 9."
        right_answer_other_words = "He ends with eight... 8"
        self.assertLess(t2t.worked_solution_reward(wrong, gold), 0.5)                       # no answer credit
        self.assertGreaterEqual(t2t.worked_solution_reward(right_answer_other_words, gold), 0.5)   # answer credit
        self.assertEqual(t2t.worked_solution_reward("", gold), 0.0)

    def test_join_lines_keeps_steps_apart_and_leaves_single_lines_alone(self):
        j = t2t._join_lines
        self.assertEqual(j("Let x be 5\n70=x+1\n  x = 69  \n"), "Let x be 5. 70=x+1. x = 69.")
        self.assertEqual(j("Already ends.\nSecond line, \nThird:\nlast!"), "Already ends. Second line, Third: last!")
        self.assertEqual(j("single line without a stop"), "single line without a stop")          # nothing added to a one-line answer
        self.assertEqual(j("\n\n"), "")
        self.assertEqual(t2t.clean_gsm8k_solution("Step one <<1+1=2>>2\nstep two 2*3 = <<2*3=6>>6\n#### 6"), "Step one 2. step two 2*3 = 6. The answer is 6.")
        self.assertIsNone(t2t.clean_gsm8k_solution("no marker"))

    def test_rl_cap_parsing(self):
        self.assertIsNone(t2t.parse_rl_max_target_tokens(None))
        self.assertIsNone(t2t.parse_rl_max_target_tokens("  "))
        self.assertEqual(t2t.parse_rl_max_target_tokens("48"), 48)
        for bad in ("0", "-3", "4.5", "abc"):
            with self.assertRaises(ValueError, msg=bad):
                t2t.parse_rl_max_target_tokens(bad)

    def test_default_caps_are_unchanged(self):
        self.assertEqual(t2t.HYPERPARAMS["global"]["max_target_len_overrides"], {"asqa": 256})
        self.assertEqual(t2t.target_cap_for("asqa"), 256)
        self.assertEqual(t2t.target_cap_for("nq_open"), 32)
        self.assertEqual(t2t.target_cap_for("gsm8k"), 160)
        self.assertEqual(t2t.target_cap_for("orca_math"), 192)
        self.assertEqual(t2t.target_cap_for(None), 32)
        self.assertEqual(t2t.input_len_cap("nq_open"), 96)
        self.assertEqual(t2t.input_len_cap("xsum"), 220)

    def test_wide_tables_agree(self):
        self.assertEqual(set(t2t.WIDE_TARGET_CAPS), t2t.WIDE_SOURCES)
        self.assertEqual(set(t2t.WIDE_INPUT_LENS), t2t.WIDE_SOURCES)
        self.assertFalse(t2t.WIDE_SOURCES & (t2t.STAGE1_SOURCES | t2t.STAGE2_SOURCES))
        self.assertEqual(t2t.stage2_sources(), t2t.STAGE2_SOURCES)                          # default: unchanged


class TestLicenseGate(unittest.TestCase):

    def test_allowed(self):
        self.assertEqual(t2t.license_decision("gsm8k", ["mit"], False, set()), "ok")
        self.assertEqual(t2t.license_decision("dolly_ctx", ["cc-by-sa-3.0"], False, set()), "ok")

    def test_noncommercial_needs_the_switch(self):
        with self.assertRaises(RuntimeError) as cm:
            t2t.license_decision("sciq", ["cc-by-nc-3.0"], False, set())
        self.assertIn("T2T_ALLOW_NONCOMMERCIAL=1", str(cm.exception))
        self.assertIn("noncommercial", t2t.license_decision("sciq", ["cc-by-nc-3.0"], True, set()))

    def test_unknown_needs_the_source_named(self):
        for lic in ([], ["unknown"], ["other"]):
            with self.assertRaises(RuntimeError) as cm:
                t2t.license_decision("xsum", lic, True, set())              # the non-commercial switch does not cover it
            self.assertIn("T2T_ALLOW_UNVERIFIED_LICENSE", str(cm.exception))
            self.assertIn("unverified", t2t.license_decision("xsum", lic, False, {"xsum"}))
            with self.assertRaises(RuntimeError):
                t2t.license_decision("xsum", lic, False, {"esnli_expl"})   # naming another source does not help

    def test_a_restrictive_license_is_refused_even_with_both_switches(self):
        with self.assertRaises(RuntimeError):
            t2t.license_decision("x", ["gpl-3.0"], True, {"x"})
        with self.assertRaises(RuntimeError):
            t2t.license_decision("x", ["mit", "gpl-3.0"], True, {"x"})


class TestEnvironmentAtImport(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_defaults_change_nothing(self):
        out = run_child("print(json.dumps([t2t.text_escape_settings(), t2t.stage2_set(), t2t.effective_extend_suffix(), t2t.RL_MAX_TARGET_TOKENS,"
                        " t2t.digit_mode(), t2t.display_text('a@sb')]))", {}, self.scratch)
        self.assertEqual(out, [None, "", "", None, False, "a@sb"])

    def test_escape_on_off_and_digits(self):
        on = run_child("print(json.dumps([t2t.text_escape_settings(), t2t.digit_mode(), t2t.display_text('a@sb')]))", {"T2T_TEXT_ESCAPE": "1"}, self.scratch)
        self.assertEqual(on, [{"version": "v1", "digits": False}, False, "a*b"])
        dig = run_child("print(json.dumps([t2t.text_escape_settings(), t2t.digit_mode(), t2t.target_cap_for('gsm8k'), t2t.target_cap_for('asqa'),"
                        " t2t.target_cap_for('nq_open')]))", {"T2T_TEXT_ESCAPE": "1", "T2T_TEXT_ESCAPE_DIGITS": "1"}, self.scratch)
        self.assertEqual(dig, [{"version": "v1", "digits": True}, True, 280, 333, 32])        # wide caps x1.75, asqa x1.3, caps without an entry stay
        for env in ({"T2T_TEXT_ESCAPE_DIGITS": "1"}, {"T2T_TEXT_ESCAPE": "2"}):
            with self.assertRaises(AssertionError):
                run_child("t2t.text_escape_settings()", env, self.scratch)

    def test_bad_extend_and_stage2_set(self):
        for env in ({"T2T_EXTEND_FROM": "long"},                                              # no run tag
                    {"T2T_RUN_TAG": "long", "T2T_EXTEND_FROM": "long"},                       # itself
                    {"T2T_RUN_TAG": "wide", "T2T_EXTEND_FROM": "long", "T2T_STAGE1_TAG": "x"},
                    {"T2T_STAGE2_SET": "huge"}, {"T2T_RL_MAX_TARGET_TOKENS": "zero"}):
            with self.assertRaises(AssertionError, msg=str(env)):
                run_child("pass", env, self.scratch)

    def test_mkrow_with_and_without_the_layer(self):
        code = ("a = t2t._mkrow('a*b ' + 'w ' * 200, 'x_1 | y', 'nq_open', aux='p|q*r')\n"
                "b = t2t._mkrow('q ' * 200, 'tgt', 'gsm8k', truncate_input=False)\n"
                "c = t2t._mkrow('short', 'tgt', 'gsm8k', truncate_input=False)\n"
                "print(json.dumps([a, b, c]))")
        off = run_child(code, {}, self.scratch)
        self.assertEqual(off[0]["target"], "x_1 | y")                                         # untouched when the layer is off
        self.assertEqual(off[0]["aux"], "p|q*r")
        self.assertEqual(len(off[0]["input"].split()), 96)                                    # the word cap still truncates, as before
        self.assertIsNone(off[1])                                                             # strict: a 200-word input is over gsm8k's cap of 180
        self.assertEqual(off[2]["input"], "short")
        on = run_child(code, {"T2T_TEXT_ESCAPE": "1"}, self.scratch)
        self.assertEqual(on[0]["target"], "x@u1 @p y")
        self.assertEqual(on[0]["aux"], "p|q@sr")                                              # aliases escaped one by one, separator kept
        self.assertTrue(on[0]["input"].startswith("a@sb "))
        self.assertEqual(len(on[0]["input"].split()), 96)                                     # the cap counts the original words

    def test_reward_is_measured_in_the_original_character_space(self):
        code = ("import os\n"
                "pairs = [('nq_open', 'x*2', 'x*2', ''), ('deepmind_math', '-3*f**2', '-3*f**3', ''), ('asqa', 'The a_b is here.', 'The a_b is here.', 'a_b|zzz'),"
                " ('gsm8k', 'It is 5*2 = 10. The answer is 10.', 'It is 5*2 = 10. The answer is 10.', '')]\n"
                "res = {}\n"
                "for src, p, g, aux in pairs:\n"
                "    os.environ['T2T_TEXT_ESCAPE'] = '0'\n"
                "    plain = t2t.compute_reward_metric(src, p, g, aux)\n"
                "    os.environ['T2T_TEXT_ESCAPE'] = '1'\n"
                "    esc = t2t.compute_reward_metric(src, t2t.escape_text(p), t2t.escape_text(g), t2t.escape_aux(aux))\n"
                "    res[src] = [plain, esc]\n"
                "print(json.dumps(res))")
        res = run_child(code, {}, self.scratch)
        for src, (plain, esc) in res.items():
            self.assertAlmostEqual(plain, esc, msg=src)
        self.assertEqual(res["nq_open"][1], 1.0)


class TestFullMode(unittest.TestCase):
    """T2T_WIDE_FULL (every row that fits, longer target caps, MATH levels 1 to 5), recorded in the meta and adopted by later stages."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_defaults_are_unchanged(self):
        out = run_child("print(json.dumps([t2t.WIDE_FULL, t2t.MATH_LEVELS, t2t.wide_target_caps() == t2t.WIDE_TARGET_CAPS, t2t.HYPERPARAMS['data']['orca_math_cap'],"
                        " t2t.HYPERPARAMS['data']['xsum_cap'], t2t.target_cap_for('orca_math')]))", {}, self.scratch)
        self.assertEqual(out, [False, [1, 2, 3], True, 40000, 10000, 192])

    def test_full_mode(self):
        out = run_child("print(json.dumps([t2t.WIDE_FULL, t2t.MATH_LEVELS, [t2t.HYPERPARAMS['data'][k] for k in ('orca_math_cap', 'xsum_cap', 'sciq_cap', 'gsm8k_cap', 'math_l1_3_cap')],"
                        " t2t.target_cap_for('orca_math'), t2t.target_cap_for('math_l1_3'), t2t.target_cap_for('xsum'), t2t.target_cap_for('asqa'), t2t.target_cap_for('nq_open')]))",
                        {"T2T_WIDE_FULL": "1"}, self.scratch)
        self.assertEqual(out, [True, [1, 2, 3, 4, 5], [None] * 5, 512, 384, 64, 256, 32])

    def test_math_levels_option(self):
        out = run_child("print(json.dumps(t2t.MATH_LEVELS))", {"T2T_MATH_LEVELS": "4,5"}, self.scratch)
        self.assertEqual(out, [4, 5])
        for bad in ("0", "6", "x", ","):
            with self.assertRaises(AssertionError, msg=bad):
                run_child("pass", {"T2T_MATH_LEVELS": bad}, self.scratch)

    def test_the_build_records_the_caps_and_later_stages_adopt_them(self):
        base = {"T2T_RUN_TAG": "wide-full", "T2T_EXTEND_FROM": "long", "T2T_TEXT_ESCAPE": "1", "T2T_WIDE_SOURCES": "orca_math,math_l1_3",
                "T2T_OVERRIDES": json.dumps({"data.wide_deepmind_train_rows": 10})}
        built = run_child(BASE_ROWS_CODE + "\nt2t.ensure_dataset_ready()\nprint(json.dumps(0))", {**base, "T2T_WIDE_FULL": "1"}, self.scratch)
        meta = json.load(open(os.path.join(self.scratch, "text_to_text_data", "compiled_wide-full.meta.json")))
        self.assertTrue(meta["full"])
        self.assertEqual(meta["target_caps"]["orca_math"], 512)
        self.assertEqual(meta["math_levels"], [1, 2, 3, 4, 5])
        self.assertEqual(meta["per_source"], {"orca_math": 3, "math_l1_3": 14})          # the 240-token answer is kept; MATH levels 1 and 5 of 7 subjects
        # a later stage: only the tag typed; the caps come from the meta
        out = run_child("print(json.dumps([t2t.WIDE_FULL, t2t.target_cap_for('orca_math'), t2t.target_cap_for('gsm8k'), t2t.target_cap_for('asqa')]))",
                        {"T2T_RUN_TAG": "wide-full"}, self.scratch)
        self.assertEqual(out, [False, 512, 256, 256])
        # a dataset built without full mode keeps the old caps
        out = run_child("print(json.dumps(t2t.target_cap_for('orca_math')))", {"T2T_RUN_TAG": "nothing-here"}, self.scratch)
        self.assertEqual(out, 192)

    def test_the_default_build_keeps_the_old_orca_row_count(self):
        base = {"T2T_RUN_TAG": "wide", "T2T_EXTEND_FROM": "long", "T2T_TEXT_ESCAPE": "1", "T2T_WIDE_SOURCES": "orca_math,math_l1_3",
                "T2T_OVERRIDES": json.dumps({"data.wide_deepmind_train_rows": 10})}
        run_child(BASE_ROWS_CODE + "\nt2t.ensure_dataset_ready()\nprint(json.dumps(0))", base, self.scratch)
        meta = json.load(open(os.path.join(self.scratch, "text_to_text_data", "compiled_wide.meta.json")))
        self.assertFalse(meta["full"])
        self.assertEqual(meta["per_source"], {"orca_math": 2, "math_l1_3": 7})
        self.assertEqual(meta["target_caps"]["orca_math"], 192)


class TestEpochWindows(unittest.TestCase):

    def rows(self, source, n):
        return [{"source": source, "input": f"{source}{i}", "target": "t", "aux": ""} for i in range(n)]

    def test_parse(self):
        self.assertEqual(t2t.parse_epoch_windows(""), {})
        self.assertEqual(t2t.parse_epoch_windows('{"xsum": 60000}'), {"xsum": 60000})
        for bad in ('[1]', '{"xsum": 0}', '{"xsum": 1.5}', '{"xsum": true}', '{}', 'not json'):
            with self.assertRaises(ValueError, msg=bad):
                t2t.parse_epoch_windows(bad)

    def test_pools_only_for_sources_larger_than_their_window_and_deterministic(self):
        rows = self.rows("a", 10) + self.rows("b", 3) + self.rows("c", 20)
        pools = t2t.build_window_pools(rows, {"a": 4, "b": 5}, seed=1)
        self.assertEqual(set(pools), {"a"})                               # b has fewer rows than its window; c is not windowed
        self.assertEqual(len(pools["a"]), 10)
        self.assertEqual([r["input"] for r in pools["a"]], [r["input"] for r in t2t.build_window_pools(rows, {"a": 4}, seed=1)["a"]])
        self.assertNotEqual([r["input"] for r in pools["a"]], [r["input"] for r in t2t.build_window_pools(rows, {"a": 4}, seed=2)["a"]])

    def test_windows_have_a_constant_size_and_cover_the_pool_before_repeating(self):
        pools = t2t.build_window_pools(self.rows("a", 10), {"a": 4}, seed=0)
        epochs = [t2t.window_rows_for_epoch(pools, {"a": 4}, e) for e in range(5)]
        self.assertTrue(all(len(w) == 4 for w in epochs))
        first_three = [r["input"] for e in range(3) for r in epochs[e]]                  # 12 draws from a pool of 10
        self.assertEqual(len(set(first_three[:10])), 10)                                 # every row once before any repeats
        self.assertEqual(sorted(set(first_three)), sorted(r["input"] for r in pools["a"]))
        self.assertEqual([r["input"] for r in t2t.window_rows_for_epoch(pools, {"a": 4}, 3)], [r["input"] for r in epochs[3]])     # a function of the epoch

    def test_two_windowed_sources(self):
        pools = t2t.build_window_pools(self.rows("a", 9) + self.rows("b", 7), {"a": 3, "b": 5}, seed=0)
        w = t2t.window_rows_for_epoch(pools, {"a": 3, "b": 5}, 1)
        self.assertEqual(sorted({r["source"] for r in w}), ["a", "b"])
        self.assertEqual(len(w), 8)


class TestRowFilter(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_problems(self):
        code = ("rows = {'ok': {'input': 'What is 2 plus 2?', 'target': 'It is 4. The answer is 4.'},\n"
                "        'long': {'input': 'q', 'target': ' '.join(['word'] * 400)},\n"
                "        'cjk': {'input': 'q', 'target': 'answer \\u4e2d\\u6587'},\n"
                "        'cjk_in': {'input': '\\u4e2d\\u6587 question', 'target': 'a'},\n"
                "        'math': {'input': 'q', 'target': 'x = 3*(g - 837) so \\\\frac{1}{2}.'}}\n"
                "print(json.dumps({k: t2t.wide_row_problem('gsm8k', v) for k, v in rows.items()}))")
        for env in ({}, {"T2T_TEXT_ESCAPE": "1"}):
            out = run_child(code, env, self._tmp.name)
            self.assertEqual(out, {"ok": None, "long": "long", "cjk": "unknown", "cjk_in": "unknown", "math": None}, msg=str(env))

    def test_digit_arm_needs_its_longer_form_to_fit(self):
        # about 120 digit tokens when split, about 40 otherwise: fits gsm8k's 160 in the plain forms, not in the digit form's 280 -> check both caps
        number_heavy = " ".join(["12345678"] * 60)
        code = f"print(json.dumps(t2t.wide_row_problem('gsm8k', {{'input': 'q', 'target': {number_heavy!r}}})))"
        plain = run_child(code, {"T2T_TEXT_ESCAPE": "1"}, self._tmp.name)
        digit = run_child(code, {"T2T_TEXT_ESCAPE": "1", "T2T_TEXT_ESCAPE_DIGITS": "1"}, self._tmp.name)
        self.assertEqual(plain, "long")                   # 60 numbers x 3 pieces is already over 158 tokens in the plain form
        self.assertEqual(digit, "long")
        short = " ".join(["1234"] * 30)
        code = f"print(json.dumps(t2t.wide_row_problem('gsm8k', {{'input': 'q', 'target': {short!r}}})))"
        self.assertIsNone(run_child(code, {"T2T_TEXT_ESCAPE": "1"}, self._tmp.name))
        self.assertIsNone(run_child(code, {"T2T_TEXT_ESCAPE": "1", "T2T_TEXT_ESCAPE_DIGITS": "1"}, self._tmp.name))


class TestLoaders(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch = self._tmp.name
        self.env = {"T2T_ALLOW_NONCOMMERCIAL": "1", "T2T_ALLOW_UNVERIFIED_LICENSE": "esnli_expl,xsum"}

    def tearDown(self):
        self._tmp.cleanup()

    def load(self, names, extra_env=None):
        code = (f"out = {{}}\nfor n in {names!r}:\n    out[n] = t2t.WIDE_LOADERS[n](t2t.HYPERPARAMS)\n"
                "print(json.dumps({'rows': out, 'licenses': t2t._LICENSE_LOG, 'drops': t2t._WIDE_DROPS}))")
        return run_child(code, {**self.env, **(extra_env or {})}, self.scratch)

    def test_gsm8k(self):
        out = self.load(["gsm8k"])
        rows = out["rows"]["gsm8k"]
        self.assertEqual(sorted(r["target"] for r in rows),
                         ["She has 2*6 = 12 pens. The answer is 12.", "Tom has 5+3 = 8 apples. The answer is 8."])   # annotations gone, one line
        self.assertEqual(out["drops"]["gsm8k"]["empty_or_over_input_cap"], 2)                                         # the 200-word question and the empty answer
        self.assertTrue(all(r["source"] == "gsm8k" for r in rows))
        self.assertEqual(out["licenses"]["gsm8k"]["decision"], "ok")

    def test_gsm8k_with_the_layer(self):
        rows = self.load(["gsm8k"], {"T2T_TEXT_ESCAPE": "1"})["rows"]["gsm8k"]
        self.assertIn("She has 2@s6 = 12 pens. The answer is 12.", [r["target"] for r in rows])

    def test_orca_math_drops_overlap_with_the_benchmark_and_long_answers(self):
        out = self.load(["orca_math"])
        inputs = sorted(r["input"] for r in out["rows"]["orca_math"])
        self.assertEqual(inputs, ["What is 7 plus 8?", "What is 9 minus 4?"])        # the GSM8K-test question and the 800-word answer are gone
        self.assertEqual(out["drops"]["orca_math"]["long"], 2)                        # the 800-word answer and the 240-token one (cap 192)

    def test_math_keeps_levels_1_to_3_only(self):
        rows = self.load(["math_l1_3"])["rows"]["math_l1_3"]
        self.assertEqual(len(rows), 7)                                                # one level-1 problem per subject
        self.assertTrue(all("boxed" in r["target"] for r in rows))
        escaped = self.load(["math_l1_3"], {"T2T_TEXT_ESCAPE": "1"})["rows"]["math_l1_3"]
        self.assertTrue(all("We compute $x@c2 = 4$ so $x=@bboxed@o2@e$." == r["target"] for r in escaped))
        self.assertTrue(all("\\" not in r["target"] and "{" not in r["target"] and "^" not in r["target"] for r in escaped))

    def test_dolly_keeps_the_context_categories(self):
        rows = self.load(["dolly_ctx"])["rows"]["dolly_ctx"]
        self.assertEqual(sorted(r["target"] for r in rows), ["A cat sat on a warm mat.", "The cat."])
        self.assertTrue(all(" Context: " in r["input"] for r in rows))

    def test_sciq_and_arc_and_ecqa_and_esnli_and_xsum(self):
        out = self.load(["sciq", "arc", "ecqa", "esnli_expl", "xsum"])["rows"]
        self.assertEqual(sorted((r["input"], r["target"]) for r in out["sciq"]),
                         [("Bare question?", "yes"), ("What do plants absorb? Context: Plants absorb carbon dioxide.", "carbon dioxide")])
        self.assertEqual(sorted((r["input"], r["target"]) for r in out["arc"]),
                         [("Easy one? Options: 1) 1; 2) 2; 3) 3", "2"), ("Which warms hands fastest? Options: A) dry palms; B) wet palms", "dry palms")])
        self.assertEqual([(r["input"], r["target"]) for r in out["ecqa"]],
                         [("What might a person see? Options: mess; joy; jail; guilt; cake", "mess. A killing leaves a mess. It is bloody.")])
        self.assertEqual(sorted(r["target"] for r in out["esnli_expl"]), ["entailment, because running is moving", "neutral, because he may not race"])
        self.assertEqual([r["target"] for r in out["xsum"]], ["Floods hit a town."])

    def test_the_license_gate_stops_a_build_without_the_switches(self):
        with self.assertRaises(AssertionError) as cm:
            run_child("t2t.WIDE_LOADERS['sciq'](t2t.HYPERPARAMS)", {}, self.scratch)
        self.assertIn("T2T_ALLOW_NONCOMMERCIAL", str(cm.exception))
        with self.assertRaises(AssertionError) as cm:
            run_child("t2t.WIDE_LOADERS['xsum'](t2t.HYPERPARAMS)", {"T2T_ALLOW_NONCOMMERCIAL": "1"}, self.scratch)
        self.assertIn("T2T_ALLOW_UNVERIFIED_LICENSE", str(cm.exception))

    def test_caps_apply(self):
        out = run_child("print(json.dumps(len(t2t.load_gsm8k(1))))", self.env, self.scratch)
        self.assertEqual(out, 1)


NEW_SOURCES = ["dolly_open", "oasst1", "quartz", "squad_v2", "hotpot_qa", "ruletaker", "strategyqa", "ultrachat"]


class TestBalancedMixSources(unittest.TestCase):
    """Round 44: the eight sources of the balanced mix (tag wide-bal). Registered and usable by a dataset built with them, but opt-in: the default of T2T_WIDE_SOURCES is still the
    eleven of Rounds 28 to 39, so no earlier arm changes what it builds."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def load(self, names, extra_env=None):
        code = (f"out = {{}}\nfor n in {names!r}:\n    out[n] = t2t.WIDE_LOADERS[n](t2t.HYPERPARAMS)\n"
                "print(json.dumps({'rows': out, 'licenses': t2t._LICENSE_LOG, 'drops': t2t._WIDE_DROPS}))")
        return run_child(code, extra_env or {}, self.scratch)          # NO license switch in the environment

    # ---- registry and defaults
    def test_registered_with_caps_and_opt_in_only(self):
        self.assertTrue(set(NEW_SOURCES) <= t2t.WIDE_SOURCES)
        self.assertEqual(len(t2t.DEFAULT_WIDE_SOURCES), 11)
        self.assertFalse(set(NEW_SOURCES) & set(t2t.DEFAULT_WIDE_SOURCES))
        for s in NEW_SOURCES:
            self.assertIn(s, t2t.WIDE_TARGET_CAPS)
            self.assertIn(s, t2t.FULL_TARGET_CAPS)
            self.assertIn(s, t2t.WIDE_INPUT_LENS)
        out = run_child("print(json.dumps([t2t.selected_wide_sources(), len(t2t.selected_wide_sources())]))", {}, self.scratch)
        self.assertEqual(out[1], 11)                                                                    # unset: the eleven, not nineteen
        self.assertEqual(out[0], sorted(t2t.DEFAULT_WIDE_SOURCES))
        named = run_child("print(json.dumps(t2t.selected_wide_sources()))", {"T2T_WIDE_SOURCES": ",".join(NEW_SOURCES)}, self.scratch)
        self.assertEqual(named, NEW_SOURCES)

    def test_the_four_big_pools_keep_an_explicit_cap_even_in_a_full_build_and_the_small_ones_take_every_row(self):
        out = run_child("print(json.dumps({k: t2t.HYPERPARAMS['data'][k + '_cap'] for k in ['dolly_open', 'oasst1', 'quartz', 'squad_v2', 'hotpot_qa', 'ruletaker', 'strategyqa', 'ultrachat']}))",
                        {"T2T_WIDE_FULL": "1"}, self.scratch)
        self.assertEqual(out, {"dolly_open": None, "oasst1": None, "quartz": None, "squad_v2": 40000, "hotpot_qa": 40000, "ruletaker": 40000, "strategyqa": None, "ultrachat": 100000})

    def test_the_build_launchers_list_is_the_registered_names(self):
        with open(os.path.join(ROOT, "tools/build_wide_dataset.sh")) as f:
            self.assertIn('NEW_SOURCES="${NEW_SOURCES:-' + ",".join(NEW_SOURCES) + '}"', f.read())

    # ---- the row builders (pure)
    def test_dolly_open_keeps_only_rows_without_a_context(self):
        b = t2t.build_dolly_open_row
        self.assertIsNone(b({"instruction": "i", "context": "A passage.", "response": "r"}))
        self.assertIsNone(b({"instruction": "i", "context": "", "response": ""}))
        row = b({"instruction": "Give me  ideas.", "context": "  ", "response": "Bring bread.\nBring cheese"})
        self.assertEqual((row["input"], row["target"], row["source"]), ("Give me ideas.", "Bring bread. Bring cheese.", "dolly_open"))

    def test_oasst1_pairs_are_the_best_english_reply_to_a_top_level_english_prompt(self):
        def m(i, parent, role, lang="en", rank=None, text="t", **kw):
            return {"message_id": i, "parent_id": parent, "role": role, "lang": lang, "rank": rank, "text": text, "deleted": False, "review_result": True, **kw}
        msgs = [m("p", None, "prompter", text="Q"), m("a", "p", "assistant", rank=0, text="A"), m("b", "p", "assistant", rank=1, text="B"),
                m("p2", None, "prompter", lang="es"), m("a2", "p2", "assistant", lang="es", rank=0),
                m("q", "a", "prompter"), m("c", "q", "assistant", rank=0),                                     # a later turn
                m("p3", None, "prompter", deleted=True), m("a3", "p3", "assistant", rank=0),
                m("p4", None, "prompter"), m("a4", "p4", "assistant", rank=0, deleted=True), m("a5", "p4", "assistant", rank=0, review_result=False),
                m("a6", "missing", "assistant", rank=0)]
        self.assertEqual(t2t.oasst1_pairs(msgs), [("Q", "A")])
        row = t2t.build_oasst1_row(("Why?\nBecause.", "Line one\nLine two"))
        self.assertEqual((row["input"], row["target"], row["source"]), ("Why? Because.", "Line one. Line two.", "oasst1"))

    def test_quartz_hotpot_ruletaker_strategyqa_squad_ultrachat_rows(self):
        q = t2t.build_quartz_row({"question": "Will it sink?", "choices": {"text": ["no", "yes"], "label": ["A", "B"]}, "answerKey": "B", "para": "Dense things sink."})
        self.assertEqual((q["input"], q["target"]), ("Will it sink? Context: Dense things sink. Options: A) no; B) yes", "yes"))
        self.assertIsNone(t2t.build_quartz_row({"question": "q", "choices": {"text": ["a"], "label": ["A"]}, "answerKey": "Z", "para": "p"}))
        self.assertEqual(t2t.build_quartz_row({"question": "q", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "A", "para": ""})["input"], "q Options: A) a; B) b")
        s = t2t.build_squad_v2_row({"question": "Who?", "context": "The cow  lived.", "answers": {"text": ["the cow", "cow"], "answer_start": [0, 4]}})
        self.assertEqual((s["input"], s["target"]), ("Who? Context: The cow lived.", "the cow"))
        self.assertIsNone(t2t.build_squad_v2_row({"question": "Who?", "context": "c", "answers": {"text": [], "answer_start": []}}))
        r = {"question": "Which is older?", "answer": "A", "supporting_facts": {"title": ["A", "B", "Missing", "A"], "sent_id": [1, 0, 0, 9]},
             "context": {"title": ["A", "B"], "sentences": [["A starts.", " A was founded in 1900."], [" B was founded in 1950."]]}}
        self.assertEqual(t2t.hotpot_gold_context(r), "A was founded in 1900. B was founded in 1950.")        # an unknown title and an out-of-range sentence are skipped
        self.assertEqual(t2t.build_hotpot_qa_row(r)["input"], "Which is older? Context: A was founded in 1900. B was founded in 1950.")
        self.assertIsNone(t2t.build_hotpot_qa_row({**r, "supporting_facts": {"title": [], "sent_id": []}}))
        rt = t2t.build_ruletaker_row({"context": "Anne is big.", "question": "Anne is not big.", "label": "not entailment", "config": "depth-0"})
        self.assertEqual((rt["input"], rt["target"]), ("Anne is not big. Context: Anne is big.", "not entailment"))
        sq = t2t.build_strategyqa_row({"question": "Can a bird fly?", "answer": "True", "facts": ["Birds have wings.", "Wings allow flight."]})
        self.assertEqual((sq["input"], sq["target"]), ("Can a bird fly? Facts: Birds have wings. Wings allow flight.", "yes"))
        self.assertEqual(t2t.build_strategyqa_row({"question": "q", "answer": "False", "facts": ""})["target"], "no")
        self.assertIsNone(t2t.build_strategyqa_row({"question": "q", "answer": "", "facts": "f"}))
        u = t2t.build_ultrachat_row({"messages": [{"role": "user", "content": "Tell me\nabout owls"}, {"role": "assistant", "content": "Owls hunt."}, {"role": "user", "content": "More?"}]})
        self.assertEqual((u["input"], u["target"]), ("Tell me. about owls.", "Owls hunt."))                     # the first exchange only; _join_lines stops the last line too
        self.assertIsNone(t2t.build_ultrachat_row({"messages": [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]}))
        self.assertIsNone(t2t.build_ultrachat_row({"messages": [{"role": "user", "content": "alone"}]}))

    def test_a_row_whose_input_is_over_the_word_cap_is_dropped_not_cut(self):
        long = " ".join(["word"] * 400)
        for name, row in (("dolly_open", t2t.build_dolly_open_row({"instruction": long, "context": "", "response": "r"})),
                          ("oasst1", t2t.build_oasst1_row((long, "a"))),
                          ("squad_v2", t2t.build_squad_v2_row({"question": "q", "context": long, "answers": {"text": ["a"], "answer_start": [0]}})),
                          ("ruletaker", t2t.build_ruletaker_row({"context": long, "question": "q", "label": "entailment"})),
                          ("ultrachat", t2t.build_ultrachat_row({"messages": [{"role": "user", "content": long}, {"role": "assistant", "content": "a"}]})),
                          ("quartz", t2t.build_quartz_row({"question": "q", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "A", "para": long})),
                          ("strategyqa", t2t.build_strategyqa_row({"question": long, "answer": "True", "facts": ""})),
                          ("hotpot_qa", t2t.build_hotpot_qa_row({"question": long, "answer": "a", "supporting_facts": {"title": ["A"], "sent_id": [0]},
                                                                 "context": {"title": ["A"], "sentences": [["s."]]}}))):
            self.assertIsNone(row, name)                                                                       # the answer depends on the end of the passage: a cut row would be unanswerable

    # ---- the loaders against recorded rows (no network)
    def test_every_loader_passes_the_gate_with_no_switch_and_keeps_the_rows_that_fit(self):
        out = self.load(NEW_SOURCES)
        self.assertEqual({k: v["decision"] for k, v in out["licenses"].items()}, {s: "ok" for s in NEW_SOURCES})
        self.assertEqual(out["licenses"]["oasst1"], {"repo": "OpenAssistant/oasst1", "license": ["apache-2.0"], "decision": "ok"})
        self.assertEqual(out["licenses"]["dolly_open"]["repo"], "databricks/databricks-dolly-15k")
        got = {s: sorted((r["input"], r["target"]) for r in out["rows"][s]) for s in NEW_SOURCES}
        self.assertEqual(got["dolly_open"], [("Give me ideas for a picnic.", "Bring bread. Bring cheese."), ("Name a color.", "Blue."),
                                             ("Why is the sky blue?", "Because of Rayleigh scattering.")])         # rows with a context (dolly_ctx's) and the empty response are not here
        self.assertEqual(got["oasst1"], [("What is a lighthouse?", "A tower with a light. It guides ships.")])
        self.assertEqual(len(got["quartz"]), 2)                                                                 # train and validation, the unlabelled row dropped
        self.assertEqual(got["squad_v2"], [("Where was it warm? Context: The cow lived in a small town. It was warm.", "in the town"),
                                           ("Who lived in the town? Context: The cow lived in a small town. It was warm.", "the cow")])      # read from the parquet stand-in
        self.assertEqual(got["hotpot_qa"], [("Which is older, A or B? Context: A was founded in 1900. B was founded in 1950.", "A")])
        self.assertEqual(sorted(t for _, t in got["ruletaker"]), ["entailment", "not entailment"])
        self.assertEqual(sorted(t for _, t in got["strategyqa"]), ["no", "yes"])
        self.assertEqual(got["ultrachat"], [("Tell me about owls.", "Owls hunt at night. They have big eyes.")])
        for s in NEW_SOURCES:
            self.assertTrue(all(r["source"] == s for r in out["rows"][s]), s)


class TestLicenseCleanSources(unittest.TestCase):
    """Round 39: qasc (CC BY 4.0) and cnn_dailymail (Apache-2.0) replace sciq (CC BY-NC 3.0) and xsum (card says 'unknown') in a paper-safe build:
    their cards carry a tag the gate accepts, so a build needs no license switch at all. sciq and xsum stay registered (the wide-full dataset
    and the weights trained on it refer to them)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def load(self, names, extra_env=None):
        code = (f"out = {{}}\nfor n in {names!r}:\n    out[n] = t2t.WIDE_LOADERS[n](t2t.HYPERPARAMS)\n"
                "print(json.dumps({'rows': out, 'licenses': t2t._LICENSE_LOG, 'drops': t2t._WIDE_DROPS}))")
        return run_child(code, extra_env or {}, self.scratch)          # NO license switch in the environment

    def test_both_pass_the_gate_with_no_switch(self):
        out = self.load(["qasc", "cnn_dailymail"])
        self.assertEqual({k: v["decision"] for k, v in out["licenses"].items()}, {"qasc": "ok", "cnn_dailymail": "ok"})
        self.assertEqual(out["licenses"]["qasc"], {"repo": "allenai/qasc", "license": ["cc-by-4.0"], "decision": "ok"})
        self.assertEqual(out["licenses"]["cnn_dailymail"], {"repo": "abisee/cnn_dailymail", "license": ["apache-2.0"], "decision": "ok"})

    def test_qasc_rows(self):
        out = self.load(["qasc"])
        self.assertEqual(sorted((r["input"], r["target"]) for r in out["rows"]["qasc"]), [
            ("A row without facts? Options: A) a; B) b", "b"),
            ("What type of water formation is formed by clouds? Context: beads of water are formed by water vapor condensing. Clouds are made of water vapor. "
             "Options: A) pearls; B) streams; C) shells; D) diamonds; E) rain; F) beads; G) cooled; H) liquid", "beads")])
        self.assertEqual(out["drops"]["qasc"]["empty_or_over_input_cap"], 1)                         # the unlabelled test-split row
        self.assertTrue(all(r["source"] == "qasc" for r in out["rows"]["qasc"]))

    def test_cnn_dailymail_rows(self):
        out = self.load(["cnn_dailymail"])
        self.assertEqual(sorted((r["input"], r["target"]) for r in out["rows"]["cnn_dailymail"]), [
            ("A survivalist is hoping to outlast the Apocalypse. He has built a bunker.",                    # byline and time stamps are gone
             "Survivalist builds a bunker. He hopes to outlast the end of the world."),                     # bullets joined, no space before the stop
            ("LONDON, England (Reuters) -- Harry Potter star Daniel Radcliffe gains access to a fortune.", "Star gets a fortune.")])
        self.assertEqual(out["drops"]["cnn_dailymail"]["empty_or_over_input_cap"], 1)                # the row with empty highlights

    def test_the_word_cap_cuts_a_long_article_and_keeps_the_start(self):
        code = ("row = t2t.build_cnn_dailymail_row({'article': ' '.join(f'w{i}' for i in range(500)), 'highlights': 'A summary .'})\n"
                "print(json.dumps([len(row['input'].split()), row['input'].split()[0], row['input'].split()[-1], row['target']]))")
        self.assertEqual(run_child(code, {}, self.scratch), [220, "w0", "w219", "A summary."])

    def test_clean_cnn_article_strips_only_the_leading_byline(self):
        c = t2t.clean_cnn_article
        stamp = "By . Daily Mail Reporter . PUBLISHED: . 04:54 EST, 5 July 2012 . | . UPDATED: . 05:22 EST, 5 July 2012 . Running for Mayor? Alex Baldwin, pictured last week."
        self.assertEqual(c(stamp), "Running for Mayor? Alex Baldwin, pictured last week.")
        self.assertEqual(c("By . Associated Press and Helen Pow . PUBLISHED: . 01:54 EST, 26 November 2013 . | . UPDATED: . 01:59 EST, 26 November 2013 . Anti-virus software entrepreneur."),
                         "Anti-virus software entrepreneur.")
        self.assertEqual(c("By . Pa Reporter . Josh Cobb has continued the Leicestershire exodus."), "Josh Cobb has continued the Leicestershire exodus.")
        self.assertEqual(c("By . Marcus Townend for MailOnline . Kingman’s place in the line-up has been thrown into doubt."),
                         "Kingman’s place in the line-up has been thrown into doubt.")
        self.assertEqual(c("By . Nelson Groom For Daily Mail Australia . While you were snoring."), "While you were snoring.")
        for untouched in ("(CNN) -- Manchester City's million dollar summer signings were paraded.",
                          "LONDON, England (Reuters) -- Harry Potter star gains access to a fortune.",
                          "A new cosmetics ad goes against the typical girl-power creed.",
                          "By the way . this is not a byline.",
                          "She wrote it. By . Leon Watson . PUBLISHED: . 10:31 EST, 26 November 2013 . | . UPDATED: . 12:59 EST, 26 November 2013 . later",   # not leading
                          "By . Anonymous ."):                                                                                      # nothing would be left
            self.assertEqual(c(untouched), untouched)

    def test_clean_cnn_highlights(self):
        h = t2t.clean_cnn_highlights
        self.assertEqual(h("Blind Hong Kong student learned to read Braille using her lips .\nTsang Tsz-Kwan is unable to read Braille .\nShe scored top marks ."),
                         "Blind Hong Kong student learned to read Braille using her lips. Tsang Tsz-Kwan is unable to read Braille. She scored top marks.")
        self.assertEqual(h("In recent high profile cases -- Zimmerman, Anthony, O.J. -- verdict didn't always match popular sentiment ."),
                         "In recent high profile cases -- Zimmerman, Anthony, O.J. -- verdict didn't always match popular sentiment.")      # inner stops stay
        self.assertEqual(h("No spaced stop here."), "No spaced stop here.")
        self.assertEqual(h("A line without a stop\nand another"), "A line without a stop. and another.")                                         # _join_lines adds one to each

    def test_the_tables_know_the_new_sources_and_keep_the_old_ones(self):
        self.assertEqual((t2t.WIDE_TARGET_CAPS["qasc"], t2t.WIDE_TARGET_CAPS["cnn_dailymail"]), (32, 128))
        self.assertEqual((t2t.FULL_TARGET_CAPS["qasc"], t2t.FULL_TARGET_CAPS["cnn_dailymail"]), (32, 128))
        self.assertEqual((t2t.input_len_cap("qasc"), t2t.input_len_cap("cnn_dailymail")), (140, 220))
        self.assertTrue({"qasc", "cnn_dailymail", "sciq", "xsum"} <= t2t.WIDE_SOURCES)
        self.assertEqual((t2t.HYPERPARAMS["data"]["qasc_cap"], t2t.HYPERPARAMS["data"]["cnn_dailymail_cap"]), (None, 10_000))     # the non-full defaults
        self.assertEqual((t2t.HYPERPARAMS["data"]["sciq_cap"], t2t.HYPERPARAMS["data"]["xsum_cap"]), (11_000, 10_000))             # untouched

    def test_a_full_build_takes_every_row_of_both(self):
        code = ("print(json.dumps([t2t.HYPERPARAMS['data'][k] for k in ('qasc_cap', 'cnn_dailymail_cap', 'sciq_cap', 'xsum_cap')]"
                " + [t2t.target_cap_for('cnn_dailymail'), t2t.target_cap_for('qasc')]))")
        self.assertEqual(run_child(code, {"T2T_WIDE_FULL": "1"}, self.scratch), [None, None, None, None, 128, 32])

    def test_the_old_sources_are_still_refused_without_their_switches(self):
        for name, word in (("sciq", "T2T_ALLOW_NONCOMMERCIAL"), ("xsum", "T2T_ALLOW_UNVERIFIED_LICENSE")):
            with self.assertRaises(AssertionError) as cm:
                run_child(f"t2t.WIDE_LOADERS[{name!r}](t2t.HYPERPARAMS)", {}, self.scratch)
            self.assertIn(word, str(cm.exception))


BASE_ROWS_CODE = r'''
import csv, os
def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=t2t.CSV_FIELDS); w.writeheader(); w.writerows(rows)
os.makedirs(t2t.DATA_DIR, exist_ok=True)
base_train, base_val = [], []
for i in range(40):
    base_train.append({"input": f"dm question {i} *", "target": "b'-%d*f**3\\n'" % i, "source": "deepmind_math", "aux": ""})
for i in range(4):
    base_val.append({"input": f"dm val question {i}", "target": "b'%d\\n'" % i, "source": "deepmind_math", "aux": ""})
for i in range(10):
    base_train.append({"input": f"who wrote book_{i}?", "target": "Author %d" % i, "source": "trivia_qa", "aux": "Author %d|A_%d" % (i, i)})
for i in range(3):
    base_val.append({"input": f"val who wrote book_{i}?", "target": "Author", "source": "trivia_qa", "aux": ""})
base_train.append({"input": "ambiguous?", "target": "long answer with # and ~", "source": "asqa", "aux": "x|y_z"})
write(os.path.join(t2t.DATA_DIR, "train_long.csv"), base_train)
write(os.path.join(t2t.DATA_DIR, "val_long.csv"), base_val)
write(os.path.join(t2t.DATA_DIR, "compiled_long.csv"), base_train + base_val)
with open(os.path.join(t2t.DATA_DIR, "compiled_long.meta.json"), "w") as f:
    json.dump({"caps": {"max_input_len": 96, "input_len_overrides": {"logi_glue": 384}}, "rows": 58}, f)
with open(os.path.join(t2t.STATE_DIR, "text_to_text_progress_long.json"), "w") as f:
    json.dump({"completed": ["tune", "screen", "train_stage1", "train_stage2"]}, f)
os.makedirs(t2t.WEIGHTS_DIR, exist_ok=True)
open(os.path.join(t2t.WEIGHTS_DIR, "t2t_stage1_long_expert_registry_best_epoch_0019_complete_valLoss2.1586.pt"), "wb").close()
'''


class TestExtensionBuild(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch = self._tmp.name
        self.env = {"T2T_RUN_TAG": "wide", "T2T_EXTEND_FROM": "long", "T2T_TEXT_ESCAPE": "1", "T2T_WIDE_SOURCES": "gsm8k,dolly_ctx",
                    "T2T_OVERRIDES": json.dumps({"data.wide_deepmind_train_rows": 10})}

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, extra_env=None, tail=""):
        code = BASE_ROWS_CODE + "\nt2t.ensure_dataset_ready()\n" + textwrap.dedent(tail)
        return run_child(code, {**self.env, **(extra_env or {})}, self.scratch)

    def read_csv(self, name):
        import csv
        with open(os.path.join(self.scratch, "text_to_text_data", name), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_extension_keeps_the_base_split_and_adds_only_the_new_sources(self):
        self.build(tail="print(json.dumps(0))")
        train, val = self.read_csv("train_wide.csv"), self.read_csv("val_wide.csv")
        compiled = self.read_csv("compiled_wide.csv")
        self.assertEqual({r["source"] for r in compiled}, {"gsm8k", "dolly_ctx"})                     # only the new sources
        by = lambda rows, s: [r for r in rows if r["source"] == s]
        self.assertEqual(len(by(train, "deepmind_math")), 10)                                          # reduced from 40 by wide_deepmind_train_rows
        self.assertEqual(len(by(val, "deepmind_math")), 4)                                             # every base validation row kept
        self.assertEqual(len(by(train, "trivia_qa")), 10)
        self.assertEqual(len(by(val, "trivia_qa")), 3)
        # base validation rows never appear in training, base training rows never in validation
        self.assertFalse({r["input"] for r in val if r["source"] in ("deepmind_math", "trivia_qa")} & {r["input"] for r in train})
        # the layer was applied to the copied rows (and bytes literals decoded first)
        dm = by(train, "deepmind_math")[0]
        self.assertIn("@s", dm["input"] + dm["target"])
        self.assertNotIn("b'", dm["target"])
        trivia = [r for r in train if r["source"] == "trivia_qa"][0]
        self.assertIn("book@u", trivia["input"])
        self.assertIn("|", trivia["aux"])                                                              # separator kept
        asqa = by(train, "asqa")[0]
        self.assertEqual(asqa["target"], "long answer with @h and @t")
        self.assertEqual(asqa["aux"], "x|y@uz")
        # the new sources were split too
        self.assertTrue(by(train, "gsm8k") or by(val, "gsm8k"))
        self.assertTrue(by(val, "dolly_ctx"))

    def test_meta_records_what_a_later_stage_needs(self):
        self.build(tail="print(json.dumps(0))")
        with open(os.path.join(self.scratch, "text_to_text_data", "compiled_wide.meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["extends"], "long")
        self.assertEqual(meta["stage2_set"], "wide")
        self.assertEqual(meta["text_escape"], {"version": "v1", "digits": False})
        self.assertEqual(meta["wide_sources"], ["gsm8k", "dolly_ctx"])
        self.assertEqual(meta["caps"]["input_len_overrides"]["logi_glue"], 384)                       # the base caps carried over
        self.assertEqual(meta["caps"]["input_len_overrides"]["gsm8k"], 180)
        self.assertEqual(meta["licenses"]["gsm8k"]["license"], ["mit"])
        self.assertIn("kept", meta["dropped"]["gsm8k"])

    def test_a_build_of_the_license_clean_sources_needs_no_switch_and_records_only_ok(self):
        import t2t_replay
        self.build({"T2T_WIDE_SOURCES": "gsm8k,qasc,cnn_dailymail"}, tail="print(json.dumps(0))")        # self.env sets no license switch
        with open(os.path.join(self.scratch, "text_to_text_data", "compiled_wide.meta.json")) as f:
            meta = json.load(f)
        self.assertEqual({s: v["decision"] for s, v in meta["licenses"].items()}, {"gsm8k": "ok", "qasc": "ok", "cnn_dailymail": "ok"})
        self.assertEqual(t2t_replay.clean_wide_sources(meta), ["gsm8k", "qasc", "cnn_dailymail"])        # `wide` in a replay list would take all three
        self.assertEqual(t2t_replay.flagged_wide_sources(meta), {})                                      # and nothing needs a license decision
        self.assertEqual((meta["target_caps"]["cnn_dailymail"], meta["target_caps"]["qasc"]), (128, 32))
        self.assertEqual((meta["caps"]["input_len_overrides"]["cnn_dailymail"], meta["caps"]["input_len_overrides"]["qasc"]), (220, 140))
        compiled = self.read_csv("compiled_wide.csv")
        self.assertEqual({r["source"] for r in compiled}, {"gsm8k", "qasc", "cnn_dailymail"})
        self.assertFalse(any("PUBLISHED" in r["input"] for r in compiled))                                # the byline was stripped before the rows were written
        self.assertTrue(any(r["source"] == "cnn_dailymail" for r in self.read_csv("val_wide.csv")))     # and the new sources were split into validation too

    def test_the_base_dataset_is_not_modified(self):
        self.build(tail="print(json.dumps(0))")
        base = os.path.join(self.scratch, "text_to_text_data")
        with open(os.path.join(base, "train_long.csv")) as f:
            text = f.read()
        self.assertIn("b'-3*f**3\\n'", text)                                                           # still the bytes literal, unescaped
        self.assertFalse(os.path.exists(os.path.join(base, "val_long.csv.bak")))

    def test_second_call_is_a_noop_and_later_stages_adopt_the_recording(self):
        self.build(tail="print(json.dumps(0))")
        later = {"T2T_RUN_TAG": "wide"}            # nothing else typed: no extend, no escape, no stage-2 set
        code = ("t2t.ensure_dataset_ready()\n"
                "print(json.dumps([t2t.text_escape_settings(), t2t.stage2_set(), sorted(t2t.stage2_sources() & t2t.WIDE_SOURCES),"
                " t2t.effective_extend_suffix(), t2t.extended_stage1_prefix()]))")
        out = run_child(code, later, self.scratch)
        self.assertEqual(out, [{"version": "v1", "digits": False}, "wide", sorted(t2t.WIDE_SOURCES), "_long", "t2t_stage1_long"])

    def test_a_contradicting_text_layer_setting_stops_the_run(self):
        self.build(tail="print(json.dumps(0))")
        with self.assertRaises(AssertionError) as cm:
            run_child("t2t.ensure_dataset_ready()", {"T2T_RUN_TAG": "wide", "T2T_TEXT_ESCAPE": "0"}, self.scratch)
        self.assertIn("text layer", str(cm.exception))
        with self.assertRaises(AssertionError):
            run_child("t2t.ensure_dataset_ready()", {"T2T_RUN_TAG": "wide", "T2T_TEXT_ESCAPE": "1", "T2T_TEXT_ESCAPE_DIGITS": "1"}, self.scratch)

    def test_progress_counts_the_base_stage_1_as_done_and_never_writes_a_file(self):
        self.build(tail="print(json.dumps(0))")
        code = ("p = t2t.load_progress()\n"
                "import os\n"
                "print(json.dumps([p['completed'], os.path.exists(t2t.PROGRESS_PATH), t2t.PROGRESS_PATH.endswith('text_to_text_progress_wide_w1.json')]))")
        out = run_child(code, {"T2T_RUN_TAG": "wide", "T2T_STAGE2_TAG": "w1"}, self.scratch)
        self.assertEqual(out[0], ["tune", "screen", "train_stage1"])                                  # stage 2 of the base tag does NOT carry over
        self.assertFalse(out[1])
        self.assertTrue(out[2])
        out = run_child(code, {"T2T_RUN_TAG": "wide"}, self.scratch)
        self.assertEqual(out[0], ["tune", "screen", "train_stage1"])

    def test_progress_refuses_an_incomplete_base(self):
        self.build(tail="print(json.dumps(0))")
        with open(os.path.join(self.scratch, "text_to_text_progress_long.json"), "w") as f:
            json.dump({"completed": ["tune", "screen"]}, f)
        with self.assertRaises(AssertionError) as cm:
            run_child("t2t.load_progress()", {"T2T_RUN_TAG": "wide"}, self.scratch)
        self.assertIn("not recorded complete", str(cm.exception))

    def test_progress_refuses_missing_stage_1_weights(self):
        self.build(tail="print(json.dumps(0))")
        for name in os.listdir(os.path.join(self.scratch, "weights")):
            os.remove(os.path.join(self.scratch, "weights", name))
        with self.assertRaises(AssertionError) as cm:
            run_child("t2t.load_progress()", {"T2T_RUN_TAG": "wide"}, self.scratch)
        self.assertIn("t2t_stage1_long_expert_registry", str(cm.exception))

    def test_a_failing_source_stops_the_build_and_writes_nothing(self):
        with self.assertRaises(AssertionError) as cm:
            self.build({"T2T_WIDE_SOURCES": "gsm8k,sciq", "T2T_ALLOW_NONCOMMERCIAL": "0"}, tail="print(json.dumps(0))")
        self.assertIn("could not all be built", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "text_to_text_data", "compiled_wide.csv")))
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "text_to_text_data", "train_wide.csv")))

    def test_missing_base_stops_the_build(self):
        code = "t2t.ensure_dataset_ready()"
        with self.assertRaises(AssertionError) as cm:
            run_child(code, self.env, self.scratch)
        self.assertIn("is missing; build that dataset first", str(cm.exception))

    def test_without_the_layer_copied_rows_are_unchanged(self):
        self.build({"T2T_TEXT_ESCAPE": "0"}, tail="print(json.dumps(0))")
        train = self.read_csv("train_wide.csv")
        trivia = [r for r in train if r["source"] == "trivia_qa"][0]
        self.assertIn("book_", trivia["input"])
        with open(os.path.join(self.scratch, "text_to_text_data", "compiled_wide.meta.json")) as f:
            self.assertNotIn("text_escape", json.load(f))

    def test_escape_marker_roundtrip(self):
        code = ("p = t2t.write_text_escape_marker('t2t_stage2_wide_w1')\n"
                "print(json.dumps([p is not None and p.endswith('t2t_stage2_wide_w1_text_escape.json'), t2t.read_text_escape_marker('t2t_stage2_wide_w1'),"
                " t2t.read_text_escape_marker('t2t_stage2_long_p1')]))")
        out = run_child(code, {"T2T_TEXT_ESCAPE": "1"}, self.scratch)
        self.assertEqual(out, [True, {"version": "v1", "digits": False}, None])
        out = run_child("print(json.dumps(t2t.write_text_escape_marker('t2t_stage2_wide_w1')))", {}, self.scratch)
        self.assertIsNone(out)                                                                         # layer off: no marker is written


if __name__ == "__main__":
    unittest.main()
