"""
Tests for tools/eval_clean_val.py (the duplicate-aware validation split, the lookup baseline, the checkpoint specs).
The pure helpers need no torch and no model:
    ~/t2tenv/bin/python test_eval_clean_val.py -v
"""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import eval_clean_val as E  # noqa: E402


def row(source, inp, tgt):
    return {"source": source, "input": inp, "target": tgt, "aux": ""}


class TestNormalize(unittest.TestCase):

    def test_case_and_whitespace_do_not_make_questions_different(self):
        self.assertEqual(E.normalize_input("  Who wrote\tHamlet?\n"), E.normalize_input("who  wrote hamlet?"))
        self.assertNotEqual(E.normalize_input("who wrote hamlet?"), E.normalize_input("who wrote macbeth?"))


class TestSplitCleanSeen(unittest.TestCase):

    def setUp(self):
        self.train = [row("trivia_qa", "Who wrote Hamlet?", "Shakespeare"), row("trivia_qa", "Capital of France?", "Paris"),
                      row("nq_open", "who sings x", "A"), row("logi_glue", "All A are B. A?", "True")]
        self.val = [row("trivia_qa", "who wrote  hamlet?", "Shakespeare"),      # same question, spacing and case differ: seen
                    row("trivia_qa", "Capital of Spain?", "Madrid"),             # new question: clean
                    row("nq_open", "Who sings Y", "B"),                          # new: clean
                    row("logi_glue", "All A are B. A?", "True"),                 # seen
                    row("asqa", "anything", "x")]                                # a source absent from train: everything is clean

    def test_partition(self):
        parts = E.split_clean_seen(self.train, self.val)
        clean = {s: [r["input"] for r in c] for s, (c, v) in parts.items()}
        seen = {s: [r["input"] for r in v] for s, (c, v) in parts.items()}
        self.assertEqual(clean["trivia_qa"], ["Capital of Spain?"])
        self.assertEqual(seen["trivia_qa"], ["who wrote  hamlet?"])
        self.assertEqual(clean["nq_open"], ["Who sings Y"])
        self.assertEqual(seen["logi_glue"], ["All A are B. A?"])
        self.assertEqual(clean["asqa"], ["anything"])
        self.assertEqual(sum(len(c) + len(v) for c, v in parts.values()), len(self.val))      # every validation row lands in exactly one bucket

    def test_the_same_question_in_another_source_does_not_count(self):
        parts = E.split_clean_seen([row("nq_open", "same text", "a")], [row("trivia_qa", "same text", "a")])
        self.assertEqual(len(parts["trivia_qa"][0]), 1)
        self.assertEqual(len(parts["trivia_qa"][1]), 0)


class TestSeveralTrainFiles(unittest.TestCase):
    def test_split_paths(self):
        self.assertEqual(E.split_paths("a.csv"), ["a.csv"])
        self.assertEqual(E.split_paths("a.csv, b.csv ,,c.csv"), ["a.csv", "b.csv", "c.csv"])
        self.assertEqual(E.split_paths(""), [])
        self.assertEqual(E.split_paths(None), [])

    def test_a_row_seen_by_either_dataset_is_not_clean(self):
        train_a = [{"source": "sciq", "input": "Question one"}, {"source": "xsum", "input": "Article A"}]
        train_b = [{"source": "sciq", "input": "question  two"}]
        val = [{"source": "sciq", "input": "question one"}, {"source": "sciq", "input": "Question two"},
               {"source": "sciq", "input": "Question three"}, {"source": "xsum", "input": "Article B"}]
        parts = E.split_clean_seen(train_a + train_b, val)
        self.assertEqual([r["input"] for r in parts["sciq"][0]], ["Question three"])
        self.assertEqual(len(parts["sciq"][1]), 2)
        self.assertEqual(len(parts["xsum"][0]), 1)
        only_a = E.split_clean_seen(train_a, val)                      # with one file alone the second row would count as clean
        self.assertEqual(len(only_a["sciq"][0]), 2)


class TestLookupAccuracy(unittest.TestCase):

    first = staticmethod(lambda text: text.split()[0].lower())

    def test_perfect_when_answers_agree(self):
        train = [row("s", "q1", "Paris is it"), row("s", "q2", "Rome it is")]
        acc, n = E.lookup_accuracy(train, [row("s", "Q1", "Paris"), row("s", "q2", "Rome")], self.first)
        self.assertEqual((acc, n), (1.0, 2))

    def test_the_most_common_training_answer_is_used(self):
        train = [row("s", "q", "yes"), row("s", "q", "no"), row("s", "q", "yes")]
        acc, n = E.lookup_accuracy(train, [row("s", "q", "yes"), row("s", "q", "no")], self.first)
        self.assertEqual((acc, n), (0.5, 2))

    def test_rows_without_a_training_twin_are_not_counted(self):
        acc, n = E.lookup_accuracy([row("s", "q1", "a")], [row("s", "q1", "a"), row("s", "other", "b")], self.first)
        self.assertEqual((acc, n), (1.0, 1))
        acc, n = E.lookup_accuracy([row("s", "q1", "a")], [row("s", "other", "b")], self.first)
        self.assertTrue(math.isnan(acc) and n == 0)

    def test_only_needed_training_rows_are_tokenized(self):
        calls = []
        tokenizer = lambda text: calls.append(text) or text
        E.lookup_accuracy([row("s", "q1", "a"), row("s", "unneeded", "zzz")], [row("s", "q1", "a")], tokenizer)
        self.assertNotIn("zzz", calls)


class TestCkptSpec(unittest.TestCase):

    def test_forms(self):
        self.assertEqual(E.parse_ckpt_spec("s0=t2t_stage0"), ("s0", "t2t_stage0", None))
        self.assertEqual(E.parse_ckpt_spec("b=t2t_stage1:best"), ("b", "t2t_stage1", "best"))
        self.assertEqual(E.parse_ckpt_spec("l=t2t_stage1:latest"), ("l", "t2t_stage1", "latest"))

    def test_bad_specs_are_refused(self):
        for bad in ("t2t_stage0", "=t2t_stage0", "x=", "x=t2t_stage1:newest"):
            with self.assertRaises(ValueError):
                E.parse_ckpt_spec(bad)


class TestFreeRunHelpers(unittest.TestCase):
    """Round 28: the free-run measures (pure helpers; the model side is exercised by the mock run)."""

    def test_repeated_ngram(self):
        self.assertTrue(E.has_repeated_ngram("the " + "president " * 8))
        self.assertTrue(E.has_repeated_ngram("a b c d a b c d a b c d"))
        self.assertFalse(E.has_repeated_ngram("a b c d a b c d"))                       # twice is not a loop
        self.assertFalse(E.has_repeated_ngram("short"))
        self.assertFalse(E.has_repeated_ngram(""))

    def test_distinct_n(self):
        self.assertEqual(E.distinct_n(["a b c", "a b c"], 2), 0.5)
        self.assertEqual(E.distinct_n(["a b c", "d e f"], 2), 1.0)
        self.assertEqual(E.distinct_n([""], 2), 0.0)

    def test_summarize(self):
        unescape = lambda t: t.replace("@s", "*")
        rouge = lambda p, g: 1.0 if p == g else 0.0
        final = lambda t: (t.split()[-1] if t.split() else None)
        malformed = lambda t: t.count("@q")
        recs = [{"pred": "2@s3 is 6", "target": "2*3 is 6", "reward": 1.0, "capped": False},
                {"pred": "x " * 40 + "@q", "target": "y 7", "reward": 0.0, "capped": True},
                {"pred": "bad \u2047 text", "target": "ok 5", "reward": 0.2, "capped": False}]
        out = E.summarize_free_run("gsm8k", recs, rouge, final, {"gsm8k"}, unescape, malformed)
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["reward"], 1.2 / 3)
        self.assertAlmostEqual(out["rouge_l"], 1 / 3)                                   # scored with the layer undone: "2@s3 is 6" vs "2*3 is 6" differ only by it
        self.assertAlmostEqual(out["loop_rate"], 1 / 3)
        self.assertAlmostEqual(out["capped_rate"], 1 / 3)
        self.assertAlmostEqual(out["unk_rate"], 1 / 3)
        self.assertAlmostEqual(out["dangling_escape_rate"], 1 / 3)
        self.assertAlmostEqual(out["final_answer_acc"], 1 / 3)                          # only the first row ends with the same last word ("6")
        self.assertNotIn("final_answer_acc", E.summarize_free_run("nq_open", recs, rouge, final, {"gsm8k"}, unescape, malformed))
        self.assertEqual(E.summarize_free_run("gsm8k", [], rouge, final, {"gsm8k"}, unescape, malformed), {"n": 0})


if __name__ == "__main__":
    unittest.main()
