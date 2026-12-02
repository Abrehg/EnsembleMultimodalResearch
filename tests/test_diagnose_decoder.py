"""
Tests for tools/diagnose_decoder.py (CHANGELOG_diagnose_decoder.md, Round 1): every measurement is checked on inputs whose answer is known (identical
states, a state built from the target, a decoder that repeats one token, a readout of labels that are a linear function of the features), the manual
greedy loop is checked against expert.forward, and the real entry point runs end to end on a random model on the CPU.
    ~/t2tenv/bin/python test_diagnose_decoder.py -v
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import diagnose_decoder as D  # noqa: E402
import text_to_text as t2t  # noqa: E402
from models.Experts.TextOutput import BOS_ID, EOS_ID, TextOutputExpert  # noqa: E402

REAL_STATE = [os.path.join(ROOT, "text_to_text_progress.json"), os.path.join(ROOT, "enc_pre_progress.json")]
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
    for p in REAL_STATE:
        assert _read(p) == _before[p], f"a test changed {p}"


class TestHelpers(unittest.TestCase):

    def test_bucket_of(self):
        self.assertEqual([D.bucket_of(t) for t in (0, 1, 3, 4, 15, 16, 63, 64, 500)], [0, 1, 1, 2, 2, 3, 3, 4, 4])

    def test_effective_rank(self):
        rank_one = torch.outer(torch.randn(50), torch.randn(8))
        self.assertAlmostEqual(D.effective_rank(rank_one), 1.0, places=3)
        iso = torch.randn(400, 8)
        self.assertGreater(D.effective_rank(iso), 6.0)
        self.assertEqual(D.effective_rank(torch.zeros(5, 3)), 0.0)

    def test_mean_pairwise_cosine(self):
        self.assertAlmostEqual(D.mean_pairwise_cosine(torch.ones(4, 3)), 1.0, places=5)
        self.assertAlmostEqual(D.mean_pairwise_cosine(torch.eye(4)), 0.0, places=6)
        self.assertTrue(D.mean_pairwise_cosine(torch.ones(1, 3)) != D.mean_pairwise_cosine(torch.ones(1, 3)))      # nan for one row

    def test_blocked_tokens(self):
        self.assertEqual(D.blocked_tokens([1, 2, 3, 1, 2], 3), {3})              # the bigram (1, 2) was followed by 3
        self.assertEqual(D.blocked_tokens([1, 2, 3, 4], 3), set())
        self.assertEqual(D.blocked_tokens([5, 5, 5], 2), {5})
        self.assertEqual(D.blocked_tokens([1], 4), set())
        self.assertEqual(D.blocked_tokens([1, 2, 3], 1), set())                  # n < 2 means no constraint

    def test_greedy_continue_loops_without_the_constraint_and_not_with_it(self):
        V = 30

        def step(ids):                                   # always prefers the token after the last one (cyclic over 5..8), then the rest
            logits = torch.zeros(V)
            logits[5 + (ids[-1] + 1 - 5) % 4 if ids[-1] >= 5 else 5] = 10.0
            logits[9] = 5.0
            logits[10] = 4.0
            return logits
        free = D.greedy_continue(step, [BOS_ID], 40, EOS_ID)
        self.assertEqual(len(free), 40)
        self.assertTrue(len(set(zip(free, free[1:], free[2:], free[3:]))) < len(free) - 3)         # repeated 4-grams
        ctl = D.greedy_continue(step, [BOS_ID], 40, EOS_ID, no_repeat_ngram=4)
        grams = [tuple(ctl[i:i + 4]) for i in range(len(ctl) - 3)]
        self.assertEqual(len(grams), len(set(grams)))                                               # no 4-gram twice

    def test_greedy_continue_stops_at_eos_and_keeps_the_prefix_in_the_context(self):
        seen = []

        def step(ids):
            seen.append(list(ids))
            logits = torch.zeros(20)
            logits[EOS_ID if len(ids) >= 5 else 7] = 5.0
            return logits
        new = D.greedy_continue(step, [BOS_ID, 11, 12], 50, EOS_ID)
        self.assertEqual(new, [7, 7, EOS_ID])
        self.assertEqual(seen[0], [BOS_ID, 11, 12])

    def test_overlap_and_words(self):
        self.assertEqual(D.words("Tom's 5 apples!", 1), ["tom", "s", "5", "apples"])
        self.assertAlmostEqual(D.question_word_overlap("apples oranges", "Tom has apples"), 0.5)
        self.assertTrue(D.question_word_overlap("a b c", "x") != D.question_word_overlap("a b c", "x"))       # no word of 4 letters: nan
        self.assertAlmostEqual(D.nanmean([1.0, float("nan"), 3.0]), 2.0)

    def test_r_precision(self):
        scores = torch.tensor([[0.9, 0.8, 0.1, 0.0], [0.1, 0.2, 0.9, 0.8]])
        labels = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
        self.assertEqual(D.r_precision(scores, labels), [1.0, 0.5])
        self.assertEqual(D.r_precision(scores, torch.zeros(2, 4)), [])

    def test_ridge_readout_finds_a_linear_relation_and_not_noise(self):
        g = torch.Generator().manual_seed(0)
        xtr, xte = torch.randn(300, 40, generator=g), torch.randn(80, 40, generator=g)
        w = torch.randn(40, 12, generator=g)
        ytr, yte = ((xtr @ w) > 1.0).float(), ((xte @ w) > 1.0).float()
        prior = D.nanmean(D.r_precision(ytr.mean(0, keepdim=True).expand(80, -1), yte))
        got = D.nanmean(D.r_precision(D.ridge_predict(xtr, ytr, xte), yte))
        self.assertGreater(got, prior + 0.2)
        noise = D.nanmean(D.r_precision(D.ridge_predict(torch.randn(300, 40, generator=g), ytr, torch.randn(80, 40, generator=g)), yte))
        self.assertLess(abs(noise - prior), 0.12)

    def test_vocab_and_presence(self):
        lists = [[1, 2, 2, 3], [1, 3], [1, 4], [9]]
        self.assertEqual(D.top_tokens(lists, 2), [1, 3])
        self.assertEqual(D.top_tokens(lists, 2, skip_top=1), [3, 2])
        self.assertEqual(D.top_tokens(lists, 5, allowed={2, 4}), [2, 4])
        y = D.presence_matrix([[1, 2, 2], [3]], [1, 2, 3])
        self.assertEqual(y.tolist(), [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_length_bucket(self):
        self.assertEqual([D.length_bucket(n) for n in (1, 63, 64, 127, 128, 999)], ["<64", "<64", "64-128", "64-128", ">128", ">128"])

    def test_reservoir_rows_is_per_source_deterministic_and_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["input", "target", "source", "aux"])
                w.writeheader()
                for i in range(50):
                    w.writerow({"input": f"a{i}", "target": "t", "source": "A", "aux": ""})
                    w.writerow({"input": f"b{i}", "target": "t", "source": "B", "aux": ""})
                w.writerow({"input": "c", "target": "t", "source": "C", "aux": ""})
            a = D.reservoir_rows(path, ["A", "B"], 7, seed=1)
            b = D.reservoir_rows(path, ["A", "B"], 7, seed=1)
            self.assertEqual([len(a["A"]), len(a["B"])], [7, 7])
            self.assertEqual([r["input"] for r in a["A"]], [r["input"] for r in b["A"]])
            self.assertTrue(all(r["source"] == "A" for r in a["A"]))
            self.assertEqual(set(D.reservoir_rows(path, ["A", "C"], 7, seed=1)), {"A", "C"})
            self.assertEqual(len(D.reservoir_rows(path, ["C"], 7, seed=1)["C"]), 1)


V, DM = 200, 32


def tiny_expert(seed=0):
    torch.manual_seed(seed)
    return TextOutputExpert(vocab_size=V, d_model=DM, nhead=4, dim_feedforward=64, dropout=0.1, max_recursive_steps=1, emb_init_scaled=True).eval()


def state_of(seed, K=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, K, DM, generator=g)


class TestModelFacing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.expert = tiny_expert()
        cls.ids = [BOS_ID] + [10, 11, 12, 13, 14, 15, 16, 17] + [EOS_ID]

    def test_per_position_shapes_and_identical_states_give_zero_gap(self):
        ids = torch.tensor([self.ids])
        nll, top1 = D.per_position(t2t, self.expert, state_of(1), ids)
        self.assertEqual(tuple(nll.shape), (len(self.ids) - 1,))
        self.assertEqual(tuple(top1.shape), (len(self.ids) - 1,))
        self.assertTrue(torch.all(nll > 0))
        nll2, _ = D.per_position(t2t, self.expert, state_of(1), ids)
        self.assertTrue(torch.allclose(nll, nll2))

    def test_position_use_gaps_are_zero_for_identical_states_and_positive_when_the_state_matters(self):
        rows = [{"source": "A", "input": "q"} for _ in range(3)] + [{"source": "B", "input": "q"} for _ in range(3)]
        same_state = state_of(7)
        states = [same_state] * 6
        ids = [self.ids] * 6
        acc = D.run_position_use(t2t, self.expert, rows, states, ids, [[10, 11]] * 6, digit_pieces={10})
        out = D.summarize_position_use(acc)
        for s in ("A", "B"):
            for cell in out[s].values():
                self.assertAlmostEqual(cell["gap_same"], 0.0, places=5)
                self.assertAlmostEqual(cell["gap_other"], 0.0, places=5)
        self.assertIn("copy", out["A"])                           # token 10 is a digit piece that the question has and the target repeats
        self.assertEqual(out["A"]["copy"]["n"], 3)
        # distinct states and a different target for every row (with identical targets a cyclic shuffle of the states gives the same multiset of
        # CE values and a mean gap of exactly 0): the measurement can see a difference
        states = [state_of(i) for i in range(6)]
        distinct = [[BOS_ID] + [10 + 3 * i + k for k in range(8)] + [EOS_ID] for i in range(6)]
        acc = D.run_position_use(t2t, self.expert, rows, states, distinct, [[10, 11]] * 6, digit_pieces=set())
        out = D.summarize_position_use(acc)
        self.assertTrue(any(abs(c["gap_same"]) > 1e-3 for c in out["A"].values()))
        self.assertEqual(sum(c["n"] for c in out["_groups"]["short"].values()), 6 * (len(self.ids) - 1))

    def test_candidate_scores_match_single_passes_and_padding_is_ignored(self):
        state = state_of(2)
        cands = [self.ids, [BOS_ID, 20, 21, EOS_ID], [BOS_ID, 30, 31, 32, 33, EOS_ID]]
        batch = D.candidate_scores(t2t, self.expert, state, cands, t2t.PAD_ID, chunk=2)
        for c, score in zip(cands, batch):
            nll, _ = D.per_position(t2t, self.expert, state, torch.tensor([c]))
            self.assertAlmostEqual(score, float(nll.mean()), places=4)

    def test_retrieval_is_perfect_for_a_target_the_state_selects_and_at_chance_for_identical_states(self):
        # a decoder whose logits depend on the state only through its first coordinate pattern is not available in a random model, so the
        # rank code is exercised on a fake scorer: own target scores lowest -> rank 1; all equal -> rank 1 for everyone (ties are not wins)
        class Fake:
            pass
        calls = {"n": 0}
        orig = D.candidate_scores

        def perfect(t2t_, expert, state, cands, pad_id, chunk=8):
            calls["n"] += 1
            k = int(state[0, 0, 0].item())
            return [0.0 if i == k else 1.0 for i in range(len(cands))]

        def flat(t2t_, expert, state, cands, pad_id, chunk=8):
            return [1.0] * len(cands)
        rows = [{"source": "A", "input": "q"} for _ in range(6)]
        ids = [self.ids] * 6
        states = [torch.full((1, 2, DM), float(i)) for i in range(6)]
        try:
            D.candidate_scores = perfect
            out = D.run_retrieval(t2t, self.expert, rows, states, ids, t2t.PAD_ID)
            self.assertEqual(out["A"]["top1"], 1.0)
            self.assertAlmostEqual(out["A"]["chance_top1"], 1 / 6)
            D.candidate_scores = flat
            out = D.run_retrieval(t2t, self.expert, rows, states, ids, t2t.PAD_ID)
            self.assertEqual(out["A"]["top1"], 1.0)               # ties give rank 1: the report notes chance, and a flat scorer is flagged by top5 == 1
        finally:
            D.candidate_scores = orig

    def test_manual_greedy_loop_equals_expert_forward(self):
        class Codec:
            pass
        states = [state_of(3), state_of(4)]
        self.assertTrue(D.check_manual_decoding(t2t, self.expert, Codec(), states, BOS_ID, EOS_ID, n_rows=2, n_tokens=10))

    def test_continuation_summary_loop_rate_one_for_a_repeating_decoder(self):
        import types
        V_ = 200

        def repeating(expert, state, tgt_in):                # logits that always prefer token 5, then 6, 7, ... whatever the context
            logits = torch.zeros(1, tgt_in.size(1), V_)
            for k in range(30):
                logits[..., 5 + k] = 30.0 - k
            return logits, None
        fake = types.SimpleNamespace(teacher_forced_forward=repeating, display_text=lambda x: x)

        class Codec:
            class sp:
                @staticmethod
                def decode_ids(ids):
                    return " ".join("tok%d" % i for i in ids)
        rows = [{"source": "gsm8k", "input": "what is tok5 here"}, {"source": "gsm8k", "input": "other tok5"}]
        states = [state_of(1), state_of(2)]
        ids = [[BOS_ID] + list(range(10, 38)) + [EOS_ID]] * 2
        out = D.run_continuation(fake, self.expert, Codec(), rows, states, ids, max_new=14, eos_id=EOS_ID, bos_id=BOS_ID, gen_idx=[0, 1], prefix_lengths=(0, 8))
        summary = out["summary"]
        self.assertEqual(set(summary), {f"prefix{pl}|{st}|norepeat{nr}|long" for pl in (0, 8) for st in ("true", "shuffled") for nr in (0, 4)})
        for pl in (0, 8):
            self.assertEqual(summary[f"prefix{pl}|true|norepeat0|long"]["loop_rate"], 1.0)           # tok5 tok5 tok5 ...
            self.assertEqual(summary[f"prefix{pl}|true|norepeat0|long"]["eos_rate"], 0.0)
            self.assertEqual(summary[f"prefix{pl}|true|norepeat4|long"]["loop_rate"], 0.0)           # the constraint ends the repetition
            self.assertGreater(summary[f"prefix{pl}|true|norepeat0|long"]["question_overlap"], 0.99)  # the only word, tok5, is in the question
        self.assertIn("gsm8k", out["examples"])


class TestEndToEnd(unittest.TestCase):

    def test_the_real_entry_point_on_a_random_model(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "text_to_text_data")
            os.makedirs(data)
            os.makedirs(os.path.join(d, "weights"))
            words = "cow lion rabbit bear mouse big small kind round rough red green".split()
            rows = []
            for s, n in (("arc", 8), ("nq_open", 8), ("gsm8k", 8)):
                for i in range(n):
                    rows.append({"input": f"question {i} about the {words[i % 12]} and {i + 3} apples", "target": ("answer %d is %s" % (i, words[(i + 3) % 12])) if s != "gsm8k"
                                 else " ".join("step %d adds %d to %d." % (k, i, k) for k in range(6)) + " The answer is %d." % i, "source": s, "aux": ""})
            for name in ("val_x.csv", "train_x.csv"):
                with open(os.path.join(data, name), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["input", "target", "source", "aux"])
                    w.writeheader()
                    w.writerows(rows)
            out = os.path.join(d, "r.json")
            env = {k: v for k, v in os.environ.items() if not k.startswith("T2T_")}
            env.update({"T2T_SCRATCH_DIR": d, "T2T_STATE_DIR": d, "T2T_WEIGHTS_DIR": os.path.join(d, "weights"), "T2T_RUN_TAG": "x", "CUDA_VISIBLE_DEVICES": ""})
            r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/diagnose_decoder.py"), "--ckpt", "rand=init", "--sources", "arc,nq_open,gsm8k",
                                "--rows-per-source", "6", "--gen-rows-per-source", "2", "--max-new", "10", "--readout-train", "21", "--readout-test", "9",
                                "--out", out], capture_output=True, text=True, env=env, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-2500:])
            res = json.load(open(out))
            self.assertEqual(res["n_rows"], 18)
            self.assertEqual(set(res["t1"]), set(D.STAGES))
            self.assertIn("long", res["t2"]["_groups"])
            self.assertEqual(set(res["t3"]), {"arc", "nq_open", "gsm8k"})
            self.assertTrue(res["t4"]["manual_loop_matches_forward"])
            self.assertEqual(set(res["t6"]), {"input_digits", "target_tokens"})
            for stage in D.STAGES:
                self.assertIn("readout", res["t6"]["target_tokens"][stage])
            self.assertIn("T1 state trace", r.stdout)
            self.assertIn("T6 information", r.stdout)

    def test_default_sources_are_the_ones_the_dataset_has(self):
        """Round 39: the default list names every source of any wide dataset; on the license-clean tag (qasc and cnn_dailymail instead of sciq and
        xsum) the absent ones are left out and the run continues, while an explicit --sources is not filtered (the test above)."""
        self.assertTrue({"qasc", "cnn_dailymail"} <= set(D.DEFAULT_SOURCES) and "cnn_dailymail" in D.LONG_SOURCES)
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "text_to_text_data")
            os.makedirs(data)
            os.makedirs(os.path.join(d, "weights"))
            words = "cow lion rabbit bear mouse big small kind round rough red green".split()
            rows = [{"input": f"question {i} about the {words[i % 12]} and {i + 3} apples", "target": "answer %d is %s" % (i, words[(i + 3) % 12]),
                     "source": s, "aux": ""} for s in ("arc", "nq_open", "gsm8k", "qasc", "cnn_dailymail") for i in range(8)]
            for name in ("val_x.csv", "train_x.csv"):
                with open(os.path.join(data, name), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["input", "target", "source", "aux"])
                    w.writeheader()
                    w.writerows(rows)
            out = os.path.join(d, "r.json")
            env = {k: v for k, v in os.environ.items() if not k.startswith("T2T_")}
            env.update({"T2T_SCRATCH_DIR": d, "T2T_STATE_DIR": d, "T2T_WEIGHTS_DIR": os.path.join(d, "weights"), "T2T_RUN_TAG": "x", "CUDA_VISIBLE_DEVICES": ""})
            r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/diagnose_decoder.py"), "--ckpt", "rand=init", "--tests", "t1,t3", "--rows-per-source", "6",
                                "--out", out], capture_output=True, text=True, env=env, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-2500:])
            res = json.load(open(out))
            self.assertEqual(set(res["t3"]), {"arc", "nq_open", "gsm8k", "qasc", "cnn_dailymail"})
            self.assertEqual(res["n_rows"], 30)
            self.assertIn("default sources this dataset does not have, left out:", r.stdout)
            for absent in ("xsum", "sciq", "orca_math", "dolly_ctx"):
                self.assertIn(f"'{absent}'", r.stdout.split("left out:")[1].splitlines()[0])

    def test_bad_arguments(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/diagnose_decoder.py"), "--ckpt", "nolabel"], capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(r.returncode, 0)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/diagnose_decoder.py"), "--ckpt", "a=init", "--tests", "t9"], capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown test", r.stderr)


class TestTokenMemoryGate(unittest.TestCase):
    def test_a_decoder_without_the_block_has_no_gate(self):
        class Plain:
            token_memory_attn = None
        self.assertIsNone(D.token_memory_gate(Plain()))
        self.assertIsNone(D.token_memory_gate(object()))

    def test_the_learned_gate_is_read_as_a_float(self):
        import torch

        class Attn:
            gate = torch.nn.Parameter(torch.tensor([0.0734]))

        class WithBlock:
            token_memory_attn = Attn()
        self.assertAlmostEqual(D.token_memory_gate(WithBlock()), 0.0734, places=4)
        Attn.gate.data.zero_()
        self.assertEqual(D.token_memory_gate(WithBlock()), 0.0)


class TestLauncher(unittest.TestCase):
    """tools/diagnose_decoder.sh in a sandbox with a stand-in python and `module`; nothing real is touched."""

    FAKE = ("#!/bin/bash\necho \"RUN tag=${T2T_RUN_TAG-unset} layers=${T2T_DECODER_LAYERS-unset} tm=${T2T_DECODER_TOKEN_MEMORY-unset} ARGS=$*\" >> \"$FAKE_LOG\"\n"
            "[ \"${FAKE_FAIL_ON-}\" != \"\" ] && case \"$*\" in *\"${FAKE_FAIL_ON}=\"*) exit 5;; esac\nexit 0\n")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dd_")
        self.proj, self.env_bin, self.stub = (os.path.join(self.tmp, n) for n in ("proj", "envbin", "stub"))
        for d in (os.path.join(self.proj, "weights"), self.env_bin, self.stub):
            os.makedirs(d)
        for prefix in ("t2t_stage2_long_p1", "t2t_stage2_wide-raw_r1", "t2t_stage2_wide_w1", "t2t_stage2_wide_w4", "t2t_stage2_wide_w4tm"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0003_complete_valLoss1.0.pt"), "w").close()
        for path, text in ((os.path.join(self.env_bin, "python"), self.FAKE), (os.path.join(self.stub, "module"), "#!/bin/bash\nexit 0\n")):
            with open(path, "w") as f:
                f.write(text)
            os.chmod(path, 0o755)
        self.log = os.path.join(self.tmp, "fake.log")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_sh(self, args=(), **env_extra):
        env = {k: v for k, v in os.environ.items() if k not in ("ONLY", "T2T_DECODER_TOKEN_MEMORY", "FAKE_FAIL_ON")}
        env.update({"PATH": self.stub + os.pathsep + env["PATH"], "PROJECT_DIR": self.proj, "ENV_BIN": self.env_bin, "FAKE_LOG": self.log})
        env.update(env_extra)
        return subprocess.run(["bash", os.path.join(ROOT, "tools/diagnose_decoder.sh"), *args], cwd=self.tmp, env=env, capture_output=True, text=True)

    def calls(self):
        return open(self.log).read().splitlines() if os.path.exists(self.log) else []

    def test_every_run_gets_the_environment_it_was_trained_with(self):
        r = self.run_sh()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 5)
        want = [("wide-raw", "1", "unset", "p1=t2t_stage2_long_p1:best"), ("wide-raw", "1", "unset", "r1=t2t_stage2_wide-raw_r1:best"),
                ("wide", "1", "unset", "w1=t2t_stage2_wide_w1:best"), ("wide", "4", "unset", "w4=t2t_stage2_wide_w4:best"),
                ("wide", "4", "1", "w4tm=t2t_stage2_wide_w4tm:best")]
        for line, (tag, layers, tm, ckpt) in zip(calls, want):
            self.assertIn(f"tag={tag} layers={layers} tm={tm}", line)
            self.assertIn(f"-u tools/diagnose_decoder.py --ckpt {ckpt} --out diagnose_decoder_{ckpt.split('=')[0]}.json", line)

    def test_the_full_data_checkpoints_are_opt_in_and_use_the_full_data_tag(self):
        for prefix in ("t2t_stage2_wide-full_f1", "t2t_stage2_wide-full_f4"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0003_complete_valLoss1.0.pt"), "w").close()
        self.assertEqual(self.run_sh().returncode, 0)
        self.assertEqual(len(self.calls()), 5)                          # the default list is unchanged
        os.remove(self.log)
        r = self.run_sh(ONLY="f1 f4 w1f")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 3)
        want = [("1", "f1=t2t_stage2_wide-full_f1:best"), ("4", "f4=t2t_stage2_wide-full_f4:best"), ("1", "w1f=t2t_stage2_wide_w1:best")]
        for line, (layers, ckpt) in zip(calls, want):
            self.assertIn(f"tag=wide-full layers={layers} tm=unset", line)
            self.assertIn(f"--ckpt {ckpt} --out diagnose_decoder_{ckpt.split('=')[0]}.json", line)

    def test_the_loss_recipe_trials_are_opt_in_and_use_the_wide_tag(self):
        for prefix in ("t2t_stage2_wide_b0", "t2t_stage2_wide_s0", "t2t_stage2_wide_ce"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0003_complete_valLoss1.0.pt"), "w").close()
        self.assertEqual(self.run_sh().returncode, 0)
        self.assertEqual(len(self.calls()), 5)                          # the default list is unchanged
        os.remove(self.log)
        r = self.run_sh(ONLY="b0 s0 ce")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 3)
        for line, label in zip(calls, ("b0", "s0", "ce")):
            self.assertIn("tag=wide layers=1 tm=unset", line)
            self.assertIn(f"--ckpt {label}=t2t_stage2_wide_{label}:best --out diagnose_decoder_{label}.json", line)

    def test_the_corrected_recipe_runs_use_their_own_tags_and_the_token_memory_flag(self):
        for prefix in ("t2t_stage2_wide_cw", "t2t_stage2_wide-full_cf", "t2t_stage2_wide_ctm"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0003_complete_valLoss1.0.pt"), "w").close()
        self.assertEqual(self.run_sh().returncode, 0)
        self.assertEqual(len(self.calls()), 5)                          # the default list is unchanged
        os.remove(self.log)
        r = self.run_sh(ONLY="cw cf ctm")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 3)
        want = [("wide", "unset", "cw=t2t_stage2_wide_cw"), ("wide-full", "unset", "cf=t2t_stage2_wide-full_cf"), ("wide", "1", "ctm=t2t_stage2_wide_ctm")]
        for line, (tag, tm, ckpt) in zip(calls, want):
            self.assertIn(f"tag={tag} layers=1 tm={tm}", line)
            self.assertIn(f"--ckpt {ckpt}:best --out diagnose_decoder_{ckpt.split('=')[0]}.json", line)

    def test_the_token_memory_screen_labels_have_the_flag_on(self):
        for prefix in ("t2t_stage2_wide_tm1", "t2t_stage2_wide_tm3"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0003_complete_valLoss1.0.pt"), "w").close()
        r = self.run_sh(ONLY="tm1 tm3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        for line, label in zip(calls, ("tm1", "tm3")):
            self.assertIn("tag=wide layers=1 tm=1", line)
            self.assertIn(f"--ckpt {label}=t2t_stage2_wide_{label}:best --out diagnose_decoder_{label}.json", line)

    def test_the_core_run_and_its_reference_are_read_on_the_same_validation_rows(self):
        """Round 42: co (wide-core, its own weights) and cco (cc's weights on wide-core's rows); wide-core's rows are wide-clean's without cnn_dailymail."""
        for prefix in ("t2t_stage2_wide-core_co", "t2t_stage2_wide-clean_cc"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0011_complete_valLoss4.0.pt"), "w").close()
        r = self.run_sh(ONLY="co cco")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        self.assertIn("tag=wide-core layers=1 tm=unset", calls[0])
        self.assertIn("--ckpt co=t2t_stage2_wide-core_co:best --out diagnose_decoder_co.json", calls[0])
        self.assertIn("tag=wide-core layers=1 tm=unset", calls[1])                          # cc's weights, but the validation rows of wide-core
        self.assertIn("--ckpt cco=t2t_stage2_wide-clean_cc:best --out diagnose_decoder_cco.json", calls[1])

    def test_the_balanced_run_and_its_reference_are_read_on_the_same_validation_rows(self):
        """Round 44: cb (wide-bal, its own weights) and ccb (cc's weights on wide-bal's rows; the old sources' rows are wide-clean's, the new ones cc never saw)."""
        for prefix in ("t2t_stage2_wide-bal_cb", "t2t_stage2_wide-clean_cc"):
            open(os.path.join(self.proj, "weights", f"{prefix}_expert_registry_best_epoch_0011_complete_valLoss4.0.pt"), "w").close()
        r = self.run_sh(ONLY="cb ccb")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        self.assertIn("tag=wide-bal layers=1 tm=unset", calls[0])
        self.assertIn("--ckpt cb=t2t_stage2_wide-bal_cb:best --out diagnose_decoder_cb.json", calls[0])
        self.assertIn("tag=wide-bal layers=1 tm=unset", calls[1])
        self.assertIn("--ckpt ccb=t2t_stage2_wide-clean_cc:best --out diagnose_decoder_ccb.json", calls[1])

    def test_the_default_sources_name_the_balanced_mixs_sources_and_its_long_target_ones(self):
        for s in ("dolly_open", "oasst1", "quartz", "squad_v2", "hotpot_qa", "ruletaker", "strategyqa", "ultrachat"):
            self.assertIn(s, D.DEFAULT_SOURCES)
        for s in ("dolly_open", "oasst1", "ultrachat"):
            self.assertIn(s, D.LONG_SOURCES)
        self.assertEqual(len(D.DEFAULT_SOURCES), len(set(D.DEFAULT_SOURCES)))

    def test_a_subset_and_pass_through_arguments(self):
        r = self.run_sh(["--tests", "t1,t3"], ONLY="w1 p1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c.endswith("--tests t1,t3") for c in calls))

    def test_a_failing_run_does_not_stop_the_others_but_fails_the_job(self):
        r = self.run_sh(FAKE_FAIL_ON="w4")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(self.calls()), 5)
        self.assertIn("w4 exited with code 5", r.stdout)

    def test_missing_weights_are_reported_and_skipped(self):
        os.remove(os.path.join(self.proj, "weights", "t2t_stage2_wide_w1_expert_registry_best_epoch_0003_complete_valLoss1.0.pt"))
        r = self.run_sh()
        self.assertEqual(r.returncode, 1)
        self.assertIn("w1: MISSING weights/t2t_stage2_wide_w1_expert_registry_best_epoch_*.pt", r.stdout)
        self.assertEqual(len(self.calls()), 4)


if __name__ == "__main__":
    unittest.main()
