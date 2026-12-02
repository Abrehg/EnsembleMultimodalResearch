"""
Tests for the text_to_text.py changes of CHANGELOG_text_to_text.md, Round 23:
  - the bytes-literal fix for deepmind_math (decode_bytes_repr, repair_bytes_repr_row, _mkrow, load_csv_rows)
  - the asqa target cap (256)
  - T2T_DECODER_TOKEN_MEMORY plumbing in encode_to_state (the state carries the encoder's token memory)
  - MultimodalModel's output budget
    ~/t2tenv/bin/python test_t2t_round23.py -v
"""
import csv
import inspect
import math
import os
import sys
import tempfile
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("", "models", os.path.join("models", "Encoders"), os.path.join("models", "Experts"), "training_scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))
os.environ.setdefault("T2T_SCRATCH_DIR", tempfile.mkdtemp(prefix="t2t_round23_"))   # never the real scratch

import text_to_text as t2t  # noqa: E402
from models.Experts.TextOutput import TextOutputExpert  # noqa: E402


class TestBytesRepr(unittest.TestCase):
    def test_decodes_the_real_row_shapes(self):
        self.assertEqual(t2t.decode_bytes_repr(str(b"-3104058*f**3*g**2\n")), "-3104058*f**3*g**2")
        self.assertEqual(t2t.decode_bytes_repr(str(b"What is the derivative of -1034686*f**3*g**3 - 9*f**3 wrt g?\n")),
                         "What is the derivative of -1034686*f**3*g**3 - 9*f**3 wrt g?")
        self.assertEqual(t2t.decode_bytes_repr(str("café – ok\n".encode())), "café – ok")

    def test_quotes_inside_the_text(self):
        self.assertEqual(t2t.decode_bytes_repr(str(b"it's \"x\"\n")), "it's \"x\"")
        self.assertEqual(t2t.decode_bytes_repr(str(b"it's\n")), "it's")        # repr switches to double quotes

    def test_anything_else_is_left_alone(self):
        for text in ("plain text", "b'not closed", "b'a' and b'b'", "Bob's b'", "", "42", "b", "'quoted'"):
            self.assertEqual(t2t.decode_bytes_repr(text), text)

    def test_idempotent(self):
        once = t2t.decode_bytes_repr(str(b"x + y\n"))
        self.assertEqual(t2t.decode_bytes_repr(once), once)

    def test_row_repair_touches_only_deepmind(self):
        wrapped = str(b"7 + 5\n")
        dm = t2t.repair_bytes_repr_row({"input": wrapped, "target": str(b"12\n"), "source": "deepmind_math", "aux": ""})
        self.assertEqual((dm["input"], dm["target"]), ("7 + 5", "12"))
        other = t2t.repair_bytes_repr_row({"input": wrapped, "target": wrapped, "source": "trivia_qa", "aux": ""})
        self.assertEqual(other["input"], wrapped)

    def test_mkrow_decodes_real_bytes(self):
        row = t2t._mkrow(b"What is 2+2?\n", b"4\n", "deepmind_math")
        self.assertEqual((row["input"], row["target"]), ("What is 2+2?", "4"))
        self.assertEqual(t2t._mkrow("plain", "text", "trivia_qa")["input"], "plain")
        self.assertIsNone(t2t._mkrow(b"\n", b"4", "deepmind_math"))

    def test_loading_a_csv_written_before_the_fix(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=t2t.CSV_FIELDS)
                w.writeheader()
                w.writerow({"input": str(b"Sort 3, 1, 2.\n"), "target": str(b"1, 2, 3\n"), "source": "deepmind_math", "aux": ""})
                w.writerow({"input": "Who wrote Hamlet?", "target": "Shakespeare", "source": "trivia_qa", "aux": ""})
            rows = t2t.load_csv_rows(path)
        self.assertEqual((rows[0]["input"], rows[0]["target"]), ("Sort 3, 1, 2.", "1, 2, 3"))
        self.assertEqual(rows[1]["target"], "Shakespeare")


class TestSettings(unittest.TestCase):
    def test_asqa_cap(self):
        self.assertEqual(t2t.HYPERPARAMS["global"]["max_target_len_overrides"], {"asqa": 256})
        self.assertEqual(t2t.HYPERPARAMS["global"]["max_target_len"], 32)           # the other sources are unchanged

    def test_assembled_model_budget_is_configurable_and_no_longer_20(self):
        from models.OverallModel import MultimodalModel
        self.assertEqual(inspect.signature(MultimodalModel.__init__).parameters["max_output_len"].default, 256)
        src = inspect.getsource(MultimodalModel.__init__)
        self.assertNotIn("max_seq_len=20", src)


class FakeCombine:
    """Mimics EncodingCombination.forward's return shapes; records how it was called."""
    def __init__(self):
        self.calls = []

    def __call__(self, encodings, **kw):
        self.calls.append(kw)
        combined = torch.randn(1, 4, 16)
        base = (combined, 4, torch.ones(1, 4, dtype=torch.bool))
        if kw.get("return_gate_stats"):
            base = base + ({"raw_logits": torch.randn(1, 4, 1)},)
        if kw.get("return_memory"):
            base = base + (torch.randn(1, 9, 16),)
        return base


class FakeModel:
    def __init__(self):
        self.combine = FakeCombine()

    def encode(self, text, modality):
        return [torch.randn(1, 9, 16)]

    def router(self, combined):
        return torch.zeros(1, 8), combined + 0.0


class TestTokenMemoryPlumbing(unittest.TestCase):
    def test_off_by_default_and_calls_combine_exactly_as_before(self):
        self.assertFalse(t2t.TOKEN_MEMORY)
        m = FakeModel()
        state = t2t.encode_to_state(m, "hello")
        self.assertFalse(hasattr(state, "token_memory"))
        self.assertEqual(m.combine.calls, [{}])
        state, logits = t2t.encode_to_state(m, "hello", return_gate_logits=True)
        self.assertEqual(m.combine.calls[-1], {"return_gate_stats": True})
        self.assertEqual(logits.shape, (1, 4, 1))

    def test_on_attaches_the_memory_in_every_return_shape(self):
        old = t2t.TOKEN_MEMORY
        t2t.TOKEN_MEMORY = True
        try:
            m = FakeModel()
            s = t2t.encode_to_state(m, "hello")
            self.assertEqual(s.token_memory.shape, (1, 9, 16))
            s, logits = t2t.encode_to_state(m, "hello", return_gate_logits=True)
            self.assertEqual((s.token_memory.shape, logits.shape), ((1, 9, 16), (1, 4, 1)))
            s, memory, combined = t2t.encode_to_state(m, "hello", return_encoder_memory=True)
            self.assertIs(s.token_memory, memory)
            self.assertEqual(combined.shape, (1, 4, 16))
        finally:
            t2t.TOKEN_MEMORY = old

    def test_teacher_forced_forward_reads_the_attached_memory(self):
        torch.manual_seed(0)
        expert = TextOutputExpert(vocab_size=200, d_model=32, nhead=4, dim_feedforward=64, max_recursive_steps=1,
                                  emb_init_scaled=True, token_memory=True).eval()
        with torch.no_grad():
            expert.token_memory_attn.gate.fill_(0.8)
            plain = torch.randn(1, 5, 32)
            carrying = plain.clone()
            carrying.token_memory = torch.randn(1, 7, 32)
            tgt = torch.randint(4, 200, (1, 6))
            a, _ = t2t.teacher_forced_forward(expert, plain, tgt)
            b, _ = t2t.teacher_forced_forward(expert, carrying, tgt)
        self.assertFalse(torch.allclose(a, b, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
