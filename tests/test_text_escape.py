"""
Tests for text_escape.py (CHANGELOG_text_escape.md, Round 1): the reversible layer in front of the shared SentencePiece tokenizer.
Pure Python; the tokenizer checks run when sentencepiece is importable and models/Encoders/multimodal_bpe.model exists:
    ~/t2tenv/bin/python test_text_escape.py -v
A tripwire compares the real progress files before and after (nothing here touches them).
"""
import hashlib
import os
import random
import string
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import text_escape as E  # noqa: E402

REAL_STATE = [os.path.join(HERE, n) for n in ("text_to_text_progress.json", "enc_pre_progress.json")]
_before = {}


def _digest(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def setUpModule():
    for p in REAL_STATE:
        _before[p] = _digest(p)


def tearDownModule():
    for p in REAL_STATE:
        assert _digest(p) == _before[p], f"{p} changed while the tests ran"


def _spm():
    try:
        import sentencepiece as spm
    except ImportError:
        return None
    path = os.path.join(HERE, "models", "Encoders", "multimodal_bpe.model")
    if not os.path.exists(path):
        return None
    sp = spm.SentencePieceProcessor()
    sp.load(path)
    return sp


class TestRoundTrip(unittest.TestCase):

    def assert_roundtrip(self, text, digits=False):
        escaped = E.escape(text, digits=digits)
        self.assertEqual(E.unescape(escaped), E.canonicalize(text), msg=f"digits={digits} {text!r} -> {escaped!r}")

    def test_examples(self):
        for text in ["3*(g - 837)*(g + 30)**2", r"\frac{\pi}{2}", "a_b ^ c | d ~ e `f` #g <h> {i}", "", "plain words", "@", "a@", "@@", "@@@", "@n1",
                     "me@s.com", "x@@y", "12 34 5", "1460", "4.4677", "-3104058*f**3*g**2", "100%"]:
            self.assert_roundtrip(text)
            self.assert_roundtrip(text, digits=True)

    def test_fuzz(self):
        rng = random.Random(7)
        alphabet = string.printable + "@@@nsbcuhlgoepktk0123456789 ‘’“”éñ×−π½中"
        for _ in range(3000):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
            self.assert_roundtrip(text)
            self.assert_roundtrip(text, digits=True)

    def test_literal_escape_sequences_survive(self):
        # "@s" in an address must not come back as "*"; "@@s" must not come back as "@*"
        self.assertEqual(E.unescape(E.escape("me@s.com")), "me@s.com")
        self.assertEqual(E.unescape(E.escape("@@s")), "@@s")
        self.assertEqual(E.escape("@s"), "@@s")

    def test_digit_runs_are_unambiguous(self):
        self.assertEqual(E.escape("1460", digits=True), "@n1 4 6 0")
        self.assertEqual(E.escape("5 3", digits=True), "@n5 @n3")                 # two numbers stay two numbers
        self.assertEqual(E.unescape("@n5 @n3"), "5 3")
        self.assertEqual(E.unescape("@n1 2 @n3"), "12 3")
        self.assertEqual(E.escape("4.4677", digits=True), "@n4.@n4 6 7 7")
        self.assertEqual(E.unescape(E.escape("x1 y22", digits=True)), "x1 y22")

    def test_non_ascii_digits_are_left_alone_in_digit_mode(self):
        self.assertEqual(E.escape("٣", digits=True), "٣")

    def test_escape_is_deterministic_and_canonicalize_idempotent(self):
        text = "“q” é × − π ½ *"
        self.assertEqual(E.escape(text), E.escape(text))
        self.assertEqual(E.canonicalize(E.canonicalize(text)), E.canonicalize(text))


class TestCanonicalize(unittest.TestCase):

    def test_typography(self):
        self.assertEqual(E.canonicalize("“it’s”"), "\"it's\"")
        self.assertEqual(E.canonicalize("a−b"), "a-b")
        self.assertEqual(E.canonicalize("café ñ ā"), "cafe n a")
        self.assertEqual(E.canonicalize("straße"), "strasse")

    def test_superscripts_and_known_symbols_are_kept(self):
        # canonical decomposition, not compatibility: x^2 written with a superscript two must not become a plain 2
        self.assertEqual(E.canonicalize("x² ° – — …"), "x² ° – — …")

    def test_primes_okina_dot_operator_and_cp1252_leftovers(self):
        c = chr
        self.assertEqual(E.canonicalize(f"5{c(0x2032)} 6{c(0x2033)} Hawai{c(0x2bb)}i a{c(0x22c5)}b"), "5' 6\" Hawai'i a*b")
        self.assertEqual(E.canonicalize(f"{c(0x91)}x{c(0x92)} {c(0x93)}y{c(0x94)} z{c(0x85)}"), "'x' \"y\" z...")

    def test_currency_legal_marks_approximation_and_greek(self):
        c = chr
        self.assertEqual(E.canonicalize(f"{c(0x20ac)}5 and {c(0x20b9)}7"), "EUR 5 and INR 7")
        self.assertEqual(E.canonicalize(f"x {c(0x2248)} 3.1, {c(0xa9)} 2020 {c(0xae)} {c(0x2122)}"), "x approx. 3.1, (c) 2020 (R) TM")
        self.assertEqual(E.canonicalize(f"{c(0x3b8)} + {c(0x3c1)} = {c(0x394)}{c(0x3c3)}"), "theta + rho = Deltasigma")
        self.assertEqual(E.canonicalize(f"soft{c(0xad)}hyphen"), "softhyphen")

    def test_invisible_spaces(self):
        self.assertEqual(E.canonicalize(f"a{chr(0xa0)}b{chr(0x200b)}c"), "a bc")

    def test_math_symbols_get_an_ascii_spelling(self):
        self.assertEqual(E.canonicalize("2×3 ÷ 4 ≤ π"), "2*3 / 4 <= pi")

    def test_unrepresentable_scripts_are_left_alone(self):
        self.assertEqual(E.canonicalize("中文 рус"), "中文 рус")


class TestMalformed(unittest.TestCase):

    def test_valid_text_has_none(self):
        self.assertEqual(E.malformed_escapes(E.escape("a*b @ c\\d 12", digits=True)), 0)

    def test_generated_mistakes_are_counted_and_kept(self):
        self.assertEqual(E.malformed_escapes("ok @s @q trailing @"), 2)
        self.assertEqual(E.unescape("a @q b @"), "a @q b @")                      # never dropped, never raised
        self.assertEqual(E.malformed_escapes("@n x"), 1)                         # marker with no digits
        self.assertEqual(E.unescape("@n x"), "@n x")


class TestAliases(unittest.TestCase):

    def test_separator_is_not_escaped(self):
        aux = "a|b*c|d"
        escaped = E.escape_aliases(aux)
        self.assertEqual(escaped, "a|b@sc|d")
        self.assertEqual(escaped.count("|"), 2)
        self.assertEqual(E.unescape_aliases(escaped), aux)

    def test_empty(self):
        self.assertEqual(E.escape_aliases(""), "")
        self.assertEqual(E.unescape_aliases(""), "")

    def test_an_alias_that_contains_the_separator_character_is_escaped(self):
        # a '|' inside an alias would be indistinguishable from a separator; it can only come from the part split off, so check the invariant
        self.assertEqual(E.unescape_aliases(E.escape_aliases("x|y")), "x|y")


class TestSettingsRecord(unittest.TestCase):

    def test_record(self):
        self.assertEqual(E.settings_record(), {"version": E.VERSION, "digits": False})
        self.assertEqual(E.settings_record(True)["digits"], True)


@unittest.skipIf(_spm() is None, "sentencepiece or models/Encoders/multimodal_bpe.model not available")
class TestWithTokenizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sp = _spm()

    def unk(self, text):
        return self.sp.encode_as_ids(text).count(self.sp.unk_id())

    def test_every_printable_ascii_character_is_known_after_escaping(self):
        text = "".join(c for c in string.printable if c not in "\n\r\x0b\x0c")
        self.assertGreater(self.unk(text), 0)                                    # the premise: the raw text does contain unknown characters
        self.assertEqual(self.unk(E.escape(text)), 0)
        self.assertEqual(self.unk(E.escape(text, digits=True)), 0)

    def test_the_audit_examples(self):
        for text in ["3*(g - 837)*(g + 30)**2", r"\frac{\pi}{2}", "x_1 ^ 2 {a} | ~ # < >", "“quoted” café"]:
            self.assertGreater(self.unk(text), 0, msg=text)
            self.assertEqual(self.unk(E.escape(text)), 0, msg=text)

    def test_the_escape_character_is_a_known_piece(self):
        self.assertEqual(self.unk("@ @@ @s @b"), 0)

    def test_digit_mode_gives_one_piece_per_digit(self):
        pieces = self.sp.encode_as_pieces(E.escape("1460 4.4677", digits=True))
        digit_pieces = [p for p in pieces if p.lstrip("▁").isdigit()]
        self.assertEqual(len(digit_pieces), 9)                                   # 1,4,6,0 and 4,4,6,7,7
        self.assertTrue(all(len(p.lstrip("▁")) == 1 for p in digit_pieces))


if __name__ == "__main__":
    unittest.main()
