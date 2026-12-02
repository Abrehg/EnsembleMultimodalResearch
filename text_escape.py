"""
Reversible text layer in front of the shared SentencePiece tokenizer (CHANGELOG_text_escape.md, Round 1).

Why: models/Encoders/multimodal_bpe.model (vocab 32000, no byte fallback) has no piece for `* \\ ^ _ # < > { } | ~ \\``, for the math symbols
`× ÷ − √ π`, for typographic quotes or for accented letters. Each becomes the unknown token (id 1, which decodes as a "⁇" glyph), so the
decoder is trained to EMIT the unknown token for `*` in polynomial answers and `\\` in LaTeX. The vocabulary cannot grow (the encoder
and decoder embeddings are frozen/tied), so the fix is a text layer: characters the tokenizer lacks are written with characters it
has, and written back after decoding.

Two classes of change:
  * LOSSLESS (escape / unescape): the 12 ASCII characters above and `@` itself. Escape character `@` (a known piece) followed by one
    letter code; a literal `@` is written `@@`. unescape() reads left to right and takes `@@` as one unit, so a literal "@s" (an e-mail
    address) survives. unescape(escape(t)) == canonicalize(t) for every string.
  * LOSSY (canonicalize): typography and symbols that carry no information a model needs: curly quotes -> straight, unicode minus -> `-`,
    accented Latin letters -> the base letter, a few math symbols -> an ASCII spelling (pi, sqrt, <=, ...). Applied before escaping, so
    the inverse returns the canonical spelling, not the original. Scripts the tokenizer cannot represent (CJK, Cyrillic, Arabic) are left
    alone: they stay unknown and are counted by the audit, not hidden.

Optional DIGIT mode (an A/B arm only): every run of ASCII digits becomes `@n` + the digits separated by single spaces ("1460" ->
"@n1 4 6 0"), so a number is always one piece per digit instead of the tokenizer's 1 to 8 irregular chunks. Reversible: "5 3" (two
numbers) becomes "@n5 @n3".

Standard library only (no torch, no sentencepiece), so it can run on the login node and be imported by every stage script.

Stage hooks (Round 3): marker_path / read_marker / write_marker / resolve_layer / convert / convert_aliases, the part of the layer that
ocr_to_text.py and reasoning_to_text.py use to adopt, check and hand on the character space of the weights they start from.
"""
import json
import os
import re
import unicodedata

VERSION = "v1"
ESC = "@"

# ASCII characters the tokenizer has no piece for -> letter code after the escape character ("@" -> "@@").
LOSSLESS = {
    "@": "@",
    "*": "s",    # star
    "\\": "b",   # backslash
    "^": "c",    # caret
    "_": "u",    # underscore
    "#": "h",    # hash
    "<": "l",    # less-than
    ">": "g",    # greater-than
    "{": "o",    # open brace
    "}": "e",    # end brace
    "|": "p",    # pipe
    "~": "t",    # tilde
    "`": "k",    # backtick
}
DIGIT_MARK = "n"                       # "@n" starts a digit run in digit mode
_DECODE = {code: char for char, code in LOSSLESS.items()}
assert len(_DECODE) == len(LOSSLESS) and DIGIT_MARK not in _DECODE

# Lossy spellings (applied before escaping; the right-hand sides are ordinary ASCII or characters the tokenizer knows). Keys are code points
# so an invisible character (a no-break space, a zero-width space) is readable in the source.
CANONICAL = {chr(code): spelling for code, spelling in {
    # quotes
    0x2018: "'",   # LEFT SINGLE QUOTATION MARK
    0x2019: "'",   # RIGHT SINGLE QUOTATION MARK
    0x201A: "'",   # SINGLE LOW-9 QUOTATION MARK
    0x201B: "'",   # SINGLE HIGH-REVERSED-9 QUOTATION MARK
    0x201C: '"',   # LEFT DOUBLE QUOTATION MARK
    0x201D: '"',   # RIGHT DOUBLE QUOTATION MARK
    0x201E: '"',   # DOUBLE LOW-9 QUOTATION MARK
    0x2032: "'",   # PRIME
    0x2033: '"',   # DOUBLE PRIME
    0x02BB: "'",   # MODIFIER LETTER TURNED COMMA
    # dashes and minus
    0x2212: '-',   # MINUS SIGN
    0x2010: '-',   # HYPHEN
    0x2011: '-',   # NON-BREAKING HYPHEN
    0x2043: '-',   # HYPHEN BULLET
    # operators and bullets
    0x00D7: '*',   # MULTIPLICATION SIGN
    0x00F7: '/',   # DIVISION SIGN
    0x00B7: '.',   # MIDDLE DOT
    0x22C5: '*',   # DOT OPERATOR
    0x2022: '-',   # BULLET
    # currency, legal marks and approximate equality (measured: 5% of Orca-Math answers hold an approx. sign, XSum holds euro signs)
    0x2248: 'approx.',   # ALMOST EQUAL TO
    0x20AC: 'EUR ',   # EURO SIGN
    0x20B9: 'INR ',   # INDIAN RUPEE SIGN
    0x00A9: '(c)',   # COPYRIGHT SIGN
    0x00AE: '(R)',   # REGISTERED SIGN
    0x2122: 'TM',   # TRADE MARK SIGN
    # Greek letters used as math symbols
    0x03B1: 'alpha', 0x03B2: 'beta', 0x03B3: 'gamma', 0x03B4: 'delta', 0x03B5: 'epsilon', 0x03B8: 'theta', 0x03BB: 'lambda', 0x03BC: 'mu',
    0x03C1: 'rho', 0x03C3: 'sigma', 0x03C4: 'tau', 0x03C6: 'phi', 0x03C9: 'omega',
    0x0394: 'Delta', 0x03A3: 'Sigma', 0x03A9: 'Omega',
    # spaces
    0x00AD: '',   # SOFT HYPHEN
    0x00A0: ' ',   # NO-BREAK SPACE
    0x2009: ' ',   # THIN SPACE
    0x202F: ' ',   # NARROW NO-BREAK SPACE
    0x200B: '',   # ZERO WIDTH SPACE
    # fractions and relations
    0x00BD: '1/2',   # VULGAR FRACTION ONE HALF
    0x00BC: '1/4',   # VULGAR FRACTION ONE QUARTER
    0x00BE: '3/4',   # VULGAR FRACTION THREE QUARTERS
    0x2044: '/',   # FRACTION SLASH
    0x00B1: '+/-',   # PLUS-MINUS SIGN
    0x2264: '<=',   # LESS-THAN OR EQUAL TO
    0x2265: '>=',   # GREATER-THAN OR EQUAL TO
    0x2260: '!=',   # NOT EQUAL TO
    0x2192: '->',   # RIGHTWARDS ARROW
    0x2190: '<-',   # LEFTWARDS ARROW
    0x03C0: 'pi',   # GREEK SMALL LETTER PI
    0x221A: 'sqrt',   # SQUARE ROOT
    0x221E: 'inf',   # INFINITY
    # cp1252 control-range leftovers (mojibake of curly quotes, ellipsis, dashes)
    0x0091: "'",   # control character
    0x0092: "'",   # control character
    0x0093: '"',   # control character
    0x0094: '"',   # control character
    0x0085: '...',   # control character
    0x0096: '-',   # control character
    0x0097: '-',   # control character
    # Latin letters with no canonical decomposition
    0x00DF: 'ss',   # LATIN SMALL LETTER SHARP S
    0x00E6: 'ae',   # LATIN SMALL LETTER AE
    0x00C6: 'AE',   # LATIN CAPITAL LETTER AE
    0x0153: 'oe',   # LATIN SMALL LIGATURE OE
    0x0152: 'OE',   # LATIN CAPITAL LIGATURE OE
    0x00F8: 'o',   # LATIN SMALL LETTER O WITH STROKE
    0x00D8: 'O',   # LATIN CAPITAL LETTER O WITH STROKE
    0x0142: 'l',   # LATIN SMALL LETTER L WITH STROKE
    0x0141: 'L',   # LATIN CAPITAL LETTER L WITH STROKE
    0x0111: 'd',   # LATIN SMALL LETTER D WITH STROKE
    0x0110: 'D',   # LATIN CAPITAL LETTER D WITH STROKE
    0x00F0: 'd',   # LATIN SMALL LETTER ETH
    0x00D0: 'D',   # LATIN CAPITAL LETTER ETH
    0x00FE: 'th',   # LATIN SMALL LETTER THORN
    0x00DE: 'Th',   # LATIN CAPITAL LETTER THORN
    0x0131: 'i',   # LATIN SMALL LETTER DOTLESS I
}.items()}

_DIGIT_RUN = re.compile(r"[0-9]+")  # ASCII digits only (\d would also match other scripts' digits)
_DIGITS_AFTER_MARK = re.compile(r"[0-9](?: [0-9])*")


def _strip_accent(ch):
    """An accented Latin letter -> its base letter (canonical decomposition, not compatibility: superscripts and fractions stay)."""
    decomposed = unicodedata.normalize("NFD", ch)
    if decomposed != ch and decomposed[0].isascii() and decomposed[0].isalpha():
        return decomposed[0]
    return ch


def canonicalize(text):
    """The lossy step alone (idempotent)."""
    out = []
    for ch in text:
        if ch in CANONICAL:
            out.append(CANONICAL[ch])
        elif ord(ch) > 127:
            out.append(_strip_accent(ch))
        else:
            out.append(ch)
    return "".join(out)


def escape(text, digits=False):
    """canonicalize(text) with every character in LOSSLESS written as ESC + code (and, with digits=True, digit runs split)."""
    text = canonicalize(text)
    if not digits:
        return _escape_plain(text)
    # split() with a capture group alternates plain text (even indexes) and digit runs (odd indexes); the marker's own "@" is not escaped
    parts = _DIGIT_RUN.split(text)
    runs = _DIGIT_RUN.findall(text)
    out = []
    for k, plain in enumerate(parts):
        out.append(_escape_plain(plain))
        if k < len(runs):
            out.append(ESC + DIGIT_MARK + " ".join(runs[k]))
    return "".join(out)


def _escape_plain(text):
    return "".join(ESC + LOSSLESS[ch] if ch in LOSSLESS else ch for ch in text)


def unescape(text):
    """Inverse of escape() (digit runs included). A malformed sequence in generated text (an `@` followed by a code that does not exist,
    or a trailing `@`) is kept as it is, never dropped or raised, so a model's mistakes stay visible; see malformed_escapes()."""
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch != ESC or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        code = text[i + 1]
        if code in _DECODE:
            out.append(_DECODE[code])
            i += 2
        elif code == DIGIT_MARK:
            m = _DIGITS_AFTER_MARK.match(text, i + 2)
            if m:
                out.append(m.group(0).replace(" ", ""))
                i = m.end()
            else:
                out.append(ESC + code)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def malformed_escapes(text):
    """How many escape characters in `text` are not part of a valid sequence (the 'dangling escape' count of the free-run evaluation)."""
    bad, i, n = 0, 0, len(text)
    while i < n:
        if text[i] != ESC:
            i += 1
        elif i + 1 >= n:
            bad += 1
            i += 1
        elif text[i + 1] in _DECODE:
            i += 2
        elif text[i + 1] == DIGIT_MARK and _DIGITS_AFTER_MARK.match(text, i + 2):
            i = _DIGITS_AFTER_MARK.match(text, i + 2).end()
        else:
            bad += 1
            i += 1
    return bad


def escape_aliases(aux, digits=False, sep="|"):
    """escape() for an `aux` field of aliases joined by `sep` (the separator is itself in the escaped set, so each alias is escaped on
    its own and joined with the real separator)."""
    return sep.join(escape(a, digits=digits) for a in aux.split(sep)) if aux else aux


def unescape_aliases(aux, sep="|"):
    return sep.join(unescape(a) for a in aux.split(sep)) if aux else aux


def settings_record(digits=False):
    """What a compiled dataset's .meta.json records (and what a stage compares against)."""
    return {"version": VERSION, "digits": bool(digits)}


# --------------------------------------------------------------------------- #
# Stage hooks (CHANGELOG_text_escape.md, Round 3). text_to_text.py writes `<prefix>_text_escape.json` beside the weights of a stage that trained under
# the layer (the file holds settings_record()); a later stage reads the marker of the weights it starts from and works in the same character space.
# These are the same files and the same rules as text_to_text.py's own write_text_escape_marker / check_text_escape_matches, kept here so the
# OCR and reasoning stages (which do not import text_to_text.py) share one tested implementation.
# --------------------------------------------------------------------------- #
def marker_path(weights_dir, prefix):
    return os.path.join(weights_dir, f"{prefix}_text_escape.json")


def read_marker(weights_dir, prefix):
    """The settings recorded beside the weights `prefix`, or None (no marker: trained without the layer, or before it existed)."""
    if not prefix:
        return None
    path = marker_path(weights_dir, prefix)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f) or None


def write_marker(weights_dir, prefix, settings):
    """Record `settings` beside the weights `prefix` (atomically). Returns the path, or None when the layer is off (no marker is written then:
    weights trained without the layer are the unmarked ones). An existing marker that says something else is an error, never overwritten."""
    if not settings:
        return None
    path = marker_path(weights_dir, prefix)
    existing = read_marker(weights_dir, prefix)
    if existing is not None and existing != settings:
        raise ValueError(f"{path} records the text layer {existing}, but this run uses {settings}: the weights {prefix}_* were trained in the other "
                         f"character space. Use another weight prefix or remove the mismatch.")
    os.makedirs(weights_dir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(settings, f)
    os.replace(tmp, path)
    return path


def parse_switch(name, raw, digits_raw):
    """(mode, digits) from the two environment values of a stage: mode None = unset (adopt the starting weights' setting), False = '0', True = '1'.
    Anything else raises, so a typo cannot silently change the character space."""
    raw = (raw or "").strip()
    digits = (digits_raw or "").strip() == "1"
    if raw not in ("", "0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    if digits and raw != "1":
        raise ValueError(f"{name}_DIGITS=1 needs {name}=1")
    return (None if raw == "" else raw == "1"), digits


def resolve_layer(name, raw, digits_raw, start_marker, start_label):
    """The text-layer setting a stage runs under: None (off) or settings_record(). Unset adopts `start_marker`, the marker of the weights the stage
    starts from (None = trained without the layer). An explicit value that contradicts those weights raises: a decoder that learned one character
    space must not be silently moved into another. `name` is the stage's variable (for example 'R2T_TEXT_ESCAPE'), `start_label` names the weights."""
    mode, digits = parse_switch(name, raw, digits_raw)
    if mode is None:
        return dict(start_marker) if start_marker else None
    wanted = settings_record(digits) if mode else None
    if (wanted or None) != (start_marker or None):
        raise ValueError(f"{name}={raw.strip()!r}{' with digits' if digits else ''} asks for the text layer {wanted or 'off'}, but {start_label} was trained with "
                         f"{start_marker or 'it off (no marker)'}. Leave {name} unset to follow the starting weights, or start from weights trained "
                         f"with the setting you want.")
    return wanted


def convert(text, from_settings, to_settings):
    """`text`, written under the layer setting `from_settings`, written under `to_settings` (each None or a settings_record). Unchanged when the two
    are equal. Going to a setting that is off returns the canonical spelling (the layer's lossy step stays applied)."""
    if not text or (from_settings or None) == (to_settings or None):
        return text
    plain = unescape(text) if from_settings else text
    return escape(plain, digits=bool(to_settings["digits"])) if to_settings else canonicalize(plain)


def convert_aliases(aux, from_settings, to_settings, sep="|"):
    """convert() for an `aux` field of aliases joined by `sep` (each alias on its own, as escape_aliases does)."""
    if not aux or (from_settings or None) == (to_settings or None):
        return aux
    return sep.join(convert(a, from_settings, to_settings) for a in aux.split(sep))
