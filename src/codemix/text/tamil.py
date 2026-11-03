"""Tamil script <-> everyday romanized Tanglish, both directions, by rule plus a word list.

`indic_transliteration`'s TAMIL scheme is no use here: Tamil script writes k/g, ch/j/s, t/d,
th/dh and p/b with one letter each, and sanscript reads every one as the last of its class
(க -> "gha", ப -> "bha", so பண்ணுங்க -> "bhaṇṇuṅgha"). Tamil does not mark voicing because
it is predictable from position, and that is what both directions encode:

`romanize_tamil` (script -> Latin, for the dialogue model, which reads romanized code-mix):
a stop is voiceless at the start of a word and when doubled (கட்டணும் -> "kattanum"),
voiced after a nasal (கண்டிப்பா -> "kandippa", வந்து -> "vandhu", ரொம்ப -> "romba") and,
for க ட த, between vowels (மகன் -> "magan", படம் -> "padam", அது -> "adhu"); ச is "s"
at the start and between vowels (சரி -> "sari", காசு -> "kaasu"), "ch" doubled
(பச்சை -> "pachai") and "j" after ஞ (கொஞ்சம் -> "konjam"); ங்க is "ng"
(சொல்லுங்க -> "sollunga"), ற்ற "tr", ன்ற "ndr" (நன்றி -> "nandri"), ழ "zh".
Long vowels are doubled (aa, ee, oo) except e/o, which Tanglish writes short either way. A final
long ā stays "aa" (கண்டிப்பா -> "kandippaa", கட்டலாமா -> "kattalaamaa") although people often
type it short: the question and adverb endings (-ā) would otherwise read back as the short -a of
infinitives and "illa", and the voice would say a statement for a question.

`to_tamil` (Latin -> script, for the voices): the same rules read backwards, with the choices
casual spelling leaves open made the common way: "n" is ந at the start of a word and ன
elsewhere, "l" is ல, a word-final "num" is ணும் (venum, kattanum), and e/o are long before a
single consonant and short before a cluster or a double (the Telugu rule). The word list
(`tamil_words.TANGLISH_SPELLINGS`) overrides the rules for the frequent words they get wrong
(theriyum, pannunga, naalaikku, kandippa). Unreviewed by a native speaker; see the README.
"""

import re
import unicodedata

from codemix.text.tamil_words import TANGLISH_SPELLINGS

# --- Tamil script -> Latin ----------------------------------------------------------------


def _latin(words: str) -> tuple[str, ...]:
    return tuple(words.split())


_PULLI = "்"
_AYTHAM = "ஃ"
_VOWELS = dict(zip("அஆஇஈஉஊஎஏஐஒஓஔ", _latin("a aa i ee u oo e e ai o o au"), strict=True))
_SIGNS = dict(zip("ாிீுூெேைொோௌ", _latin("aa i ee u oo e e ai o o au"), strict=True))
_BASE = dict(
    zip(
        "கஙசஞடணதநபமயரலவழளறனஜஷஸஹ",
        _latin("k ng ch ny t n th n p m y r l v zh l r n j sh s h"),
        strict=True,
    )
)
_ROMANIZED_AS = {"ஏன்": "yen"}  # "en" is என் ("my")
_NASALS = frozenset("ஙஞணநமன")
_STOPS = frozenset("கசடதபற")


def _units(word: str) -> list[tuple[str, str]]:
    """(letter, vowel) pairs: vowel is a sign's Latin, "" for a pulli, "a" when inherent."""
    units: list[tuple[str, str]] = []
    for ch in word:
        if ch in _SIGNS and units and units[-1][0] in _BASE:
            units[-1] = (units[-1][0], _SIGNS[ch])
        elif ch == _PULLI and units and units[-1][0] in _BASE:
            units[-1] = (units[-1][0], "")
        elif ch in _BASE:
            units.append((ch, "a"))
        elif ch in _VOWELS:
            units.append((ch, _VOWELS[ch]))
        elif ch == _AYTHAM:
            units.append((ch, ""))
    return units


def _consonant(
    letter: str, prev: str | None, after_vowel: bool, nxt: str | None, *, pulli: bool
) -> str:
    """Latin for one consonant letter, given the pulli consonant before it (if any)."""
    if letter == "ங" and nxt == "க":
        return "ng"
    if letter == "ஞ" and nxt == "ச":
        return "n"
    if letter == "ச" and nxt == "ச":
        return ""  # ச்ச is written "ch" once
    if letter == "ற" and nxt == "ற":
        return "t"
    if prev == _AYTHAM:
        return {"ப": "f", "ஜ": "z"}.get(letter, _BASE[letter])
    if letter not in _STOPS:
        return _BASE[letter]
    if pulli and (prev is None or nxt == letter):  # voiceless before a consonant: க்க, த்த
        return "t" if letter == "த" else _BASE[letter]
    if prev == "ங" and letter == "க":
        return ""
    if prev == "ஞ" and letter == "ச":
        return "j"
    if prev == "ன" and letter == "ற":
        return "dr"
    if prev in _NASALS:
        return {"க": "g", "ச": "ch", "ட": "d", "த": "dh", "ப": "b", "ற": "r"}[letter]
    if prev is not None:  # after another consonant, doubled or not
        return {"ச": "ch", "ற": "r"}.get(letter, _BASE[letter])
    if after_vowel:
        return {"க": "g", "ச": "s", "ட": "d", "த": "dh", "ப": "b", "ற": "r"}[letter]
    return {"ச": "s"}.get(letter, _BASE[letter])  # word-initial


def romanize_tamil(word: str) -> str:
    """One Tamil-script word in everyday Tanglish spelling (module doc)."""
    if word in _ROMANIZED_AS:
        return _ROMANIZED_AS[word]
    units = _units(unicodedata.normalize("NFC", word))
    out: list[str] = []
    prev: str | None = None  # the pulli consonant just before, if any
    after_vowel = False
    for i, (letter, vowel) in enumerate(units):
        nxt = units[i + 1][0] if i + 1 < len(units) and not vowel else None
        if letter in _VOWELS:
            out.append(vowel)
        elif letter == _AYTHAM:
            out.append("" if nxt in ("ப", "ஜ") else "k")
        else:
            out.append(_consonant(letter, prev, after_vowel, nxt, pulli=not vowel) + vowel)
        prev = letter if not vowel and letter not in _VOWELS else None
        after_vowel = bool(vowel)
    return "".join(out)


# --- Latin -> Tamil script ----------------------------------------------------------------

_V_INDEPENDENT = {
    "a": "அ", "aa": "ஆ", "i": "இ", "ee": "ஈ", "ii": "ஈ", "u": "உ", "oo": "ஊ", "uu": "ஊ",
    "e": "எ", "E": "ஏ", "ae": "ஏ", "ai": "ஐ", "o": "ஒ", "O": "ஓ", "au": "ஔ",
}  # fmt: skip
_V_SIGN = {
    "a": "", "aa": "ா", "i": "ி", "ee": "ீ", "ii": "ீ", "u": "ு", "oo": "ூ", "uu": "ூ",
    "e": "ெ", "E": "ே", "ae": "ே", "ai": "ை", "o": "ொ", "O": "ோ", "au": "ௌ",
}  # fmt: skip
# Longest first. Values are Tamil consonant sequences, pulli between letters.
_CLUSTERS = (
    ("ndr", "ன்ற"), ("ndh", "ந்த"), ("nth", "ந்த"), ("tth", "த்த"), ("chch", "ச்ச"),
    ("cch", "ச்ச"), ("tr", "ட்ர"), ("ngk", "ங்க"), ("ngg", "ங்க"), ("nch", "ஞ்ச"),
    ("nj", "ஞ்ச"), ("nd", "ண்ட"), ("nt", "ண்ட"), ("mb", "ம்ப"), ("mp", "ம்ப"),
    ("tt", "ட்ட"), ("dd", "ட்ட"), ("kk", "க்க"), ("gg", "க்க"), ("pp", "ப்ப"), ("bb", "ப்ப"),
    ("rr", "ற்ற"), ("ll", "ல்ல"), ("nn", "ன்ன"), ("mm", "ம்ம"), ("yy", "ய்ய"), ("vv", "வ்வ"),
    ("ss", "ஸ்ஸ"), ("zh", "ழ"), ("sh", "ஷ"), ("th", "த"), ("dh", "த"), ("kh", "க"),
    ("gh", "க"), ("ph", "ஃப"), ("bh", "ப"), ("ny", "ஞ"), ("ch", "ச"), ("ng", "ங"),
    ("k", "க"), ("g", "க"), ("q", "க"), ("c", "க"), ("j", "ஜ"), ("z", "ஜ"), ("t", "ட"),
    ("d", "ட"), ("p", "ப"), ("b", "ப"), ("f", "ஃப"), ("m", "ம"), ("y", "ய"), ("r", "ர"),
    ("l", "ல"), ("v", "வ"), ("w", "வ"), ("h", "ஹ"), ("x", "க்ஸ"), ("s", "ச"), ("n", "ன"),
    ("N", "ண"), ("L", "ள"), ("R", "ற"),
)  # fmt: skip
_VOWEL_KEYS = ("aa", "ai", "au", "ae", "ee", "ii", "oo", "uu", "a", "i", "u", "e", "o")
_FINAL_NUM = re.compile(r"(?<=[aeiou])num(?=(nu|na|aa|a|ga)?$)")  # -ணும், -ணும்னு


def _tokens(word: str) -> list[tuple[str, str]]:
    """("v", key) / ("c", latin) tokens, longest match first."""
    toks: list[tuple[str, str]] = []
    i = 0
    while i < len(word):
        v = next((k for k in _VOWEL_KEYS if word.startswith(k, i)), None)
        if v is not None:
            toks.append(("v", v))
            i += len(v)
            continue
        c = next((k for k, _ in _CLUSTERS if word.startswith(k, i)), None)
        if c is None:
            i += 1  # a character with no Tamil reading (apostrophe, digit): dropped
            continue
        toks.append(("c", c))
        i += len(c)
    return toks


_CLUSTER = dict(_CLUSTERS)
# Between vowels a single k/t/th/p/ch is the double: the single letter is spelled g/d/dh/b/s.
_INTERVOCALIC = {"k": "க்க", "t": "ட்ட", "th": "த்த", "p": "ப்ப", "ch": "ச்ச", "tr": "ற்ற"}
_AFTER_R = {"k": "க்க", "th": "த்த", "p": "ப்ப", "ch": "ச்ச"}  # பார்த்து, சேர்க்க
_SHORT_EO_PREFIXES = ("theri", "therinj", "kodu", "kodi", "pongal", "kozh", "seyy", "sel")
# Colloquial present tense: போறேன், பேசுறேன், சொல்றேன், பண்றாங்க (ற after u, o, l, n).
_PRESENT_R = re.compile(r"(?<=[uoln])r(?=(en|eenga|om|aanga|anga|aan|aa|aar|aanu)$)")
_PLURAL_GAL = re.compile(r"ngal")  # -கள் (ungal, neengal, ungalukku) is always ள


def _consonants(latin: str, prev: tuple[str, str] | None, nxt: tuple[str, str] | None) -> str:
    """The Tamil letters for one consonant token, from its neighbours."""
    initial, final = prev is None, nxt is None
    intervocalic = prev is not None and prev[0] == "v" and nxt is not None and nxt[0] == "v"
    if latin == "ng":  # "unga", "thangam": ங்க before a vowel, ங் otherwise
        return "ங" if final else "ங்க"
    if intervocalic and latin in _INTERVOCALIC:
        return _INTERVOCALIC[latin]
    if prev == ("c", "r") and nxt is not None and nxt[0] == "v" and latin in _AFTER_R:
        return _AFTER_R[latin]
    if latin == "s" and (final or nxt[0] == "c"):  # type: ignore[index]
        return "ஸ"  # "kastam", "aaspatthiri"; Tamil words do not end in s
    if latin == "n" and initial:
        return "ந"
    return _CLUSTER[latin]


def _vowel(latin: str, following: str | None, *, short: bool) -> str:
    """e/o: long before a single consonant or at the end; short before a cluster or double."""
    if latin not in ("e", "o") or short:
        return latin
    if following is None or _PULLI not in following:
        return latin.upper()
    return latin


def to_tamil(word: str) -> str:
    """One romanized Tanglish word in Tamil script (module doc); the word list wins."""
    key = word.lower()
    if key in TANGLISH_SPELLINGS:
        return TANGLISH_SPELLINGS[key]
    short_first = key.startswith(_SHORT_EO_PREFIXES)
    key = _PLURAL_GAL.sub("ngaL", _PRESENT_R.sub("R", _FINAL_NUM.sub("Num", key)))
    if key.startswith("pann"):
        key = "paNN" + key[4:]
    toks = _tokens(key)
    native = [
        _consonants(latin, toks[i - 1] if i else None, toks[i + 1] if i + 1 < len(toks) else None)
        if kind == "c"
        else ""
        for i, (kind, latin) in enumerate(toks)
    ]
    out: list[str] = []
    seen_eo = False
    for i, (kind, latin) in enumerate(toks):
        prev = toks[i - 1] if i else None
        if kind == "v":
            following = native[i + 1] if i + 1 < len(toks) else None
            v = latin if i == 0 else _vowel(latin, following, short=short_first and not seen_eo)
            seen_eo = seen_eo or latin in ("e", "o")
            out.append(_V_INDEPENDENT[v] if prev is None or prev[0] == "v" else _V_SIGN[v])
            continue
        if prev is not None and prev[0] == "c":
            out.append(_PULLI)
        out.append(native[i])
        if i + 1 == len(toks):
            out.append(_PULLI)
    return unicodedata.normalize("NFC", "".join(out))
