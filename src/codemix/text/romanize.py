"""Everyday romanization of native-script Telugu, Hindi and Tamil for the dialogue model.

Whisper writes Telugu speech in Telugu script, but the dialogue model was tuned on romanized
Tenglish/Hinglish (data/synth holds no native script) and answers a Telugu-script turn with
syllable salad (call 295b5dc3, 2026-10-30). `romanize` rewrites such a transcript the way the
training data is written: Telugu/Hindi words in everyday Latin ("naaku", "cheppandi"),
English loanwords spelled back to English through the loanword lexicon ("పేమెంట్" ->
"payment", "ఈఎంఐ" -> "EMI"), digits, punctuation and Latin words untouched. Unlike
`transliterate.to_latin`, a lossy scoring key, it keeps vowel length ("meeru", not "miru").
Tamil script is read by its own rules (`text/tamil.py`; sanscript cannot voice Tamil stops):
"எனக்கு கொஞ்சம் டைம் வேணும்" -> "enakku konjam time venum".
"""

import re
import unicodedata
from functools import lru_cache

from indic_transliteration import sanscript

from codemix.domain.enums import Lang
from codemix.text.loanwords import Loanwords, default_loanwords
from codemix.text.romanized import is_romanized_indic
from codemix.text.script import Script, char_script, token_script
from codemix.text.tamil import romanize_tamil
from codemix.text.tamil_loanwords import skeletons, tamil_loanword
from codemix.text.transliterate import delete_schwa, to_latin

_LANG = {Script.TELUGU: Lang.TE_EN, Script.DEVANAGARI: Lang.HI_EN, Script.TAMIL: Lang.TA_EN}
_SCHEME = {Script.TELUGU: sanscript.TELUGU, Script.DEVANAGARI: sanscript.DEVANAGARI}

# IAST consonants -> everyday Latin, applied in order ("ch" is the aspirate in IAST).
_CONSONANTS = (
    ("jñ", "gn"),
    ("ch", "chh"),
    ("ṭh", "th"),
    ("ḍh", "dh"),
    ("ṭ", "t"),
    ("ḍ", "d"),
    ("ṇ", "n"),
    ("ḷ", "l"),
    ("ḻ", "l"),
    ("r̤", "r"),
    ("ś", "sh"),
    ("ṣ", "sh"),
    ("ñ", "n"),
    ("ṅ", "n"),
    ("ṛ", "ri"),
    ("ṝ", "ri"),
    ("ḥ", "h"),
)
_PLAIN_C = re.compile(r"c(?!h)")
_ANUSVARA = "ṃ"
_ANUSVARA_LABIAL = re.compile(_ANUSVARA + r"(?=[pbm])")
_ANUSVARA_OTHER = re.compile(_ANUSVARA + r"(?=[a-zà-ɏḀ-ỿ])")
_CANDRABINDU = re.compile(r"~|m̐")
# Vowel length is spelled the way each community writes it: "naaku", "meeru" / "aapka", "kijiye".
_VOWELS = {
    Script.TELUGU: (("ā", "aa"), ("ī", "ee"), ("ū", "oo"), ("è", "e"), ("ò", "o")),
    Script.DEVANAGARI: (("ā", "aa"), ("ī", "i"), ("ū", "oo")),
}
# Hindi ends words in a short "a" ("aapka", "diya") and a final anusvara is "n" ("nahin").
_FINAL_AA = re.compile("\u0101$")
_FINAL_ANUSVARA = re.compile("\u1e43$")
# Native function words whose spelling doubles as an English loanword ("లో" is "lo", not "low").
_NEVER_REVERSED = frozenset(
    {"\u0c32\u0c4b", "\u0c2e\u0c40", "\u0939\u0940", "\u0939\u0948", "\u0939\u094b", "\u092a\u0947"}
    # Tamil: மணி is "o'clock" (not "money"), வரி "tax", ஆம் "yes", பை "bag", தன் "own"
    | {"மணி", "வரி", "ஆம்", "பை", "தன்"}
)
# ड़ / ढ़ (precomposed or consonant + nukta) are written "d"/"dh" ("thoda"), never "ri".
_NUKTA_RETROFLEX = (
    ("ड़", "ड"),
    ("ढ़", "ढ"),
    ("ड़", "ड"),
    ("ढ़", "ढ"),
)


# A run of Telugu, Tamil or Devanagari letters and marks (plus the joiners Indic text carries), so
# a mixed token like "EMIకి" is handled piecewise; the danda (U+0964/5) is punctuation, not a word.
_NATIVE_RUN = re.compile("[\u0900-\u0963\u0966-\u097f\u0b80-\u0bff\u0c00-\u0c7f\u200c\u200d]+")
_JOINERS = "\u200c\u200d"


def _reverse(lexicon: Loanwords, lang: Lang) -> dict[str, str]:
    """Native spelling -> the English word or acronym it stands for (acronyms win ties)."""
    pairs = [(v[lang], k) for k, v in lexicon.acronyms.items() if lang in v]
    pairs += [(v[lang], k) for k, v in lexicon.words.items() if lang in v]
    return {unicodedata.normalize("NFC", spelling): word for spelling, word in reversed(pairs)}


@lru_cache(maxsize=3)
def _default_reverse(lang: Lang) -> dict[str, str]:
    return _reverse(default_loanwords(), lang)


@lru_cache(maxsize=1)
def _default_ta_skeletons() -> dict[str, str]:
    return skeletons(default_loanwords())


def _word(word: str, script: Script) -> str:
    if script is Script.TAMIL:
        return romanize_tamil(word)
    if script is Script.DEVANAGARI:
        for a, b in _NUKTA_RETROFLEX:
            word = word.replace(a, b)
        word = delete_schwa(word)
    s = sanscript.transliterate(word, _SCHEME[script], sanscript.IAST)
    if script is Script.DEVANAGARI:
        s = _FINAL_ANUSVARA.sub("n", _FINAL_AA.sub("a", s))
    for a, b in _CONSONANTS:
        s = s.replace(a, b)
    s = _PLAIN_C.sub("ch", s)
    s = _ANUSVARA_LABIAL.sub("m", s)
    s = _ANUSVARA_OTHER.sub("n", s)
    s = s.replace(_ANUSVARA, "m")
    s = _CANDRABINDU.sub("n", s)
    for a, b in _VOWELS[script]:
        s = s.replace(a, b)
    decomposed = unicodedata.normalize("NFD", s)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def romanize_word(word: str, lexicon: Loanwords | None = None) -> str:
    """One native-script word in everyday Latin; other words come back unchanged."""
    script = token_script(word)
    if script not in _LANG:
        return word
    lang = _LANG[script]
    phonetic = _word(word, script)
    if word in _NEVER_REVERSED or is_romanized_indic(phonetic, lang):
        return phonetic  # a real Telugu/Hindi word that happens to spell an English one
    table = _default_reverse(lang) if lexicon is None else _reverse(lexicon, lang)
    english = table.get(unicodedata.normalize("NFC", word))
    if english is None and lang is Lang.TA_EN:  # spelling variants, case suffixes (லோனை)
        shapes = _default_ta_skeletons() if lexicon is None else skeletons(lexicon)
        english = tamil_loanword(unicodedata.normalize("NFC", word), table, shapes)
    if english is None or len(english) <= 2:  # "आई" is "aai" far more often than the letter "I"
        return phonetic
    return english


def _leftover(token: str) -> str:
    """Last resort for a run the rules left native (a stray mark, say): the scoring key."""
    if any(char_script(ch) in _LANG for ch in token):
        return to_latin(token)
    return token


def romanize(text: str, lexicon: Loanwords | None = None) -> str:
    """Write every Telugu/Tamil/Devanagari run of `text` in everyday Latin; keep everything else.

    Runs are converted inside mixed tokens too ("EMIకి" -> "EMIki"), and no native letter
    survives: whatever the rules cannot read falls back to `transliterate.to_latin`.
    """

    def convert(match: re.Match[str]) -> str:
        run = match.group(0).strip(_JOINERS)
        return romanize_word(run, lexicon) if run else ""

    out = _NATIVE_RUN.sub(convert, text)
    return " ".join(_leftover(tok) for tok in out.split(" ")) if _NATIVE_RUN.search(out) else out


def has_native_script(text: str) -> bool:
    """Whether any word of `text` is written in Telugu, Tamil or Devanagari."""
    return any(token_script(tok) in _LANG for tok in text.split())
