"""Scoring-only canonical form: maps 'कल', 'Kal' and 'kal' to the same key.

This is deliberately lossy (it merges long/short vowels, retroflex/dental stops and
doubled consonants) and must only be used for WER scoring, never for text shown to
users or fed to models. Report it alongside script-preserving WER (Task 3).
Known gaps: the 'y' glide ('आई' -> 'ai', 'aayi' -> 'ayi'), nasal endings
('नहीं' -> 'nahi', not 'nahin') and English loanwords written in Devanagari
('सैलरी' != 'salary').
"""

import re
import unicodedata

from indic_transliteration import sanscript

from codemix.text.script import Script, token_script
from codemix.text.tamil import romanize_tamil

_VIRAMA = "्"
_NUKTA = "़"


def _is_consonant(ch: str) -> bool:
    return "क" <= ch <= "ह" or "क़" <= ch <= "य़"


def _is_matra(ch: str) -> bool:
    return "ा" <= ch <= "ौ" or ch in "ॢॣ"


def _aksaras(word: str) -> list[list[str]]:
    """Split a Devanagari word into consonant/vowel units with their marks attached."""
    units: list[list[str]] = []
    for ch in word:
        is_mark = ch in (_NUKTA, _VIRAMA) or _is_matra(ch) or "ऀ" <= ch <= "ः"
        if units and is_mark:
            units[-1].append(ch)
        else:
            units.append([ch])
    return units


def _has_inherent_schwa(unit: list[str]) -> bool:
    return _is_consonant(unit[0]) and not any(_is_matra(c) or c == _VIRAMA for c in unit[1:])


def _has_vowel(unit: list[str]) -> bool:
    return not (_is_consonant(unit[0]) and _VIRAMA in unit)


def delete_schwa(word: str) -> str:
    """Hindi schwa deletion: drop the word-final inherent 'a', then medial ones in V C[a] C V."""
    units = _aksaras(word)
    if len(units) < 2:
        return word
    if _has_inherent_schwa(units[-1]):
        units[-1].append(_VIRAMA)
    for i in range(len(units) - 2, 0, -1):
        nxt = units[i + 1]
        if (
            _has_inherent_schwa(units[i])
            and _has_vowel(units[i - 1])
            and _is_consonant(nxt[0])
            and _has_vowel(nxt)
        ):
            units[i].append(_VIRAMA)
    return "".join("".join(u) for u in units)


_NASAL_BEFORE_LETTER = re.compile(r"(?:ṃ|m̐|~)(?=[a-zāīūṛēōèòṅñṇśṣḍṭḷ])")
_NASAL_FINAL = re.compile(r"(?:ṃ|m̐|~)")
_IAST_FIXES = (("ś", "sh"), ("ṣ", "sh"), ("ṛ", "ri"), ("r̤", "r"))
_CA = re.compile(r"c(?!h)")


def _iast_to_latin(iast: str) -> str:
    """Make IAST look like everyday romanized Hinglish/Tenglish."""
    s = _NASAL_BEFORE_LETTER.sub("n", iast)
    s = _NASAL_FINAL.sub("", s)
    for a, b in _IAST_FIXES:
        s = s.replace(a, b)
    s = s.replace("ch", "chh")  # IAST 'ch' is छ; romanized 'chh' collapses to 'ch' below
    s = _CA.sub("ch", s)  # IAST 'c' is च, written 'ch' when romanized
    stripped = unicodedata.normalize("NFD", s)
    return "".join(c for c in stripped if not unicodedata.combining(c))


_LATIN_RULES = (("ee", "i"), ("oo", "u"), ("ph", "f"), ("w", "v"), ("z", "j"), ("q", "k"))
_DOUBLES = re.compile(r"([a-z])\1+")


def latin_key(token: str) -> str:
    """Spelling-variant-insensitive key for a romanized token ('doonga' -> 'dunga')."""
    s = token.lower()
    for a, b in _LATIN_RULES:
        s = s.replace(a, b)
    return _DOUBLES.sub(r"\1", s)


def to_latin(token: str) -> str:
    """Transliterate a Devanagari, Telugu or Tamil token to plain romanized Latin."""
    script = token_script(token)
    if script is Script.DEVANAGARI:
        return _iast_to_latin(
            sanscript.transliterate(delete_schwa(token), sanscript.DEVANAGARI, sanscript.IAST)
        )
    if script is Script.TELUGU:
        return _iast_to_latin(sanscript.transliterate(token, sanscript.TELUGU, sanscript.IAST))
    if script is Script.TAMIL:
        return romanize_tamil(token)
    return token


def scoring_key(token: str) -> str:
    return latin_key(to_latin(token))
