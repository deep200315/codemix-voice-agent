"""English loanwords in Tamil script as ASR writes them: other spellings, and case suffixes.

`romanize` turns a loanword in native script back into English through the loanword lexicon
(பேமெண்ட் -> "payment"), which needs the exact spelling. Tamil defeats that twice:
- Tamil script spells an English word many ways (பேமெண்ட் / பேமென்ட், ரிஃபரென்ஸ் / ரெஃபரன்ஸ்):
  the vowels and the n/l/s letters vary, the consonant skeleton mostly does not. A word the
  exact table misses is matched on its skeleton when it has `MIN_SKELETON`+ consonants and
  exactly one English word or acronym has it (names are left out: சூப்பர் is not "subbarao");
  a double is written once in the skeleton, since ASR doubles freely (ரெக்கார்ட், ரிகார்ட்).
- Tamil fuses case endings onto the word: லோனை (loan + ai), ஆப்ல (app + la), EMIக்கு. The
  stem is looked up and the ending kept as Tanglish writes it: "loan-ai", "app-la".
Only words that are not known Tamil words get here (`romanize_word` checks that first).
"""

import re

from codemix.domain.enums import Lang
from codemix.text.loanwords import Loanwords

_PULLI = "்"
_SKELETON_MERGE = str.maketrans("ணநளசஷ", "னனலஸஸ")
_CONSONANTS = frozenset("கஙசஞடணதநபமரலழளறனஜஷஸஹ")  # not the glides ய வ
_NATIVE_ONLY = frozenset("ழற")  # letters English loanwords are not spelled with
MIN_SKELETON = 4
# Endings added after the stem (ஆப்ல, டெலிவரிக்கு), then endings that replace a final pulli
# with a vowel sign (லோனை = லோன் + ஐ). Longest first.
_ENDINGS = (
    ("கிட்ட", "kitta"), ("க்கு", "kku"), ("லயே", "laye"), ("ல்ல", "lla"), ("ல", "la"),
    ("கு", "ku"), ("னு", "nu"),
)  # fmt: skip
_VOWEL_ENDINGS = (
    ("ுக்கு", "ukku"), ("ோட", "oda"), ("ில்", "il"), ("ுல", "ula"), ("ும்", "um"),
    ("ை", "ai"), ("ா", "aa"),
)  # fmt: skip


_GEMINATE = re.compile(f"([\u0b95-\u0bb9]){_PULLI}\\1")


def skeleton(tamil: str) -> str:
    """The consonant letters, a double written once (ரெக்கார்ட் and ரிகார்ட் are both ரகரட)."""
    single = _GEMINATE.sub(r"\1", tamil.translate(_SKELETON_MERGE))
    return "".join(c for c in single if c in _CONSONANTS)


def skeletons(lexicon: Loanwords) -> dict[str, str]:
    """Skeleton -> English word, for the skeletons exactly one English word or acronym has."""
    seen: dict[str, set[str]] = {}
    for english, spellings in [*lexicon.acronyms.items(), *lexicon.words.items()]:
        if english in lexicon.names or Lang.TA_EN not in spellings:
            continue
        if len(key := skeleton(spellings[Lang.TA_EN])) >= MIN_SKELETON:
            seen.setdefault(key, set()).add(english)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def _stem(word: str, exact: dict[str, str], shapes: dict[str, str]) -> str | None:
    if word in exact:
        return exact[word]
    if _NATIVE_ONLY & set(word) or len(key := skeleton(word)) < MIN_SKELETON:
        return None
    return shapes.get(key)


def tamil_loanword(word: str, exact: dict[str, str], shapes: dict[str, str]) -> str | None:
    """The English `word` spells (with any case ending, "loan-ai"), or None.

    `exact` maps Tamil spellings to English (the lexicon reversed); `shapes` is `skeletons`.
    """
    if english := _stem(word, exact, shapes):
        return english
    for ending, latin in _ENDINGS:
        stem = word.removesuffix(ending)
        if stem != word and len(stem) > 1 and (english := _stem(stem, exact, shapes)):
            return f"{english}-{latin}"
    for ending, latin in _VOWEL_ENDINGS:
        stem = word.removesuffix(ending)
        if stem != word and len(stem) > 1 and (english := _stem(stem + _PULLI, exact, shapes)):
            return f"{english}-{latin}"
    return None
