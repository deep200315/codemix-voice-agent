"""The text front end of the Indic neural voices (Parler, IndicF5): the reply as it is spoken.

The dialogue LLM writes code-mixed replies in Latin script ("Meeru payment cheyandi"). Both
voices read them far better in the voice's own script (results/2026-10-30/tts_candidates_te.md),
so, each step behind its flag:

0. `verbalize_numbers` (on unless turned off): digits become number words in the voice's
   script ("₹2,500" -> రెండు వేల ఐదు వందల రూపాయలు, "18th" -> अठारह तारीख), since the
   voices read digits as written or garble them (`codemix.text.verbalize`). Plainly English
   sentences keep their digits.
1. `transliterate`: romanized Hindi/Telugu words the romanized lexicon knows -> native script.
2. `loanwords`: English loanwords spelled the way they are said (payment -> పేమెంట్).
3. `spell_remaining` (only with both of the above): every Latin word still left is read as
   romanized Indic too, since the small lexicon misses words like "kattesthe". Acronyms the
   loanword lexicon lacks and tokens with digits stay as written.

Tamil fuses case endings onto English words, and Tanglish writes them with a hyphen ("app-la",
"loan-ai", "EMI-kku"; `romanize` writes a Tamil transcript that way too). On the full Tamil
path each part is spelled on its own and the two are joined into one Tamil word (ஆப்ல,
லோனை, ஈஎம்ஐக்கு); a hyphenated word the loanword lexicon knows whole ("auto-debit") is kept.
"""

import re
import unicodedata

from codemix.domain.enums import Lang
from codemix.text import native_script, verbalize
from codemix.text.loanwords import default_loanwords, spell_loanwords

_SUFFIXED = re.compile(r"(?<![\w-])([A-Za-z]+)-([A-Za-z]+)(?![\w-])")
_TA_PULLI = "\u0bcd"
# A vowel ending after a final consonant is written as its sign: லோன் + ஐ -> லோனை.
_TA_VOWEL_SIGN = dict(zip("அஆஇஈஉஊஎஏஐஒஓ", ["", *"ாிீுூெேைொோ"], strict=True))


def _tamil_word(word: str) -> str:
    """One Latin word on the full Tamil path: romanized Tamil, loanword, or the rules."""
    native = spell_loanwords(native_script.to_native_script(word, Lang.TA_EN), Lang.TA_EN)
    return native_script.spell_remaining(native, Lang.TA_EN)


def _join_tamil(stem: str, ending: str) -> str:
    if stem.endswith(_TA_PULLI) and ending[:1] in _TA_VOWEL_SIGN:
        return unicodedata.normalize("NFC", stem[:-1] + _TA_VOWEL_SIGN[ending[0]] + ending[1:])
    return stem + ending


def _fuse_tamil_endings(text: str) -> str:
    """ "app-la" -> ஆப்ல, "loan-ai" -> லோனை; "auto-debit" (a lexicon word) is left whole."""

    def fuse(m: re.Match[str]) -> str:
        if default_loanwords().spelling(m.group(0), Lang.TA_EN) is not None:
            return m.group(0)
        return _join_tamil(_tamil_word(m.group(1)), _tamil_word(m.group(2)))

    return _SUFFIXED.sub(fuse, text)


def spoken_form(
    text: str,
    lang: Lang,
    *,
    transliterate: bool,
    loanwords: bool,
    spell_remaining: bool,
    verbalize_numbers: bool = True,
) -> str:
    """`text` as the voice should read it in `lang`, each step behind its flag (module doc)."""
    if verbalize_numbers:
        text = verbalize.verbalize_numbers(text, lang)
    full_path = transliterate and loanwords and spell_remaining
    if full_path and lang is Lang.TA_EN:
        text = _fuse_tamil_endings(text)
    if transliterate:
        text = native_script.to_native_script(text, lang)
    if loanwords:
        text = spell_loanwords(text, lang)
    if full_path:
        text = native_script.spell_remaining(text, lang)  # what neither lexicon knew is Indic too
    return text
