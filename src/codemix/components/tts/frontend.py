"""The text front end of the Indic neural voices (Parler, IndicF5): the reply as it is spoken.

The dialogue LLM writes code-mixed replies in Latin script ("Meeru payment cheyandi"). Both
voices read them far better in the voice's own script (results/2026-10-30/tts_candidates_te.md),
so, each step behind its config flag:

1. `transliterate`: romanized Hindi/Telugu words the romanized lexicon knows -> native script.
2. `loanwords`: English loanwords spelled the way they are said (payment -> పేమెంట్).
3. `spell_remaining` (only with both of the above): every Latin word still left is read as
   romanized Indic too, since the small lexicon misses words like "kattesthe". Acronyms the
   loanword lexicon lacks and tokens with digits stay as written.
"""

from codemix.domain.enums import Lang
from codemix.text import native_script
from codemix.text.loanwords import spell_loanwords


def spoken_form(
    text: str, lang: Lang, *, transliterate: bool, loanwords: bool, spell_remaining: bool
) -> str:
    """`text` as the voice should read it in `lang`, each step behind its flag (module doc)."""
    if transliterate:
        text = native_script.to_native_script(text, lang)
    if loanwords:
        text = spell_loanwords(text, lang)
    if transliterate and loanwords and spell_remaining:
        text = native_script.spell_remaining(text, lang)  # what neither lexicon knew is Indic too
    return text
