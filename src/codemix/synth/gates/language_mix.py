"""Language-mix gate: the dialogue matches the persona's language pair and English share."""

from codemix.domain.enums import Lang
from codemix.domain.synth import Rejection, SynthRow
from codemix.synth.gates.base import all_turns
from codemix.text.romanized import is_romanized_indic
from codemix.text.script import Script, script_mix, token_script
from codemix.text.unicode import nfc, strip_punctuation

_NATIVE = {Lang.HI_EN: Script.DEVANAGARI, Lang.TE_EN: Script.TELUGU, Lang.TA_EN: Script.TAMIL}

# Reply-vs-caller thresholds shared by the dialogue eval and shadow replay. Checked on the gold
# synthetic replies: 95% match their caller's mix within 0.3, and none is a pure-English reply
# to a caller at >= 0.3 Indic share.
LANGUAGE_TOLERANCE = 0.3
MIXED_CALLER_MIN = 0.3  # caller Indic share from which a reply in pure English is a miss
ENGLISH_REPLY_MAX = 0.1  # reply Indic share below which it counts as pure English


def _is_acronym(token: str) -> bool:
    # "EMI" would otherwise lowercase into the Telugu word "emi" ("what").
    return len(token) > 1 and token.isupper()


def indic_share(text: str, lang: Lang) -> float | None:
    """Share of words that are Indic (native script or romanized lexicon); None if no words.

    Counts the words as written (no normalize(): it would add "rupees" after "₹500" and
    lowercase acronyms). All-caps acronyms (EMI, UPI, NACH) count as English.
    """
    indic = total = 0
    for tok in strip_punctuation(nfc(text)).split():
        script = token_script(tok)
        if script is None:
            continue
        total += 1
        indic += script is _NATIVE[lang] or (
            script is Script.LATIN and not _is_acronym(tok) and is_romanized_indic(tok, lang)
        )
    return indic / total if total else None


def detect_lang(text: str, default: Lang) -> Lang:
    """The language pair whose Indic side covers more words; `default` on a tie."""
    shares = {lang: indic_share(text, lang) or 0.0 for lang in Lang}
    best = max(shares, key=shares.__getitem__)
    return best if shares[best] > shares[default] else default


class LanguageMixGate:
    """Reject foreign native scripts, and Indic shares far from `1 - persona.english_share`.

    The lexicon misses rarer words, so measured Indic share runs low; `tolerance` absorbs that.
    """

    def __init__(self, tolerance: float = 0.3) -> None:
        self.tolerance = tolerance

    def __call__(self, row: SynthRow) -> Rejection | None:
        text = " ".join(t.text for t in all_turns(row))
        lang = row.persona.lang
        allowed = {Script.LATIN, _NATIVE[lang]}
        foreign = sorted(s.value for s in script_mix(text) if s not in allowed)
        if foreign:
            return Rejection(
                reason="language_mix", detail=f"unexpected script: {', '.join(foreign)}"
            )
        share = indic_share(text, lang)
        expected = 1.0 - row.persona.english_share
        if share is None or abs(share - expected) > self.tolerance:
            measured = "no words" if share is None else f"{share:.2f}"
            return Rejection(
                reason="language_mix", detail=f"indic share {measured}, expected {expected:.2f}"
            )
        return None
