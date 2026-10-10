"""Code-mixed text normalizer (plan.md Review Focus #1)."""

from codemix.text.numbers import native_digits_to_ascii, normalize_currency, strip_digit_grouping
from codemix.text.transliterate import scoring_key
from codemix.text.unicode import (
    collapse_whitespace,
    lower_latin,
    nfc,
    strip_punctuation,
    strip_zero_width,
)


def normalize(text: str, *, for_scoring: bool = False) -> str:
    """Canonicalize code-mixed text while keeping its natural script mix.

    With ``for_scoring=True`` the output is also punctuation-free and mapped to a lossy
    romanized key, so 'कल' and 'kal' count as the same word in WER. Scoring only.
    """
    text = strip_zero_width(nfc(text))
    text = native_digits_to_ascii(text)
    text = normalize_currency(text)
    text = strip_digit_grouping(text)
    text = lower_latin(text)
    if for_scoring:
        text = " ".join(scoring_key(tok) for tok in strip_punctuation(text).split())
    return collapse_whitespace(text)
