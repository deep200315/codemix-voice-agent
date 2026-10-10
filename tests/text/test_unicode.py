import unicodedata

from codemix.text.unicode import (
    collapse_whitespace,
    lower_latin,
    nfc,
    strip_punctuation,
    strip_zero_width,
)


def test_nfc_composes_nukta_forms() -> None:
    decomposed = "ड़"  # ड + nukta
    assert nfc(decomposed) == unicodedata.normalize("NFC", decomposed)
    assert nfc(decomposed) == nfc("ड़")  # precomposed ड़ normalizes to the same thing


def test_zero_width_joiners_removed() -> None:
    assert strip_zero_width("క‌ష") == "కష"


def test_collapse_whitespace() -> None:
    assert collapse_whitespace("  kal\t  de  dunga \n") == "kal de dunga"


def test_lower_latin_leaves_indic_untouched() -> None:
    assert lower_latin("Kal कल SALARY") == "kal कल salary"


def test_strip_punctuation_keeps_decimals_and_indic_marks() -> None:
    assert strip_punctuation("हाँ, kal 2.5 baje! ठीक है।") == "हाँ  kal 2.5 baje  ठीक है "
