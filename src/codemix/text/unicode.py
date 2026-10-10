"""Script-agnostic Unicode clean-up."""

import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"))


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def strip_zero_width(text: str) -> str:
    """Drop ZWJ/ZWNJ/ZWSP/BOM, which ASR and keyboards emit inconsistently."""
    return text.translate(_ZERO_WIDTH)


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def lower_latin(text: str) -> str:
    """Lowercase. Devanagari and Telugu have no case, so only Latin letters change."""
    return text.lower()


def strip_punctuation(text: str) -> str:
    """Replace punctuation (incl. danda) with spaces; keep '.' and ',' between digits."""
    out = []
    for i, ch in enumerate(text):
        if unicodedata.category(ch).startswith("P"):
            between_digits = (
                ch in ".,"
                and 0 < i < len(text) - 1
                and text[i - 1].isdigit()
                and text[i + 1].isdigit()
            )
            out.append(ch if between_digits else " ")
        else:
            out.append(ch)
    return "".join(out)
