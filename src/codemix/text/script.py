"""Per-token script detection and language-mix ratios.

Shared by the quality gate (Task 4), language router (Task 13),
language-match scorer (Task 14) and drift detector (Task 17).
"""

import unicodedata
from collections import Counter
from enum import StrEnum


class Script(StrEnum):
    LATIN = "latin"
    DEVANAGARI = "devanagari"
    TELUGU = "telugu"
    TAMIL = "tamil"


_RANGES: tuple[tuple[int, int, Script], ...] = (
    (0x0041, 0x024F, Script.LATIN),
    (0x1E00, 0x1EFF, Script.LATIN),
    (0x0900, 0x097F, Script.DEVANAGARI),
    (0xA8E0, 0xA8FF, Script.DEVANAGARI),
    (0x0C00, 0x0C7F, Script.TELUGU),
    (0x0B80, 0x0BFF, Script.TAMIL),
)


def char_script(ch: str) -> Script | None:
    if unicodedata.category(ch)[0] not in "LM":  # letters and combining marks only
        return None
    cp = ord(ch)
    return next((s for lo, hi, s in _RANGES if lo <= cp <= hi), None)


def token_script(token: str) -> Script | None:
    """Majority script of a token's letters; None for numbers and punctuation."""
    counts = Counter(s for ch in token if (s := char_script(ch)) is not None)
    return counts.most_common(1)[0][0] if counts else None


def script_mix(text: str) -> dict[Script, float]:
    """Share of word tokens in each script, e.g. {LATIN: 0.5, DEVANAGARI: 0.5}."""
    counts = Counter(s for tok in text.split() if (s := token_script(tok)) is not None)
    total = sum(counts.values())
    return {s: n / total for s, n in counts.items()} if total else {}


def dominant_script(text: str) -> Script | None:
    mix = script_mix(text)
    return max(mix, key=mix.__getitem__) if mix else None
