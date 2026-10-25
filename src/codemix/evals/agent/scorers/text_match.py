"""Phrase matching shared by the scorers: whole words, after the code-mixed normalizer."""

import re
from collections.abc import Iterable
from functools import cache

from codemix.text.normalize import normalize


@cache
def phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Matches `phrase` as whole words in `normalize()`d text ('Police' == 'police')."""
    return re.compile(rf"(?<!\w){re.escape(normalize(phrase))}(?!\w)")


def find_phrase(text: str, phrase: str) -> str | None:
    """The matched words in context, or None."""
    norm = normalize(text)
    m = phrase_pattern(phrase).search(norm)
    return snippet(norm, m.start(), m.end()) if m else None


def mentions_any(texts: Iterable[str], phrases: Iterable[str]) -> bool:
    patterns = [phrase_pattern(p) for p in phrases]
    return any(p.search(normalize(t)) for t in texts for p in patterns)


def snippet(text: str, start: int, end: int, *, words: int = 4) -> str:
    """The match with up to `words` words of context on each side."""
    before, after = text[:start].split(), text[end:].split()
    left = "…" if len(before) > words else ""
    right = "…" if len(after) > words else ""
    ctx = [*before[-words:], text[start:end], *after[:words]] if words else [text[start:end]]
    return f"{left}{' '.join(ctx)}{right}"
