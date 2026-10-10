"""Regex PII detectors for Indian identifiers.

Shared by the synthetic-data PII gate (Task 4) and the PII-echo guard (Task 13).
Patterns are anchored on digit boundaries so ordinary amounts ('500', '1,50,000') don't match.
"""

import re
from enum import StrEnum

from codemix.domain.base import DomainModel


class PiiKind(StrEnum):
    PHONE = "phone"
    AADHAAR = "aadhaar"
    PAN = "pan"
    EMAIL = "email"


class PiiMatch(DomainModel):
    kind: PiiKind
    span: tuple[int, int]


_SEP = r"[ -]"
# Digit-run boundaries: not inside a longer number, incl. grouped ones like "1,50,000".
_START = r"(?<!\d)(?<!\d[,.])"
_END = r"(?!\d|[,.]\d)"
_PATTERNS: tuple[tuple[PiiKind, re.Pattern[str]], ...] = (
    (PiiKind.EMAIL, re.compile(r"\b[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")),
    (PiiKind.PAN, re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)),
    # 12 digits, contiguous or grouped 4-4-4 with one consistent separator.
    (PiiKind.AADHAAR, re.compile(rf"{_START}\d{{4}}({_SEP}?)\d{{4}}\1\d{{4}}{_END}")),
    # Mobile: optional +91 / 0091 / 0 prefix, 10 digits starting 6-9, grouped 10, 5-5 or 3-3-4.
    (
        PiiKind.PHONE,
        re.compile(
            rf"(?:(?<![\w+])(?:\+|00)91{_SEP}?|{_START}0?)"
            rf"[6-9](?:\d{{9}}|\d{{4}}{_SEP}\d{{5}}|\d{{2}}{_SEP}\d{{3}}{_SEP}\d{{4}}){_END}"
        ),
    ),
)
_PLACEHOLDER = {kind: f"<{kind.value}>" for kind in PiiKind}


def find_pii(text: str) -> list[PiiMatch]:
    """Non-overlapping PII matches, left to right; on overlap the longer match wins."""
    found = [
        (m.start(), m.end(), kind) for kind, pattern in _PATTERNS for m in pattern.finditer(text)
    ]
    found.sort(key=lambda f: (f[0], f[0] - f[1]))
    out: list[PiiMatch] = []
    end = -1
    for start, stop, kind in found:
        if start >= end:
            out.append(PiiMatch(kind=kind, span=(start, stop)))
            end = stop
    return out


def redact_pii(text: str) -> str:
    """Replace each match with a typed placeholder such as '<phone>'."""
    for m in reversed(find_pii(text)):
        start, stop = m.span
        text = text[:start] + _PLACEHOLDER[m.kind] + text[stop:]
    return text
