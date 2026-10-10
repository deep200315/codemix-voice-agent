"""Rule-based caller-turn signals: intent, sentiment, anger (Task 8, reused by Task 13).

Lexicon phrases are matched as whole-token runs over `normalize(text, for_scoring=True)`, so
Devanagari, Telugu and romanized spellings ('बकवास', 'bakwaas', 'bakwas') share one key.
"""

from functools import cache

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.services.dialogue.lexicon import (
    ANGER_PHRASES,
    INTENT_PHRASES,
    POSITIVE_PHRASES,
    Intent,
)
from codemix.text.normalize import normalize


class TurnSignals(DomainModel):
    intent: Intent = Intent.OTHER
    sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    angry: bool = False


_SEVERE = frozenset({Intent.ABUSE, Intent.LEGAL_THREAT, Intent.SELF_HARM})


def _key(phrase: str) -> str:
    return f" {normalize(phrase, for_scoring=True)} "


@cache
def _keys(phrases: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_key(p) for p in phrases)


def _count(text_key: str, phrases: tuple[str, ...]) -> int:
    return sum(k in text_key for k in _keys(phrases))


def detect_signals(text: str) -> TurnSignals:
    """Intent, sentiment in [-1, 1] and an anger flag for one caller utterance."""
    text_key = _key(text)
    intent = next((i for i, phrases in INTENT_PHRASES if _count(text_key, phrases)), Intent.OTHER)
    anger = _count(text_key, ANGER_PHRASES)
    negative = 0.5 * anger + (0.5 if intent in _SEVERE else 0.0)
    negative += 0.3 if intent is Intent.DISPUTE else 0.0
    positive = 0.3 * _count(text_key, POSITIVE_PHRASES)
    positive += 0.3 if intent is Intent.PAYMENT_PROMISE else 0.0
    sentiment = max(-1.0, min(1.0, positive - negative))
    return TurnSignals(
        intent=intent, sentiment=sentiment, angry=anger > 0 or intent is Intent.ABUSE
    )


__all__ = ["Intent", "TurnSignals", "detect_signals"]
