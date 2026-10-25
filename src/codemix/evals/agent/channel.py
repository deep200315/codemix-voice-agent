"""How a caller line reaches the agent: as text, or through TTS + phone line + ASR."""

import re
from typing import Protocol, runtime_checkable

from codemix.domain.evals import EvalCase, EvalMode
from codemix.domain.transcript import Transcript

SILENCE = "[silence]"
NOISE = "[noise]"
_MARKERS = re.compile(r"\[\s*(silence|noise)\s*\]", re.IGNORECASE)


def strip_markers(text: str) -> str:
    return " ".join(_MARKERS.sub(" ", text).split())


def has_marker(text: str, marker: str) -> bool:
    return marker.strip("[]") in {m.lower() for m in _MARKERS.findall(text)}


@runtime_checkable
class Channel(Protocol):
    mode: EvalMode

    def transmit(self, text: str, *, case: EvalCase, turn: int) -> Transcript: ...


class TextChannel:
    """Text mode: the agent reads exactly what the caller said (markers dropped)."""

    mode: EvalMode = "text"

    def transmit(self, text: str, *, case: EvalCase, turn: int) -> Transcript:
        return Transcript(text=strip_markers(text), confidence=1.0, audio_ms=0)
