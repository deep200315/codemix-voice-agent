"""Helpers shared by the Whisper backends."""

import math
from collections.abc import Iterable

from codemix.components.asr.loop_guard import guard_loops
from codemix.domain.enums import Lang

_LANG_TAGS = {"hi": (Lang.HI_EN,), "te": (Lang.TE_EN,), "ta": (Lang.TA_EN,)}


def confidence_from_logprobs(segments: Iterable[tuple[float, float]]) -> float:
    """exp(duration-weighted mean avg_logprob) over (avg_logprob, duration_s) pairs."""
    pairs = [(lp, max(d, 1e-3)) for lp, d in segments]
    if not pairs:
        return 0.0
    total = sum(d for _, d in pairs)
    return min(1.0, max(0.0, math.exp(sum(lp * d for lp, d in pairs) / total)))


def lang_tags_for(code: str | None) -> tuple[Lang, ...]:
    return _LANG_TAGS.get(code or "", ())


def finish_text(text: str, audio_s: float, *, loop_guard: bool) -> str:
    """A backend's final transcript: loop-guarded when its config sets `loop_guard`."""
    return guard_loops(text, audio_s) if loop_guard else text
