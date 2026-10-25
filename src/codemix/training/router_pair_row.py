"""One held-out row: a model's reply to it, its router features, and the assembled pair."""

import time
from collections.abc import Callable, Sequence

from codemix.components.llm.status import reply_with_status
from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Speaker
from codemix.domain.retrieval import Chunk
from codemix.domain.router_pairs import RouterPair, Side, SideReply
from codemix.domain.routing import TurnFeatures
from codemix.domain.synth import SynthRow
from codemix.domain.transcript import Transcript
from codemix.interfaces.llm import LLM
from codemix.services.dialogue.escalation import next_angry_streak
from codemix.services.dialogue.signals import detect_signals
from codemix.services.routing.features import extract_features

Clock = Callable[[], float]
CONTEXT_CHARS = 600  # each chunk's text in a pair is cut to at most this length


def pair_id(row: SynthRow) -> str:
    return f"{row.dialogue_id}#{len(row.history)}"


def turn_features(row: SynthRow, context: Sequence[Chunk], *, scenario: str) -> TurnFeatures:
    """Router features for the row's last caller turn, as a text-mode call would see it."""
    callers = [t.text for t in row.history if t.speaker is Speaker.USER]
    streak = 0
    for text in callers:
        streak = next_angry_streak(streak, detect_signals(text))
    last = callers[-1] if callers else ""
    state = SessionState(
        session_id=row.dialogue_id,
        scenario=scenario,
        lang=row.persona.lang,
        turns=row.history,
        angry_streak=streak,
    )
    transcript = Transcript(text=last, confidence=1.0, audio_ms=0)
    return extract_features(transcript, detect_signals(last), state, context)


def answer_row(
    llm: LLM,
    side: Side,
    row: SynthRow,
    context: tuple[Chunk, ...],
    *,
    clock: Clock = time.perf_counter,
) -> SideReply:
    t0 = clock()
    result = reply_with_status(llm, row.history, context)
    ms = 1000 * (clock() - t0)
    return SideReply(
        id=pair_id(row),
        side=side,
        reply=result.reply,
        schema_ok=result.ok,
        parse_error=result.error,
        context=context,
        ms=max(0.0, ms),
    )


def _short(text: str) -> str:
    return text if len(text) <= CONTEXT_CHARS else text[: CONTEXT_CHARS - 1].rstrip() + "…"


def to_pair(row: SynthRow, small: SideReply, large: SideReply, *, scenario: str) -> RouterPair:
    if small.context != large.context:
        raise ValueError(f"{small.id}: the logged small and large replies saw different context")
    context = small.context
    return RouterPair(
        id=small.id,
        call_id=row.dialogue_id,
        lang=row.persona.lang,
        situation=row.situation,
        features=turn_features(row, context, scenario=scenario),
        history=row.history,
        context_ids=tuple(c.id for c in context),
        context_texts=tuple(_short(c.text) for c in context),
        small=small.reply,
        large=large.reply,
        small_schema_ok=small.schema_ok,
        large_schema_ok=large.schema_ok,
        small_ms=small.ms,
        large_ms=large.ms,
    )
