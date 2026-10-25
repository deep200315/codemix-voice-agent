from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from codemix.domain.enums import Action, Emotion, Lang, Route, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.traffic import TrafficRecord, TurnFlags
from codemix.domain.transcript import Transcript

T0 = datetime(2026, 10, 20, 9, 0, tzinfo=UTC)

MakeRecord = Callable[..., TrafficRecord]


@pytest.fixture
def make_record() -> MakeRecord:
    """A logged turn; every field has a plain default and can be overridden by keyword."""
    counter = iter(range(10**6))

    def make(
        text: str | None = "kal tak payment kar dunga",
        *,
        session_id: str = "call-1",
        confidence: float = 0.9,
        lang: Lang | None = Lang.HI_EN,
        reply: str = "Theek hai, kal tak ka note kar liya.",
        action: Action = Action.CONTINUE,
        emotion: Emotion = Emotion.NEUTRAL,
        route: Route | None = Route.SMALL,
        latency_ms: float = 900.0,
        cold: bool = False,
        config_name: str = "baseline",
        audio_ref: str | None = None,
        **flags: bool,
    ) -> TrafficRecord:
        i = next(counter)
        transcript = (
            None if text is None else Transcript(text=text, confidence=confidence, audio_ms=1500)
        )
        return TrafficRecord(
            session_id=session_id,
            ts=T0 + timedelta(seconds=i),
            config_name=config_name,
            trace_id=f"trace-{i}",
            lang=lang,
            transcript=transcript,
            reply=AgentReply(text=reply, action=action, emotion=emotion),
            stage_ms={StageName.ASR: latency_ms / 3, StageName.LLM: 2 * latency_ms / 3},
            cold=cold,
            route=route,
            flags=TurnFlags(**flags),
            audio_ref=audio_ref,
        )

    return make
