import pytest
from pydantic import ValidationError

from codemix.domain.enums import Route, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.traffic import TrafficRecord, TurnFlags
from codemix.domain.transcript import Transcript


def _record(**update: object) -> TrafficRecord:
    data: dict[str, object] = {
        "session_id": "s1",
        "config_name": "baseline",
        "transcript": Transcript(text="kal dunga", confidence=0.4, audio_ms=900),
        "reply": AgentReply(text="Theek hai."),
        "stage_ms": {StageName.ASR: 200.0, StageName.LLM: 500.0},
        "route": Route.SMALL,
        "flags": TurnFlags(low_confidence=True),
        "audio_ref": "data/audio/s1/0.wav",
    }
    return TrafficRecord.model_validate({**data, **update})


def test_round_trip_and_latency() -> None:
    rec = _record()
    again = TrafficRecord.model_validate_json(rec.model_dump_json())
    assert again == rec
    assert again.latency_ms == 700.0
    assert again.stage_ms[StageName.ASR] == 200.0


def test_audio_is_a_reference_not_a_payload() -> None:
    with pytest.raises(ValidationError):
        _record(audio_ref="data:audio/wav;base64," + "A" * 5000)


def test_no_speech_turn_has_no_transcript() -> None:
    rec = _record(transcript=None, route=Route.CLARIFY)
    assert rec.transcript is None and rec.route is Route.CLARIFY
