import pytest
from pydantic import ValidationError

from codemix.domain.enums import Emotion
from codemix.domain.events import (
    AudioEndEvent,
    AudioStartEvent,
    EndOfUtteranceMessage,
    ErrorEvent,
    ReplyEvent,
    StartMessage,
    TranscriptEvent,
    parse_client_message,
    parse_event,
)
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript


def test_parse_event_dispatches_on_type() -> None:
    reply_evt = ReplyEvent(reply=AgentReply(text="ji", emotion=Emotion.CHEERFUL))
    assert parse_event(reply_evt.model_dump_json()) == reply_evt

    t_evt = TranscriptEvent(transcript=Transcript(text="kal", confidence=0.9, audio_ms=500))
    assert isinstance(parse_event(t_evt.model_dump_json()), TranscriptEvent)


def test_audio_events_and_null_transcript_round_trip() -> None:
    for evt in (
        AudioStartEvent(sample_rate=24_000),
        AudioEndEvent(n_samples=48_000, n_frames=8),
        TranscriptEvent(transcript=None),
    ):
        assert parse_event(evt.model_dump_json()) == evt
    with pytest.raises(ValidationError):
        AudioStartEvent(sample_rate=0)


def test_error_event_code_is_optional() -> None:
    assert parse_event('{"type": "error", "message": "boom"}') == ErrorEvent(message="boom")
    assert ErrorEvent(message="x", code="no_audio").code == "no_audio"


def test_parse_client_message_dispatches_and_rejects_unknown_types() -> None:
    assert parse_client_message('{"type": "end_of_utterance"}') == EndOfUtteranceMessage()
    start = parse_client_message('{"type": "start", "session_id": "c1", "config": "stub"}')
    assert start == StartMessage(session_id="c1", config="stub")
    with pytest.raises(ValidationError):
        parse_client_message('{"type": "hangup"}')
    with pytest.raises(ValidationError):
        parse_client_message('{"type": "start", "extra": 1}')
