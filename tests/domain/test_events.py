from codemix.domain.enums import Emotion
from codemix.domain.events import ReplyEvent, TranscriptEvent, parse_event
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript


def test_parse_event_dispatches_on_type() -> None:
    reply_evt = ReplyEvent(reply=AgentReply(text="ji", emotion=Emotion.CHEERFUL))
    assert parse_event(reply_evt.model_dump_json()) == reply_evt

    t_evt = TranscriptEvent(transcript=Transcript(text="kal", confidence=0.9, audio_ms=500))
    assert isinstance(parse_event(t_evt.model_dump_json()), TranscriptEvent)
