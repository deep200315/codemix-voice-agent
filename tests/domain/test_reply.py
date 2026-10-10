import pytest
from pydantic import ValidationError

from codemix.domain.enums import Action, Emotion
from codemix.domain.reply import AgentReply

RAW = '{"text":"Ji, samajh gaya","emotion":"empathetic","action":"continue","citations":[]}'


def test_from_json_round_trips() -> None:
    reply = AgentReply.from_json(RAW)
    assert reply.emotion is Emotion.EMPATHETIC
    assert reply.action is Action.CONTINUE
    assert AgentReply.from_json(reply.to_json()) == reply


def test_rejects_unknown_emotion() -> None:
    with pytest.raises(ValidationError):
        AgentReply.from_json(RAW.replace("empathetic", "sarcastic"))


def test_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        AgentReply.from_json(RAW.replace('"citations":[]', '"citations":[],"mood":"x"'))


def test_is_frozen() -> None:
    reply = AgentReply.from_json(RAW)
    with pytest.raises(ValidationError):
        reply.text = "changed"  # type: ignore[misc]


def test_defaults_are_safe() -> None:
    reply = AgentReply(text="ok")
    assert (reply.emotion, reply.action, reply.citations) == (Emotion.NEUTRAL, Action.CONTINUE, ())


def test_json_schema_lists_emotions() -> None:
    schema = AgentReply.model_json_schema()
    emotions = schema["$defs"]["Emotion"]["enum"]
    assert set(emotions) == {e.value for e in Emotion}
