"""WebSocket events streamed by apps/server (plan.md §5; protocol in apps/server/PROTOCOL.md)."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from codemix.domain.base import DomainModel
from codemix.domain.reply import AgentReply
from codemix.domain.trace import Trace
from codemix.domain.transcript import Transcript


class TranscriptEvent(DomainModel):
    type: Literal["transcript"] = "transcript"
    transcript: Transcript | None = Field(description="None when VAD found no speech")


class ReplyEvent(DomainModel):
    type: Literal["reply"] = "reply"
    reply: AgentReply


class LatencyEvent(DomainModel):
    type: Literal["latency"] = "latency"
    trace: Trace


class ErrorEvent(DomainModel):
    type: Literal["error"] = "error"
    message: str
    code: str | None = Field(default=None, description="Machine-readable reason, e.g. no_audio")


class AudioStartEvent(DomainModel):
    """Binary frames that follow, up to `AudioEndEvent`, are reply audio in this format."""

    type: Literal["audio_start"] = "audio_start"
    sample_rate: int = Field(gt=0)
    encoding: Literal["pcm16"] = "pcm16"
    channels: Literal[1] = 1


class AudioEndEvent(DomainModel):
    type: Literal["audio_end"] = "audio_end"
    n_samples: int = Field(ge=0)
    n_frames: int = Field(ge=0)


ServerEvent = Annotated[
    TranscriptEvent | ReplyEvent | LatencyEvent | ErrorEvent | AudioStartEvent | AudioEndEvent,
    Field(discriminator="type"),
]
_adapter: TypeAdapter[ServerEvent] = TypeAdapter(ServerEvent)


def parse_event(raw: str | bytes) -> ServerEvent:
    return _adapter.validate_json(raw)


# --- client -> server control messages (audio itself travels as binary frames) ---------


class StartMessage(DomainModel):
    """Starts a new call; reusing a `session_id` resumes that dialogue."""

    type: Literal["start"] = "start"
    session_id: str | None = Field(default=None, min_length=1)
    config: str | None = Field(default=None, description="A name listed by GET /v1/configs")


class EndOfUtteranceMessage(DomainModel):
    type: Literal["end_of_utterance"] = "end_of_utterance"


class TextMessage(DomainModel):
    """A typed caller turn: the pipeline runs without VAD and ASR, same events back."""

    type: Literal["text"] = "text"
    text: str = Field(min_length=1, description="What the caller said; blank is a bad_message")


ClientMessage = Annotated[
    StartMessage | EndOfUtteranceMessage | TextMessage, Field(discriminator="type")
]
_client_adapter: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)


def parse_client_message(raw: str | bytes) -> ClientMessage:
    return _client_adapter.validate_json(raw)
