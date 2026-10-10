"""WebSocket events streamed by apps/server (plan.md §5)."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from codemix.domain.base import DomainModel
from codemix.domain.reply import AgentReply
from codemix.domain.trace import Trace
from codemix.domain.transcript import Transcript


class TranscriptEvent(DomainModel):
    type: Literal["transcript"] = "transcript"
    transcript: Transcript


class ReplyEvent(DomainModel):
    type: Literal["reply"] = "reply"
    reply: AgentReply


class LatencyEvent(DomainModel):
    type: Literal["latency"] = "latency"
    trace: Trace


class ErrorEvent(DomainModel):
    type: Literal["error"] = "error"
    message: str


ServerEvent = Annotated[
    TranscriptEvent | ReplyEvent | LatencyEvent | ErrorEvent, Field(discriminator="type")
]
_adapter: TypeAdapter[ServerEvent] = TypeAdapter(ServerEvent)


def parse_event(raw: str | bytes) -> ServerEvent:
    return _adapter.validate_json(raw)
