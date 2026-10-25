"""One logged pipeline turn, read by drift checks, the review queue and shadow replay."""

from datetime import UTC, datetime

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Lang, Route, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript


class TurnFlags(DomainModel):
    low_confidence: bool = False
    guard_triggered: bool = False
    handoff: bool = False


class TrafficRecord(DomainModel):
    """Audio is never inlined: `audio_ref` points at the stored caller clip, if one was kept."""

    session_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    config_name: str
    config_version: str = ""  # short hash of the per-stage model versions
    trace_id: str = ""
    lang: Lang | None = None
    transcript: Transcript | None = None  # None when VAD found no speech
    reply: AgentReply
    stage_ms: dict[StageName, float] = Field(default_factory=dict)
    cold: bool = False  # some stage paid first-call costs (Review Focus #5)
    route: Route | None = None
    flags: TurnFlags = TurnFlags()
    audio_ref: str | None = Field(default=None, max_length=1024)

    @property
    def latency_ms(self) -> float:
        return sum(self.stage_ms.values())
