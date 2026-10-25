"""Human review queue items and relabelled-data manifests (Task 17, plan.md §8.5)."""

from datetime import datetime
from typing import Literal

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.dialogue import Turn
from codemix.domain.reply import AgentReply

ReviewReason = Literal["low_confidence", "guard_triggered", "handoff", "failed_eval", "drift"]


class ReviewItem(DomainModel):
    """One unit of annotation work. Annotators fill in the `corrected_*` fields."""

    id: str
    reasons: tuple[ReviewReason, ...]
    config_name: str
    session_id: str | None = None
    ts: datetime | None = None
    history: tuple[Turn, ...] = ()  # earlier turns of the same call, oldest first
    caller_text: str = ""
    asr_confidence: float | None = None
    reply: AgentReply | None = None
    audio_ref: str | None = None
    case_id: str | None = None  # failed agent-eval case
    failures: tuple[str, ...] = ()
    corrected_text: str | None = None
    corrected_reply: AgentReply | None = None

    @property
    def labelled(self) -> bool:
        return self.corrected_text is not None or self.corrected_reply is not None


class RelabelManifest(DomainModel):
    """`manifest_hash` covers the file hashes and the parent, never the timestamp."""

    created_at: datetime
    parent: str | None = None
    n_items: int = Field(ge=0)
    by_reason: dict[str, int] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict, description="file name -> sha256")
    manifest_hash: str
