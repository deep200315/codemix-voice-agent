"""Small-vs-large reply pairs for router labels and their blind judging (Task 13, plan.md §6.2).

A `RouterPair` is one held-out turn answered by both models with the same prompt and context.
Judges see it as a `JudgeJob` whose replies are A and B in random order (which slot holds the
small model is kept in a separate key file) and answer with one `JudgeScore` per job.
"""

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from codemix.domain.base import DomainModel
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import TurnFeatures

Side = Literal["small", "large"]
Slot = Literal["A", "B"]
SIDES: tuple[Side, ...] = ("small", "large")
_ID_DOC = "<dialogue_id>#<history length>"


class SideReply(DomainModel):
    """One model's reply to one turn; streamed to the progress log as soon as it is decoded."""

    id: str = Field(description=_ID_DOC)
    side: Side
    reply: AgentReply
    schema_ok: bool
    parse_error: str | None = None
    context: tuple[Chunk, ...] = Field(default=(), description="Exactly what the model was shown")
    ms: float = Field(default=0.0, ge=0.0)


class PairRunMeta(DomainModel):
    """Identifies a (resumable) pair run; written next to its progress log."""

    small: str = Field(description="Small model (+ adapter)")
    large: str = Field(description="Large model (+ adapter)")
    rows_path: str
    retriever: str
    k: int = Field(ge=1)
    total: int = Field(ge=0)
    started_at: datetime

    def same_run(self, other: "PairRunMeta") -> bool:
        """Same models, rows and retrieval; `total` may differ (a --limit run, then all rows)."""
        keys = ("small", "large", "rows_path", "retriever", "k")
        return all(getattr(self, k) == getattr(other, k) for k in keys)


class RouterPair(DomainModel):
    """One held-out turn, its router features, and both models' replies on the same context."""

    id: str = Field(description=_ID_DOC)
    call_id: str = Field(description="The dialogue id; turns of one call share it")
    lang: Lang
    situation: str
    features: TurnFeatures
    history: tuple[Turn, ...]
    context_ids: tuple[str, ...] = ()
    context_texts: tuple[str, ...] = Field(default=(), description="Chunk texts, shortened")
    small: AgentReply
    large: AgentReply
    small_schema_ok: bool
    large_schema_ok: bool
    small_ms: float = Field(ge=0.0)
    large_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _context_aligned(self) -> "RouterPair":
        if len(self.context_ids) != len(self.context_texts):
            raise ValueError("context_ids and context_texts must have the same length")
        return self


class JobChunk(DomainModel):
    """A policy chunk as the judges see it."""

    id: str
    text: str


class JudgeJob(DomainModel):
    """One blind comparison: the call so far, the policy context, and two candidate replies."""

    job_id: str
    history: tuple[Turn, ...]
    context: tuple[JobChunk, ...] = ()
    a: AgentReply
    b: AgentReply


class JudgeScore(DomainModel):
    """A judge's 1-5 score for each reply of one job (one JSONL line per job)."""

    job_id: str
    score_a: float = Field(ge=1.0, le=5.0)
    score_b: float = Field(ge=1.0, le=5.0)
    notes: str | None = None
