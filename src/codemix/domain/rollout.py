"""Shadow replays and canary rollbacks (Task 18, plan.md §8.4)."""

from datetime import datetime

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.reply import AgentReply


class ShadowTurn(DomainModel):
    session_id: str
    ts: datetime
    caller_text: str
    logged: AgentReply
    candidate: AgentReply | None = None  # None when the candidate raised
    scores: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class ShadowReport(DomainModel):
    candidate: str
    baseline: str  # config name(s) that served the logged turns
    created_at: datetime
    turns: tuple[ShadowTurn, ...] = ()
    skipped: int = Field(default=0, ge=0, description="logged turns with no caller text")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errors(self) -> int:
        return sum(t.error is not None for t in self.turns)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mean_scores(self) -> dict[str, float]:
        scored = [t.scores for t in self.turns if t.error is None]
        keys = sorted({k for s in scored for k in s})
        return {k: sum(s.get(k, 0.0) for s in scored) / len(scored) for k in keys}


class CanaryRollback(DomainModel):
    ts: datetime
    reason: str
    previous_ratio: float = Field(ge=0.0, le=1.0)
