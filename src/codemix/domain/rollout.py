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


class ShadowQuality(DomainModel):
    """Label-free reply quality of one side of a shadow replay, over the same turns."""

    n: int = Field(ge=0, description="turns compared (the candidate answered)")
    language_match: float = Field(ge=0.0, le=1.0, description="reply Indic share within 0.3")
    english_to_mixed: float = Field(ge=0.0, le=1.0, description="pure English to a mixed caller")
    n_mixed: int = Field(ge=0, description="code-mixed caller turns")
    policy_violations: float = Field(ge=0.0, le=1.0)
    escalations: float = Field(ge=0.0, le=1.0, description="share of escalate_human replies")
    cites_kb: float = Field(ge=0.0, le=1.0, description="share of replies citing a KB chunk")
    schema_leaks: float = Field(ge=0.0, le=1.0, description="schema syntax in the spoken text")
    mean_words: float = Field(ge=0.0)


class ShadowSummary(DomainModel):
    """The committable part of a shadow replay: aggregates only, no caller text."""

    candidate: str
    baseline: str
    created_at: datetime
    turns: int = Field(ge=0)
    skipped: int = Field(ge=0)
    errors: int = Field(ge=0)
    agreement: dict[str, float]
    logged: ShadowQuality
    shadow: ShadowQuality


class CanaryRollback(DomainModel):
    ts: datetime
    reason: str
    previous_ratio: float = Field(ge=0.0, le=1.0)
