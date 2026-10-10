from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Route, ViolationKind


class TurnFeatures(DomainModel):
    """Inputs to the turn router (plan.md §6.2)."""

    intent: str
    asr_confidence: float = Field(ge=0.0, le=1.0)
    retrieval_top_score: float | None = None
    caller_sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    turn_index: int = Field(ge=0)
    dispute_flag: bool = False
    utterance_length: int = Field(ge=0)
    small_model_logprob: float | None = None


class RouteDecision(DomainModel):
    route: Route
    reason: str
    features: TurnFeatures | None = None


class Violation(DomainModel):
    kind: ViolationKind
    message: str
    evidence: str = ""
