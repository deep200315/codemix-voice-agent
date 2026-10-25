"""Router training labels and the quality-vs-cost routing report (Task 13, plan.md §6.2)."""

from datetime import datetime

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.routing import TurnFeatures


class RouterLabel(DomainModel):
    """One JSONL line: a turn answered by both the small and the large model, judge-scored."""

    id: str = ""
    call_id: str = Field(default="", description="Turns of one call share an id (group split)")
    features: TurnFeatures
    small_score: float
    large_score: float
    embedding: tuple[float, ...] = ()

    def prefers_large(self, delta: float) -> bool:
        """The training label: the large model wins by more than `delta`."""
        return self.large_score - self.small_score > delta


class PolicyResult(DomainModel):
    """One point on the quality-vs-cost frontier."""

    policy: str
    n_turns: int = Field(ge=0)
    n_llm_turns: int = Field(ge=0, description="Turns answered by a model (not HUMAN/CLARIFY)")
    n_large: int = Field(ge=0)
    n_human: int = Field(ge=0)
    n_clarify: int = Field(ge=0)
    large_ratio: float = Field(ge=0.0, le=1.0, description="Large calls / model-answered turns")
    quality: float = Field(description="Mean judge score of the chosen model's replies")
    quality_vs_large: float | None = Field(default=None, description="quality / always-large")
    relative_cost: float = Field(ge=0.0, description="Model cost relative to always-large")
    on_frontier: bool = False
    meets_target: bool = False


class RoutingReport(DomainModel):
    labels: str
    created_at: datetime
    split: str = Field(description="Which rows were scored, e.g. a held-out share")
    n_rows: int = Field(ge=0)
    delta: float
    max_large_ratio: float
    large_cost: float = Field(gt=0.0, description="Cost of one large call; a small call is 1")
    target_quality: float = 0.95
    target_large_ratio: float = 0.30
    policies: tuple[PolicyResult, ...] = ()

    def policy(self, name: str) -> PolicyResult | None:
        return next((p for p in self.policies if p.policy == name), None)


class RouterTrainSummary(DomainModel):
    n_rows: int = Field(ge=0)
    n_large: int = Field(ge=0, description="Rows labelled LARGE (large wins by more than delta)")
    delta: float
    threshold: float
    embed_dim: int = Field(ge=0)
    train_accuracy: float = Field(ge=0.0, le=1.0)
    model_path: str = ""
