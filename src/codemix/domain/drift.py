"""Drift reference windows, per-feature statistics and alerts (Task 17, plan.md §8.5)."""

from datetime import datetime
from typing import Literal

from pydantic import Field, computed_field, model_validator

from codemix.domain.base import DomainModel

FeatureKind = Literal["scalar", "categorical"]
Statistic = Literal["psi", "mmd"]
DriftLevel = Literal["warn", "alert"]


class FeatureReference(DomainModel):
    """Reference distribution of one feature.

    Scalars: `edges` are inner quantile cut points, giving len(edges) + 1 bins.
    Categoricals: one bin per category plus a trailing bin for values the reference never saw.
    """

    name: str
    kind: FeatureKind
    edges: tuple[float, ...] = ()
    categories: tuple[str, ...] = ()
    proportions: tuple[float, ...]
    n: int = Field(ge=1)

    @model_validator(mode="after")
    def _bins_match(self) -> "FeatureReference":
        cuts = self.edges if self.kind == "scalar" else self.categories
        if len(self.proportions) != len(cuts) + 1:
            raise ValueError(
                f"{self.name}: {len(self.proportions)} proportions for {len(cuts)} cuts"
            )
        return self


class ReferenceWindow(DomainModel):
    created_at: datetime
    source: str = ""
    n_turns: int = Field(ge=0)
    features: dict[str, FeatureReference] = Field(default_factory=dict)
    embedder: str | None = None
    embeddings: tuple[tuple[float, ...], ...] = ()


class FeatureDrift(DomainModel):
    feature: str
    statistic: Statistic
    value: float  # PSI, or MMD² for embeddings
    p_value: float | None = None
    n_reference: int
    n_window: int


class DriftAlert(DomainModel):
    feature: str
    statistic: Statistic
    level: DriftLevel
    value: float
    threshold: float
    p_value: float | None = None
    message: str


class DriftReport(DomainModel):
    created_at: datetime
    reference: str = ""
    window: str = ""
    n_turns: int = Field(ge=0)
    stats: tuple[FeatureDrift, ...] = ()
    alerts: tuple[DriftAlert, ...] = ()
    skipped: dict[str, str] = Field(default_factory=dict, description="feature -> reason")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def alerting(self) -> bool:
        return any(a.level == "alert" for a in self.alerts)
