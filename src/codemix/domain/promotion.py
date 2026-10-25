"""Promotion gate results: candidate vs baseline, metric by metric (plan.md §8.3)."""

from typing import Literal

from pydantic import Field

from codemix.domain.base import DomainModel

Direction = Literal["higher", "lower"]
MetricStatus = Literal[
    "improved",  # better than the baseline
    "unchanged",
    "within_tolerance",  # worse, but by no more than the tolerance
    "regressed",  # worse by more than the tolerance
    "missing",  # in the baseline, not in the candidate
    "new",  # in the candidate only
    "unchecked",  # no tolerance rule, so no direction to judge by
]


class MetricDelta(DomainModel):
    baseline: float | None
    candidate: float | None
    delta: float | None = Field(description="candidate - baseline")
    direction: Direction | None = None
    tolerance: float | None = None
    status: MetricStatus
    blocking: bool = False


class PromotionDecision(DomainModel):
    promote: bool
    deltas: dict[str, MetricDelta]
    reasons: tuple[str, ...] = Field(description="Why it was blocked, or a one-line all-clear")
