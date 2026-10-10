"""Latency eval results: per-stage p50/p95, cold and warm kept apart (Task 9)."""

from datetime import datetime

from pydantic import Field

from codemix.domain.base import DomainModel


class LatencyStats(DomainModel):
    n: int = Field(ge=1)
    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)
    mean_ms: float = Field(ge=0.0)
    max_ms: float = Field(ge=0.0)


class StageLatency(DomainModel):
    """One stage (or 'total'). `cold` is the first call per process; `warm` is the rest."""

    stage: str
    cold: LatencyStats | None = None
    warm: LatencyStats | None = None
    budget_ms: float | None = None
    model_version: str | None = None


class LatencyReport(DomainModel):
    config_name: str
    created_at: datetime
    n_runs: int = Field(ge=0)
    n_utterances: int = Field(ge=0)
    stages: tuple[StageLatency, ...] = ()
    total: StageLatency | None = None
