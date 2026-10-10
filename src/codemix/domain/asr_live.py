"""Live view of a running ASR eval, served to the dashboard (apps/dashboard)."""

from datetime import datetime

from codemix.domain.asr_eval import AsrRunMeta, AsrSliceMetrics, AsrUtterance
from codemix.domain.base import DomainModel


class HistoryPoint(DomainModel):
    done: int
    wer: float
    wer_scoring: float


class AsrLiveSummary(DomainModel):
    meta: AsrRunMeta
    updated_at: datetime
    last_result_at: datetime | None
    done: int
    total: int
    elapsed_s: float
    rate_per_min: float | None
    eta_s: float | None
    rtf: float | None
    overall: AsrSliceMetrics | None
    slices: dict[str, AsrSliceMetrics]
    history: tuple[HistoryPoint, ...]
    recent: tuple[AsrUtterance, ...]
    worst: tuple[AsrUtterance, ...]

    @property
    def finished(self) -> bool:
        return self.done >= self.total
