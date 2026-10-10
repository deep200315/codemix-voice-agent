"""Pure latency statistics over traces, split cold vs warm (Task 9, Review Focus #5)."""

import math
from collections.abc import Iterable, Sequence

from codemix.domain.enums import StageName
from codemix.domain.latency_eval import LatencyStats
from codemix.domain.trace import Trace


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default), `q` in [0, 100]."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def stats(values: Sequence[float]) -> LatencyStats | None:
    if not values:
        return None
    return LatencyStats(
        n=len(values),
        p50_ms=percentile(values, 50),
        p95_ms=percentile(values, 95),
        mean_ms=sum(values) / len(values),
        max_ms=max(values),
    )


def split_stage_ms(traces: Iterable[Trace], stage: StageName) -> tuple[list[float], list[float]]:
    """(cold, warm) span durations of one stage across traces."""
    cold: list[float] = []
    warm: list[float] = []
    for trace in traces:
        for span in trace.spans:
            if span.stage is stage:
                (cold if span.cold else warm).append(span.ms)
    return cold, warm


def split_total_ms(traces: Iterable[Trace]) -> tuple[list[float], list[float]]:
    """(cold, warm) end-to-end totals; a trace is cold if any of its spans is."""
    cold: list[float] = []
    warm: list[float] = []
    for trace in traces:
        (cold if any(s.cold for s in trace.spans) else warm).append(trace.total_ms)
    return cold, warm


def stages_seen(traces: Iterable[Trace]) -> list[StageName]:
    """Stages in pipeline order (StageName declaration order)."""
    seen = {s.stage for t in traces for s in t.spans}
    return [s for s in StageName if s in seen]
