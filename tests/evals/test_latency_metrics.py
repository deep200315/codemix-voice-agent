import numpy as np
import pytest

from codemix.domain.enums import StageName
from codemix.domain.trace import StageSpan, Trace
from codemix.evals.metrics.latency import (
    percentile,
    split_stage_ms,
    split_total_ms,
    stages_seen,
    stats,
)


def _trace(i: int, asr_ms: float, tts_ms: float, cold: bool) -> Trace:
    return Trace(
        trace_id=str(i),
        spans=(
            StageSpan(stage=StageName.TTS, ms=tts_ms, cold=cold),
            StageSpan(stage=StageName.ASR, ms=asr_ms, cold=cold),
        ),
    )


@pytest.mark.parametrize("q", [0, 50, 95, 100])
def test_percentile_matches_numpy(q: float) -> None:
    xs = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0]
    assert percentile(xs, q) == pytest.approx(float(np.percentile(xs, q)))


def test_percentile_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_cold_and_warm_are_split() -> None:
    traces = [_trace(0, 900.0, 400.0, cold=True)] + [
        _trace(i, 100.0 + i, 50.0, cold=False) for i in range(1, 11)
    ]
    cold, warm = split_stage_ms(traces, StageName.ASR)
    assert cold == [900.0] and len(warm) == 10
    s = stats(warm)
    assert s is not None and s.n == 10 and s.p50_ms == pytest.approx(105.5)
    assert s.max_ms == 110.0
    cold_t, warm_t = split_total_ms(traces)
    assert cold_t == [1300.0] and len(warm_t) == 10
    assert stats([]) is None
    assert stages_seen(traces) == [StageName.ASR, StageName.TTS]
