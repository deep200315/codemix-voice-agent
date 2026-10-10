from codemix.domain.enums import StageName
from codemix.domain.trace import StageSpan, Trace


def test_total_ms_sums_spans() -> None:
    trace = Trace(
        trace_id="t1",
        spans=(
            StageSpan(stage=StageName.ASR, ms=250.0),
            StageSpan(stage=StageName.LLM, ms=600.5),
        ),
    )
    assert trace.total_ms == 850.5
    assert trace.span(StageName.LLM) is not None
    assert trace.span(StageName.TTS) is None
