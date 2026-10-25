import urllib.request
from collections.abc import Callable

import pytest

from codemix.domain.enums import Action
from codemix.domain.trace import Trace
from codemix.ops.telemetry.metrics import STAGE_BUDGET_MS, TelemetryMetrics, start_metrics_server
from codemix.services.pipeline.pipeline import PipelineResult

MakeResult = Callable[..., PipelineResult]


def _value(m: TelemetryMetrics, name: str, **labels: str) -> float | None:
    return m.registry.get_sample_value(name, labels)


def test_record_result_counts_every_signal(
    metrics: TelemetryMetrics, make_result: MakeResult, full_trace: Trace
) -> None:
    metrics.record_result(make_result(action=Action.ESCALATE_HUMAN), cost_inr=0.4, new_call=True)
    metrics.record_result(make_result(), cost_inr=0.1)

    for span in full_trace.spans:
        assert _value(metrics, "stage_latency_ms_count", stage=str(span.stage)) == 2
        assert _value(metrics, "stage_latency_ms_sum", stage=str(span.stage)) == 2 * span.ms
    assert _value(metrics, "stage_latency_ms_bucket", stage="llm", le="600.0") == 0
    assert _value(metrics, "stage_latency_ms_bucket", stage="llm", le="800.0") == 2
    assert _value(metrics, "route_total", route="large") == 2
    assert _value(metrics, "route_total", route="small") is None
    assert _value(metrics, "schema_fail_total") == 2
    assert _value(metrics, "guard_trigger_total") == 2
    assert _value(metrics, "escalation_total") == 1
    assert _value(metrics, "asr_confidence_count") == 2
    assert _value(metrics, "asr_confidence_sum") == pytest.approx(1.64)
    assert _value(metrics, "language_mix_total", lang="te-en") == 2
    assert _value(metrics, "call_cost_inr_total") == pytest.approx(0.5)
    assert _value(metrics, "calls_total") == 1
    assert _value(metrics, "turns_total") == 2


def test_budget_gauge_mirrors_the_latency_table(metrics: TelemetryMetrics) -> None:
    assert STAGE_BUDGET_MS["llm"] == 600 and STAGE_BUDGET_MS["rag"] == 30
    for stage, ms in STAGE_BUDGET_MS.items():
        assert _value(metrics, "stage_latency_budget_ms", stage=stage) == ms
    assert sum(STAGE_BUDGET_MS.values()) <= 1500


def test_quiet_turn_counts_nothing_extra(
    metrics: TelemetryMetrics, make_result: MakeResult
) -> None:
    metrics.record_result(make_result(Trace(trace_id="t", spans=())))
    assert _value(metrics, "schema_fail_total") == 0
    assert _value(metrics, "guard_trigger_total") == 0
    assert _value(metrics, "escalation_total") == 0
    assert _value(metrics, "call_cost_inr_total") == 0
    assert _value(metrics, "calls_total") == 0


def test_each_instance_has_its_own_registry(make_result: MakeResult) -> None:
    a, b = TelemetryMetrics(), TelemetryMetrics()
    a.record_result(make_result())
    assert _value(a, "turns_total") == 1 and _value(b, "turns_total") == 0


def test_metrics_server_exposes_the_registry(
    metrics: TelemetryMetrics, make_result: MakeResult
) -> None:
    metrics.record_result(make_result())
    server = start_metrics_server(0, metrics=metrics)
    try:
        port = server.server_address[1]
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
    finally:
        server.shutdown()
        server.server_close()
    assert 'stage_latency_ms_bucket{le="300.0",stage="vad"} 1.0' in body
    assert 'route_total{route="large"} 1.0' in body
