import logging
from collections.abc import Callable

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from codemix.ops.telemetry.metrics import TelemetryMetrics
from codemix.ops.telemetry.observer import TelemetryObserver
from codemix.services.pipeline.observers import PipelineObserver
from codemix.services.pipeline.pipeline import PipelineResult

MakeResult = Callable[..., PipelineResult]


def _roots(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.parent is None]


def test_exports_call_attributes_without_pii_or_audio(
    tracer: Tracer,
    metrics: TelemetryMetrics,
    span_exporter: InMemorySpanExporter,
    make_result: MakeResult,
) -> None:
    observer = TelemetryObserver(tracer, metrics, audio_ref=lambda r, sid: f"s3://calls/{sid}.wav")
    assert isinstance(observer, PipelineObserver)
    observer.on_result(make_result(), session_id="call-9")

    (root,) = _roots(span_exporter)
    attrs = dict(root.attributes or {})
    assert attrs["session.id"] == "call-9"
    assert attrs["input.value"] == "naa number <phone> ki call cheyandi"
    assert "9876543210" not in str(attrs)
    assert attrs["reply.emotion"] == "empathetic" and attrs["reply.action"] == "continue"
    assert '"text":"Sare andi."' in str(attrs["output.value"])
    assert attrs["audio.ref"] == "s3://calls/call-9.wav"
    assert attrs["audio.duration_s"] == 0.1
    assert metrics.registry.get_sample_value("turns_total") == 1


def test_counts_calls_once_per_session_and_charges_span_cost(
    tracer: Tracer, metrics: TelemetryMetrics, make_result: MakeResult
) -> None:
    observer = TelemetryObserver(tracer, metrics, cost=lambda r: 0.25)
    for sid in ("a", "a", "b", "a"):
        observer.on_result(make_result(), session_id=sid)
    assert metrics.registry.get_sample_value("calls_total") == 2
    assert metrics.registry.get_sample_value("turns_total") == 4
    assert metrics.registry.get_sample_value("call_cost_inr_total") == 1.0


def test_tracing_or_metrics_can_be_left_out(
    tracer: Tracer,
    metrics: TelemetryMetrics,
    span_exporter: InMemorySpanExporter,
    make_result: MakeResult,
) -> None:
    TelemetryObserver(None, metrics).on_result(make_result(), session_id="x")
    assert span_exporter.get_finished_spans() == ()
    TelemetryObserver(tracer, None).on_result(make_result(), session_id="x")
    assert len(_roots(span_exporter)) == 1


def test_telemetry_failures_never_break_the_call(
    tracer: Tracer,
    metrics: TelemetryMetrics,
    make_result: MakeResult,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("registry gone")

    monkeypatch.setattr(metrics, "record_result", broken)
    with caplog.at_level(logging.ERROR):
        TelemetryObserver(tracer, metrics).on_result(make_result(), session_id="x")
    assert "registry gone" in caplog.text


def test_a_tracing_failure_still_records_metrics(
    tracer: Tracer,
    metrics: TelemetryMetrics,
    make_result: MakeResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise ConnectionError("collector gone")

    monkeypatch.setattr("codemix.ops.telemetry.observer.export_trace", broken)
    TelemetryObserver(tracer, metrics).on_result(make_result(), session_id="x")
    assert metrics.registry.get_sample_value("turns_total") == 1
