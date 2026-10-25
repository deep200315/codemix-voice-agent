import itertools
import json
import logging
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from codemix.config.settings import AppSettings
from codemix.domain.enums import StageName
from codemix.domain.trace import Trace
from codemix.ops.telemetry.metrics import TelemetryMetrics
from codemix.ops.telemetry.observer import TelemetryObserver
from codemix.ops.telemetry.tracing import OTLP_MODULE, export_trace, setup_tracing
from codemix.services.pipeline.pipeline import Pipeline

Split = Callable[[tuple[ReadableSpan, ...]], tuple[ReadableSpan, list[ReadableSpan]]]
# LID runs after ASR: it reads the transcript (Task 13), not raw-audio language logits.
PIPELINE_ORDER = ["vad", "asr", "lid", "rag", "route", "llm", "guard", "tts"]
SR = 16_000


def _is_subsequence(names: list[str], order: list[str]) -> bool:
    it = iter(order)
    return all(n in it for n in names)


def test_stub_pipeline_exports_one_trace_in_pipeline_order(
    stub_pipeline: Pipeline,
    tracer: Tracer,
    metrics: TelemetryMetrics,
    span_exporter: InMemorySpanExporter,
    split_spans: Split,
) -> None:
    stub_pipeline.observers = (TelemetryObserver(tracer, metrics),)
    result = stub_pipeline.run(np.zeros(2 * SR, dtype=np.float32), SR, session_id="call-1")

    spans = span_exporter.get_finished_spans()
    assert len({s.context.trace_id for s in spans if s.context}) == 1
    root, kids = split_spans(spans)
    names = [k.name for k in kids]
    assert root.name == "call_turn"
    assert names == [str(s.stage) for s in result.trace.spans]
    assert {"vad", "asr", "rag", "llm", "tts"} <= set(names)
    assert _is_subsequence(names, PIPELINE_ORDER)
    versions = stub_pipeline.tracer.versions
    for kid in kids:
        assert kid.attributes is not None
        expected = versions.get(StageName(kid.name)) or "unversioned"
        assert kid.attributes["model_version"] == expected
    stub_versioned = {k.name for k in kids if (k.attributes or {})["model_version"] == "stub"}
    assert {"vad", "asr", "rag", "llm", "tts"} <= stub_versioned


def test_full_trace_replays_eight_stages_in_exact_order(
    full_trace: Trace, tracer: Tracer, span_exporter: InMemorySpanExporter, split_spans: Split
) -> None:
    end_ns = 1_700_000_000_000_000_000
    export_trace(full_trace, tracer=tracer, attributes={"session.id": "s-1"}, end_ns=end_ns)

    root, kids = split_spans(span_exporter.get_finished_spans())
    assert [k.name for k in kids] == PIPELINE_ORDER
    assert root.attributes is not None
    assert root.attributes["session.id"] == "s-1"
    assert root.attributes["codemix.trace_id"] == "t-full"
    assert root.end_time == end_ns == kids[-1].end_time
    assert root.start_time == kids[0].start_time
    for prev, nxt in itertools.pairwise(kids):
        assert prev.end_time == nxt.start_time
    for kid, span in zip(kids, full_trace.spans, strict=True):
        assert kid.attributes is not None
        assert (kid.end_time or 0) - (kid.start_time or 0) == pytest.approx(span.ms * 1e6, abs=2)
        assert kid.attributes["model_version"] == span.model_version
        assert kid.attributes["cold"] is span.cold
        assert kid.attributes["stage"] == str(span.stage)
    by_name = {k.name: dict(k.attributes or {}) for k in kids}
    assert (by_name["route"]["route"], by_name["route"]["reason"]) == ("large", "dispute")
    assert by_name["rag"]["chunk_ids"] == "policy-1,policy-7"
    assert (by_name["llm"]["emotion"], by_name["llm"]["action"]) == ("empathetic", "continue")


def test_audio_is_only_ever_a_reference(
    full_trace: Trace, tracer: Tracer, span_exporter: InMemorySpanExporter, split_spans: Split
) -> None:
    attrs = {"audio": np.zeros(16), "audio.pcm": b"\x00\x01", "audio.ref": "file:///a.wav"}
    export_trace(full_trace, tracer=tracer, attributes=attrs)
    root, _ = split_spans(span_exporter.get_finished_spans())
    assert root.attributes is not None
    assert root.attributes["audio.ref"] == "file:///a.wav"
    assert "audio" not in root.attributes and "audio.pcm" not in root.attributes


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_without_endpoint_traces_go_to_local_jsonl(tmp_path: Path, full_trace: Trace) -> None:
    out = tmp_path / "traces" / "t.jsonl"
    provider = setup_tracing(AppSettings(trace_jsonl=out, otel_endpoint=None))
    export_trace(full_trace, tracer=provider.get_tracer("t"))
    provider.force_flush()

    rows = _jsonl(out)
    assert len(rows) == 9 and len({r["trace_id"] for r in rows}) == 1
    root = next(r for r in rows if r["parent_id"] is None)
    assert root["name"] == "call_turn" and root["service"] == "codemix-voice-agent"
    assert all(r["parent_id"] == root["span_id"] for r in rows if r is not root)


def test_missing_otlp_package_falls_back_to_jsonl(
    tmp_path: Path,
    full_trace: Trace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setitem(sys.modules, OTLP_MODULE, None)  # makes the import fail
    out = tmp_path / "t.jsonl"
    with caplog.at_level(logging.WARNING):
        provider = setup_tracing(AppSettings(trace_jsonl=out, otel_endpoint="http://lf/v1/traces"))
    export_trace(full_trace, tracer=provider.get_tracer("t"))
    provider.force_flush()
    assert len(_jsonl(out)) == 9
    assert "opentelemetry-exporter-otlp" in caplog.text


class _FakeOTLP:
    instances: ClassVar[list["_FakeOTLP"]] = []

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self.result = SpanExportResult.SUCCESS
        self.exported = 0
        _FakeOTLP.instances.append(self)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.exported += len(spans)
        return self.result

    def shutdown(self) -> None: ...

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


@pytest.mark.parametrize("up", [True, False])
def test_otlp_endpoint_used_and_jsonl_catches_failures(
    tmp_path: Path, full_trace: Trace, monkeypatch: pytest.MonkeyPatch, up: bool
) -> None:
    fake = types.ModuleType(OTLP_MODULE)
    fake.OTLPSpanExporter = _FakeOTLP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, OTLP_MODULE, fake)
    _FakeOTLP.instances.clear()
    out = tmp_path / "t.jsonl"
    endpoint = "http://localhost:3000/api/public/otel/v1/traces"
    provider = setup_tracing(AppSettings(trace_jsonl=out, otel_endpoint=endpoint))
    (otlp,) = _FakeOTLP.instances
    otlp.result = SpanExportResult.SUCCESS if up else SpanExportResult.FAILURE

    export_trace(full_trace, tracer=provider.get_tracer("t"))
    provider.force_flush()
    assert otlp.endpoint == endpoint and otlp.exported == 9
    assert out.exists() is not up
    if not up:
        assert len(_jsonl(out)) == 9
