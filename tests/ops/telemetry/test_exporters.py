import json
from collections.abc import Sequence
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from codemix.ops.telemetry.exporters import FallbackSpanExporter, JsonlSpanExporter


class _Down(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        raise ConnectionError("collector down")


def _emit(exporter: SpanExporter, n: int = 2) -> None:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("outer"):
        for i in range(n - 1):
            with tracer.start_as_current_span(f"inner-{i}") as span:
                span.set_attribute("chunk_ids", "a,b")


def test_jsonl_exporter_appends_one_line_per_span(tmp_path: Path) -> None:
    out = tmp_path / "deep" / "traces.jsonl"
    _emit(JsonlSpanExporter(out))
    _emit(JsonlSpanExporter(out))
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["name"] for r in rows] == ["inner-0", "outer", "inner-0", "outer"]
    assert rows[0]["attributes"] == {"chunk_ids": "a,b"}
    assert rows[0]["parent_id"] == rows[1]["span_id"] and rows[1]["parent_id"] is None
    assert rows[0]["duration_ms"] >= 0 and rows[0]["status"] == "UNSET"


def test_fallback_only_used_when_primary_fails(tmp_path: Path) -> None:
    up, local = InMemorySpanExporter(), tmp_path / "local.jsonl"
    _emit(FallbackSpanExporter(up, JsonlSpanExporter(local)))
    assert len(up.get_finished_spans()) == 2 and not local.exists()

    _emit(FallbackSpanExporter(_Down(), JsonlSpanExporter(local)))
    assert len(local.read_text(encoding="utf-8").splitlines()) == 2
