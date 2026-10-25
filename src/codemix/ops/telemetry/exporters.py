"""Span exporters: a local JSONL file, and a primary exporter that falls back to it."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

logger = logging.getLogger(__name__)


def _row(span: ReadableSpan) -> dict[str, object]:
    ctx, parent = span.context, span.parent
    start, end = span.start_time or 0, span.end_time or 0
    return {
        "trace_id": f"{ctx.trace_id:032x}" if ctx else None,
        "span_id": f"{ctx.span_id:016x}" if ctx else None,
        "parent_id": f"{parent.span_id:016x}" if parent else None,
        "name": span.name,
        "start_ns": start,
        "end_ns": end,
        "duration_ms": (end - start) / 1e6,
        "status": span.status.status_code.name,
        "service": span.resource.attributes.get("service.name"),
        "attributes": dict(span.attributes or {}),
    }


class JsonlSpanExporter(SpanExporter):
    """Appends one JSON line per finished span; works with no collector running."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = "".join(json.dumps(_row(s), ensure_ascii=False, default=str) + "\n" for s in spans)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(lines)
        except OSError:
            logger.exception("could not write traces to %s", self.path)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS


class FallbackSpanExporter(SpanExporter):
    """Tries `primary` (OTLP → Langfuse); spans it can't deliver go to `fallback`."""

    def __init__(self, primary: SpanExporter, fallback: SpanExporter) -> None:
        self.primary = primary
        self.fallback = fallback
        self._warned = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = self.primary.export(spans)
        except Exception:
            result = SpanExportResult.FAILURE
        if result is SpanExportResult.SUCCESS:
            return result
        if not self._warned:
            logger.warning("trace collector unreachable; writing spans to the local fallback")
            self._warned = True
        return self.fallback.export(spans)

    def shutdown(self) -> None:
        self.primary.shutdown()
        self.fallback.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self.primary.force_flush(timeout_millis) and self.fallback.force_flush(
            timeout_millis
        )
