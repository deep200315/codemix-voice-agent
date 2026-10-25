"""OpenTelemetry setup, and replay of a finished turn's `Trace` as one OTel trace (plan.md §8.1).

The pipeline's `Tracer` times stages with perf_counter and keeps only durations, so a turn is
exported after the fact: a `call_turn` root spanning the turn and one child per stage, laid
back to back in pipeline order and ending at `end_ns` (default: now).
"""

import importlib
import logging
import time
from collections.abc import Mapping

from opentelemetry import trace as otel
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from codemix.config.settings import AppSettings
from codemix.domain.trace import AttrValue, Trace
from codemix.ops.telemetry.exporters import FallbackSpanExporter, JsonlSpanExporter

SERVICE_NAME = "codemix-voice-agent"
ROOT_SPAN = "call_turn"
OTLP_MODULE = "opentelemetry.exporter.otlp.proto.http.trace_exporter"

logger = logging.getLogger(__name__)


def _otlp_exporter(endpoint: str) -> SpanExporter | None:
    """OTLP/HTTP exporter from the optional [ops] extra, or None when it isn't installed."""
    try:
        module = importlib.import_module(OTLP_MODULE)
    except ImportError:
        logger.warning(
            "CODEMIX_OTEL_ENDPOINT is set but opentelemetry-exporter-otlp is not installed; "
            "writing traces to the local JSONL file only"
        )
        return None
    exporter: SpanExporter = module.OTLPSpanExporter(endpoint=endpoint)
    return exporter


def setup_tracing(
    settings: AppSettings,
    *,
    exporter: SpanExporter | None = None,
    service_name: str = SERVICE_NAME,
    set_global: bool = False,
) -> TracerProvider:
    """`exporter` if given (tests), else OTLP with a JSONL fallback, else JSONL alone."""
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        local = JsonlSpanExporter(settings.trace_jsonl)
        remote = _otlp_exporter(settings.otel_endpoint) if settings.otel_endpoint else None
        if remote is None:
            provider.add_span_processor(SimpleSpanProcessor(local))
        else:
            provider.add_span_processor(BatchSpanProcessor(FallbackSpanExporter(remote, local)))
    if set_global:
        otel.set_tracer_provider(provider)
    return provider


def scalar_attributes(attributes: Mapping[str, object]) -> dict[str, AttrValue]:
    """Keep plain scalars only, so arrays and raw bytes (audio) never end up in a span."""
    return {k: v for k, v in attributes.items() if isinstance(v, str | bool | int | float)}


def export_trace(
    trace: Trace,
    *,
    tracer: otel.Tracer,
    attributes: Mapping[str, object] | None = None,
    end_ns: int | None = None,
) -> None:
    """Emit `trace` as a `call_turn` root (carrying `attributes`) with one child per stage."""
    end = time.time_ns() if end_ns is None else end_ns
    start = end - round(trace.total_ms * 1e6)
    root_attrs = {
        **scalar_attributes(attributes or {}),
        "codemix.trace_id": trace.trace_id,
        "latency_ms": trace.total_ms,
    }
    root = tracer.start_span(ROOT_SPAN, start_time=start, attributes=root_attrs)
    context = otel.set_span_in_context(root)
    elapsed_ms = 0.0
    for span in trace.spans:
        t0 = start + round(elapsed_ms * 1e6)
        elapsed_ms += span.ms
        child_attrs = {
            **scalar_attributes(span.attributes),
            "stage": str(span.stage),
            "model_version": span.model_version or "unversioned",
            "cold": span.cold,
            "latency_ms": span.ms,
        }
        child = tracer.start_span(
            str(span.stage), context=context, start_time=t0, attributes=child_attrs
        )
        child.end(end_time=start + round(elapsed_ms * 1e6))
    root.end(end_time=end)
