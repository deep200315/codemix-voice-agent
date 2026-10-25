import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer

from codemix.domain.enums import StageName
from codemix.ops.telemetry.decorators import traced_stage


def test_context_manager_yields_the_live_span(
    tracer: Tracer, span_exporter: InMemorySpanExporter
) -> None:
    with traced_stage(StageName.LID, tracer=tracer, attributes={"lang": "hi-en"}) as span:
        span.set_attribute("confidence", 0.9)
    (done,) = span_exporter.get_finished_spans()
    assert done.name == "lid"
    assert dict(done.attributes or {}) == {"stage": "lid", "lang": "hi-en", "confidence": 0.9}


def test_decorator_opens_one_span_per_call_and_nests(
    tracer: Tracer, span_exporter: InMemorySpanExporter
) -> None:
    @traced_stage("guard", tracer=tracer)
    def check(text: str) -> int:
        return len(text)

    with traced_stage("call", tracer=tracer):
        assert check("ab") == 2
        assert check("abc") == 3

    spans = span_exporter.get_finished_spans()
    outer = next(s for s in spans if s.name == "call")
    guards = [s for s in spans if s.name == "guard"]
    assert len(guards) == 2 and outer.context is not None
    assert all(g.parent is not None and g.parent.span_id == outer.context.span_id for g in guards)


def test_errors_mark_the_span_and_propagate(
    tracer: Tracer, span_exporter: InMemorySpanExporter
) -> None:
    @traced_stage("route", tracer=tracer)
    def boom() -> None:
        raise ValueError("bad features")

    with pytest.raises(ValueError, match="bad features"):
        boom()
    (done,) = span_exporter.get_finished_spans()
    assert done.status.status_code is StatusCode.ERROR
    assert [e.name for e in done.events] == ["exception"]


def test_without_a_tracer_uses_the_global_one() -> None:
    @traced_stage("adhoc")
    def work() -> str:
        return "ok"

    assert work() == "ok"
