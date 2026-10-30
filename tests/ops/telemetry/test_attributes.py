from collections.abc import Callable

from codemix.domain.enums import Action, Route, StageName
from codemix.domain.trace import AttrValue, StageSpan, Trace
from codemix.ops.telemetry.attributes import (
    guard_triggered,
    lang_of,
    route_of,
    schema_failures,
    span_cost,
)
from codemix.services.pipeline.pipeline import PipelineResult

MakeResult = Callable[..., PipelineResult]


def _trace(*spans: tuple[StageName, dict[str, AttrValue]]) -> Trace:
    return Trace(
        trace_id="t", spans=tuple(StageSpan(stage=s, ms=1.0, attributes=a) for s, a in spans)
    )


def test_route_span_wins_and_last_decision_counts(make_result: MakeResult) -> None:
    cascade = _trace(
        (StageName.ROUTE, {"route": "small"}),
        (StageName.LLM, {"schema_valid": False}),
        (StageName.ROUTE, {"route": "large"}),
        (StageName.LLM, {"schema_valid": True}),
    )
    result = make_result(cascade)
    assert route_of(result) is Route.LARGE
    assert schema_failures(cascade) == 1


def test_route_inferred_before_the_turn_router_exists(make_result: MakeResult) -> None:
    llm_turn = _trace((StageName.VAD, {}), (StageName.LLM, {}), (StageName.TTS, {}))
    handoff = _trace((StageName.VAD, {}), (StageName.TTS, {}))
    assert route_of(make_result(llm_turn)) is Route.SMALL
    assert route_of(make_result(handoff, action=Action.ESCALATE_HUMAN)) is Route.HUMAN
    assert route_of(make_result(handoff)) is Route.CLARIFY
    bogus = _trace((StageName.ROUTE, {"route": "medium"}), (StageName.LLM, {}))
    assert route_of(make_result(bogus)) is Route.SMALL


def test_guard_lang_and_cost(make_result: MakeResult) -> None:
    trace = _trace(
        (StageName.LID, {"lang": "hi-en"}),
        (StageName.LLM, {"cost_inr": 0.25}),
        (StageName.GUARD, {"violations": 0}),
        (StageName.LLM, {"cost_inr": 0.5}),
    )
    assert not guard_triggered(trace)
    assert guard_triggered(_trace((StageName.GUARD, {"violations": 2})))  # older traces
    # The responder records the count and the kinds separately.
    live = {"n_violations": 1, "violations": "degenerate"}
    assert guard_triggered(_trace((StageName.GUARD, live)))
    assert not guard_triggered(_trace((StageName.GUARD, {"n_violations": 0, "violations": ""})))
    assert span_cost(trace) == 0.75
    assert lang_of(make_result(trace)) == "hi-en"
    assert lang_of(make_result(_trace())) == "te-en"  # falls back to the transcript tags
