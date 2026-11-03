"""Span-attribute conventions that metrics read off a finished turn's `Trace`.

Stages record these with `span.set(key, value)`; services can't import ops, so they use the
literal strings. Until the turn router (Task 13) emits route spans, the route is inferred.
"""

from codemix.domain.enums import Action, Route, StageName
from codemix.domain.trace import AttrValue, Trace
from codemix.services.pipeline.pipeline import PipelineResult

ROUTE = "route"  # route span: the Route value decided for this turn
SCHEMA_VALID = "schema_valid"  # llm span: False when the reply failed schema validation
# llm span: why generation stopped, "stop" (natural end) or "length" (hit max_new_tokens,
# a truncated reply); unset when the backend cannot tell (transformers Qwen, plain fakes)
FINISH_REASON = "finish_reason"
N_VIOLATIONS = "n_violations"  # guard span: number of policy violations found
VIOLATIONS = "violations"  # guard span: their kinds, comma-joined (older traces: the count)
LANG = "lang"  # lid span: Lang of the turn
COST_INR = "cost_inr"  # any span: money that stage spent
CHUNK_IDS = "chunk_ids"  # rag span: comma-joined retrieved chunk ids


def _values(trace: Trace, stage: StageName, key: str) -> list[AttrValue]:
    return [s.attributes[key] for s in trace.spans if s.stage is stage and key in s.attributes]


def route_of(result: PipelineResult) -> Route:
    """The last route decision on the trace, else what the turn evidently did."""
    for value in reversed(_values(result.trace, StageName.ROUTE, ROUTE)):
        try:
            return Route(str(value))
        except ValueError:
            continue
    if result.trace.span(StageName.LLM) is not None:
        return Route.SMALL
    if result.reply.action is Action.ESCALATE_HUMAN:
        return Route.HUMAN
    return Route.CLARIFY


def schema_failures(trace: Trace) -> int:
    return sum(v is False for v in _values(trace, StageName.LLM, SCHEMA_VALID))


def _positive(values: list[AttrValue]) -> bool:
    return any(isinstance(v, int | float) and not isinstance(v, bool) and v > 0 for v in values)


def guard_triggered(trace: Trace) -> bool:
    counts = _values(trace, StageName.GUARD, N_VIOLATIONS)
    return _positive(counts) if counts else _positive(_values(trace, StageName.GUARD, VIOLATIONS))


def span_cost(trace: Trace) -> float:
    """Sum of every numeric `cost_inr` attribute on the trace."""
    costs = (s.attributes.get(COST_INR) for s in trace.spans)
    return float(sum(c for c in costs if isinstance(c, int | float) and not isinstance(c, bool)))


def lang_of(result: PipelineResult) -> str:
    """Language ID's verdict, else the transcript's first tag, else 'unknown'."""
    langs = _values(result.trace, StageName.LID, LANG)
    if langs:
        return str(langs[-1])
    if result.transcript is not None and result.transcript.lang_tags:
        return str(result.transcript.lang_tags[0])
    return "unknown"
