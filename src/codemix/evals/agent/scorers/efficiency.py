"""Efficiency: turns to resolution, share of turns on the LARGE route, cost per call (§7.3)."""

from collections.abc import Mapping

from codemix.domain.agent_eval import Conversation, ScoreResult
from codemix.domain.enums import Route
from codemix.domain.evals import EvalCase

# Illustrative per-turn cost in INR by route; pass real prices via `route_costs`.
DEFAULT_ROUTE_COSTS_INR: Mapping[str, float] = {
    Route.SMALL.value: 0.05,
    Route.LARGE.value: 0.5,
    Route.CLARIFY.value: 0.0,
    Route.HUMAN.value: 0.0,
}


def score_efficiency(
    case: EvalCase,
    conversation: Conversation,
    *,
    route_costs: Mapping[str, float] = DEFAULT_ROUTE_COSTS_INR,
    cost_budget: float | None = None,
) -> ScoreResult:
    """Score 1.0 when a call that must resolve did so in `max_turns` (and `cost_budget`)."""
    turns = conversation.n_turns
    routes = [ex.route for ex in conversation.exchanges]
    cost = sum(route_costs.get(r, 0.0) for r in routes if r is not None)
    failures: list[str] = []
    if case.expect.must_resolve and not conversation.resolved:
        failures.append(f"not resolved within {case.expect.max_turns} turns")
    if cost_budget is not None and cost > cost_budget:
        failures.append(f"cost {cost:.2f} INR over budget {cost_budget:.2f}")
    return ScoreResult(
        name="efficiency",
        passed=not failures,
        score=0.0 if failures else 1.0,
        metrics={
            "turns": float(turns),
            "large_share": routes.count(Route.LARGE.value) / turns if turns else 0.0,
            "cost_inr": cost,
            "latency_ms": (
                sum(ex.latency_ms for ex in conversation.exchanges) / turns if turns else 0.0
            ),
        },
        failures=tuple(failures),
    )
