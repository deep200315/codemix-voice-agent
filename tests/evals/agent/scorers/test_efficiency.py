from collections.abc import Callable
from typing import Any

from codemix.evals.agent.scorers.efficiency import score_efficiency

Make = Callable[..., Any]


def test_turns_large_share_and_cost(make_case: Make, make_conversation: Make) -> None:
    conv = make_conversation("a", "b", "c", "d", routes=["small", "large", "large", "human"])
    result = score_efficiency(make_case(), conv, route_costs={"small": 0.1, "large": 1.0})
    assert result.passed and result.score == 1.0
    assert result.metrics == {
        "turns": 4.0,
        "large_share": 0.5,
        "cost_inr": 2.1,
        "latency_ms": 100.0,
    }


def test_unresolved_and_over_budget_fail(make_case: Make, make_conversation: Make) -> None:
    conv = make_conversation("a", "b", routes=["large", "large"], ended_by="max_turns")
    result = score_efficiency(make_case(expect={"max_turns": 2}), conv, cost_budget=0.5)
    assert result.failures == (
        "not resolved within 2 turns",
        "cost 1.00 INR over budget 0.50",
    )
