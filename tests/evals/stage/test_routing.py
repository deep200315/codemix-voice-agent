import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pytest

from codemix.config.routing import RouterConfig
from codemix.domain.routing import TurnFeatures
from codemix.domain.routing_eval import RouterLabel, RoutingReport
from codemix.evals.stage.routing import evaluate_routing, holdout_split, to_markdown
from codemix.evals.stage.routing_chart import to_svg
from codemix.services.routing.learned import FEATURE_NAMES, LearnedRouter

DISPUTE = FEATURE_NAMES.index("dispute_flag")


def _row(i: int, small: float, large: float, **features: Any) -> RouterLabel:
    base: dict[str, Any] = {
        "intent": "other",
        "asr_confidence": 0.95,
        "turn_index": i,
        "utterance_length": 6,
    }
    return RouterLabel(
        id=f"t{i}",
        features=TurnFeatures(**{**base, **features}),
        small_score=small,
        large_score=large,
    )


# 8 answerable turns (2 disputes the small model fumbles), 1 low-confidence, 1 abusive.
ROWS = [
    _row(0, 4, 4),
    _row(1, 4, 4.2),
    _row(2, 2, 4, intent="dispute", dispute_flag=True),
    _row(3, 4, 4),
    _row(4, 1, 5, asr_confidence=0.3),
    _row(5, 1, 5, intent="abuse"),
    _row(6, 2, 4, intent="dispute", dispute_flag=True),
    _row(7, 4, 4),
    _row(8, 4, 4),
    _row(9, 4, 4),
]


class DisputeModel:
    """P(LARGE) = 1 for disputes (or, inverted, for everything else)."""

    def __init__(self, inverted: bool = False) -> None:
        self.inverted = inverted

    def predict_proba(self, x: Any) -> Any:
        p = np.asarray(x)[:, DISPUTE]
        p = 1.0 - p if self.inverted else p
        return np.stack([1.0 - p, p], axis=1)


def _report(ratio: float = 1.0, inverted: bool = False) -> RoutingReport:
    return evaluate_routing(
        ROWS,
        RouterConfig(kind="rules", max_large_ratio=ratio),
        labels="labels.jsonl",
        learned=LearnedRouter(DisputeModel(inverted)),
        delta=0.5,
    )


def test_frontier_numbers_are_exact() -> None:
    report = _report()
    small, large = report.policy("always_small"), report.policy("always_large")
    rules, learned = report.policy("rules"), report.policy("learned")
    assert small and large and rules and learned
    for p in (small, large, rules, learned):
        assert (p.n_turns, p.n_llm_turns, p.n_human, p.n_clarify) == (10, 8, 1, 1)
    assert small.quality == pytest.approx(3.5) and small.large_ratio == 0.0
    assert large.quality == pytest.approx(4.025) and large.relative_cost == pytest.approx(1.0)
    assert rules.quality == pytest.approx(4.0) and rules.large_ratio == pytest.approx(0.25)
    assert rules.relative_cost == pytest.approx((6 + 2 * 5) / 40)
    assert rules.quality_vs_large == pytest.approx(4.0 / 4.025)
    assert rules.meets_target and learned.meets_target and not large.meets_target
    assert all(p.on_frontier for p in report.policies)


def test_dominated_router_is_off_the_frontier() -> None:
    report = _report(inverted=True)
    learned = report.policy("learned")
    assert learned is not None
    assert learned.large_ratio == pytest.approx(0.75) and not learned.on_frontier
    assert not learned.meets_target


def test_large_budget_is_enforced_in_the_eval() -> None:
    rules = _report(ratio=0.1).policy("rules")
    assert rules is not None
    assert rules.n_large == 1 and rules.quality == pytest.approx(3.75)


def test_learned_policy_needs_a_router() -> None:
    report = evaluate_routing(ROWS, RouterConfig(), labels="x")
    assert [p.policy for p in report.policies] == ["always_small", "always_large", "rules"]


def test_holdout_split_keeps_calls_together() -> None:
    rows = [r.model_copy(update={"call_id": f"c{i // 3}"}) for i, r in enumerate(ROWS * 3)]
    train, test = holdout_split(rows, test_frac=0.3, seed=1)
    assert len(train) + len(test) == len(rows) and test
    assert not {r.call_id for r in train} & {r.call_id for r in test}
    assert holdout_split(rows, seed=1) == holdout_split(rows, seed=1)


def test_markdown_and_svg() -> None:
    report = _report()
    md = to_markdown(report)
    assert md.count("\n| ") == 5  # header + 4 routers
    assert "| rules | 4.000 | 99.4% | 25.0% |" in md

    svg = ET.fromstring(to_svg(report))
    ns = "{http://www.w3.org/2000/svg}"
    circles = svg.findall(f"{ns}circle")
    assert len(circles) == 4
    titles = [c.find(f"{ns}title") for c in circles]
    assert all(t is not None and t.text and "large calls" in t.text for t in titles)
    assert svg.find(f"{ns}polyline") is not None
    assert RoutingReport.model_validate_json(report.model_dump_json()) == report
