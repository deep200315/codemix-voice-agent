"""Routing eval: the quality-vs-cost frontier of the four router kinds (Task 13, Review Focus #6).

Every labelled turn carries the judge's score for both models' replies, so a router's quality
is the mean score of the model it picked, and its cost is how often it picked LARGE. Turns a
safety rule sends to HUMAN or CLARIFY are the same for every kind and are counted, not scored.
The target (plan.md §6.2) is >= 95% of always-large quality at <= 30% of the large calls.
"""

import random
from collections.abc import Sequence
from datetime import UTC, datetime

from codemix.config.routing import RouterConfig, RouterKind
from codemix.config.scenario import EscalationRules
from codemix.domain.enums import Route
from codemix.domain.routing_eval import PolicyResult, RouterLabel, RoutingReport
from codemix.services.routing.learned import LearnedRouter
from codemix.services.routing.turn_router import TurnRouter

POLICIES: tuple[RouterKind, ...] = ("always_small", "always_large", "rules", "learned")
DEFAULT_LARGE_COST = 5.0  # one large call costs this many small calls


def holdout_split(
    rows: Sequence[RouterLabel], *, test_frac: float = 0.3, seed: int = 0
) -> tuple[list[RouterLabel], list[RouterLabel]]:
    """(train, test) split by call, so turns of one call never land on both sides."""
    groups = sorted({r.call_id or r.id for r in rows})
    random.Random(seed).shuffle(groups)
    n_test = max(1, round(test_frac * len(groups))) if groups else 0
    test_groups = set(groups[:n_test])
    train = [r for r in rows if (r.call_id or r.id) not in test_groups]
    test = [r for r in rows if (r.call_id or r.id) in test_groups]
    return train, test


def score_policy(
    rows: Sequence[RouterLabel],
    cfg: RouterConfig,
    policy: RouterKind,
    *,
    learned: LearnedRouter | None = None,
    escalation: EscalationRules | None = None,
    large_cost: float = DEFAULT_LARGE_COST,
) -> PolicyResult:
    """Route every row with one router kind; the large budget runs per `call_id`."""
    router = TurnRouter(
        cfg.model_copy(update={"kind": policy}),
        escalation=escalation,
        learned=learned if policy == "learned" else None,
    )
    scores: list[float] = []
    counts = dict.fromkeys(Route, 0)
    for row in rows:
        embedding = row.embedding if policy == "learned" else ()
        route = router.route(row.features, call_id=row.call_id or "eval", embedding=embedding).route
        counts[route] += 1
        if route is Route.SMALL:
            scores.append(row.small_score)
        elif route is Route.LARGE:
            scores.append(row.large_score)
    n_llm, n_large = len(scores), counts[Route.LARGE]
    cost = (n_llm - n_large) + n_large * large_cost
    return PolicyResult(
        policy=policy,
        n_turns=len(rows),
        n_llm_turns=n_llm,
        n_large=n_large,
        n_human=counts[Route.HUMAN],
        n_clarify=counts[Route.CLARIFY],
        large_ratio=n_large / n_llm if n_llm else 0.0,
        quality=sum(scores) / n_llm if n_llm else 0.0,
        relative_cost=cost / (n_llm * large_cost) if n_llm else 0.0,
    )


def _frontier(points: Sequence[PolicyResult]) -> set[str]:
    """Policies no other policy beats on both cost (large share) and quality."""

    def dominates(a: PolicyResult, b: PolicyResult) -> bool:
        better = a.large_ratio < b.large_ratio or a.quality > b.quality
        return a.large_ratio <= b.large_ratio and a.quality >= b.quality and better

    return {p.policy for p in points if not any(dominates(q, p) for q in points)}


def evaluate_routing(
    rows: Sequence[RouterLabel],
    cfg: RouterConfig,
    *,
    labels: str,
    learned: LearnedRouter | None = None,
    escalation: EscalationRules | None = None,
    delta: float = 0.0,
    large_cost: float = DEFAULT_LARGE_COST,
    split: str = "all rows",
) -> RoutingReport:
    """Score every policy (`learned` only when a router is given) on the same rows."""
    policies = [p for p in POLICIES if p != "learned" or learned is not None]
    raw = [
        score_policy(rows, cfg, p, learned=learned, escalation=escalation, large_cost=large_cost)
        for p in policies
    ]
    report = RoutingReport(
        labels=labels,
        created_at=datetime.now(UTC),
        split=split,
        n_rows=len(rows),
        delta=delta,
        max_large_ratio=cfg.max_large_ratio,
        large_cost=large_cost,
    )
    ceiling = next(p.quality for p in raw if p.policy == "always_large")
    frontier = _frontier(raw)
    results = []
    for p in raw:
        vs_large = p.quality / ceiling if ceiling > 0 else None
        meets = (
            vs_large is not None
            and vs_large >= report.target_quality
            and p.large_ratio <= report.target_large_ratio
        )
        update = {"quality_vs_large": vs_large, "on_frontier": p.policy in frontier}
        results.append(p.model_copy(update={**update, "meets_target": meets}))
    return report.model_copy(update={"policies": tuple(results)})


def to_markdown(report: RoutingReport) -> str:
    lines = [
        f"## Routing: quality vs cost ({report.split}, {report.n_rows} turns)",
        "",
        f"Labels `{report.labels}`; LARGE label when it wins by > {report.delta:g}; "
        f"max_large_ratio {report.max_large_ratio:g}; a large call costs "
        f"{report.large_cost:g}x a small one. Target: >= {report.target_quality:.0%} of "
        f"always-large quality at <= {report.target_large_ratio:.0%} large calls.",
        "",
        "| router | quality | vs always-large | large calls | relative cost "
        "| human | clarify | frontier | target |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for p in report.policies:
        vs = f"{p.quality_vs_large:.1%}" if p.quality_vs_large is not None else "n/a"
        lines.append(
            f"| {p.policy} | {p.quality:.3f} | {vs} | {p.large_ratio:.1%} "
            f"| {p.relative_cost:.2f} | {p.n_human} | {p.n_clarify} "
            f"| {'yes' if p.on_frontier else ''} | {'met' if p.meets_target else ''} |"
        )
    return "\n".join(lines) + "\n"
