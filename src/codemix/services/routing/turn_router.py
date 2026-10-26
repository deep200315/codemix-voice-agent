"""Turn router: SMALL | LARGE | HUMAN | CLARIFY for one caller turn (plan.md §6.2).

Safety rules run first for every router kind, so a low-confidence turn always clarifies and
an abusive one always goes to a human, whatever the model choice would have been. Then the
kind decides: `always_small` / `always_large` (the two baselines), `rules` (hand-written
difficulty rules), `learned` (logistic regression) or `small_guarded` (always SMALL, kept for
the safety rules and the guard when no large model is worth calling). For `rules` and `learned`,
`max_large_ratio` caps LARGE with a running count per call: after every turn,
large calls <= ceil(max_large_ratio * answered turns), so a call's first hard turn may go
LARGE and the share converges to the cap. A LARGE pick over budget is downgraded to SMALL.
Safety overrides (HUMAN / CLARIFY) are not answered turns and do not count.
"""

import math
from collections.abc import Sequence
from threading import Lock

from codemix.config.routing import RouterConfig
from codemix.config.scenario import EscalationRules
from codemix.domain.enums import Route
from codemix.domain.routing import RouteDecision, TurnFeatures
from codemix.services.routing.difficulty import hard_turn_reason
from codemix.services.routing.learned import LearnedRouter
from codemix.services.routing.rules import safety_override

_BUDGETED = frozenset({"rules", "learned"})  # the baselines are never capped


class LargeBudget:
    """Running count of LARGE vs all model-answered turns in one call."""

    def __init__(self, max_ratio: float) -> None:
        self.max_ratio = max_ratio
        self.large = 0
        self.total = 0

    def allows_large(self) -> bool:
        """True if one more LARGE turn keeps large <= ceil(max_ratio * total)."""
        return self.large + 1 <= math.ceil(self.max_ratio * (self.total + 1) - 1e-9)

    def record(self, route: Route) -> None:
        self.total += 1
        self.large += route is Route.LARGE

    @property
    def ratio(self) -> float:
        return self.large / self.total if self.total else 0.0


class TurnRouter:
    def __init__(
        self,
        cfg: RouterConfig,
        *,
        escalation: EscalationRules | None = None,
        learned: LearnedRouter | None = None,
    ) -> None:
        self.cfg = cfg
        self.escalation = escalation or EscalationRules()
        if cfg.kind == "learned" and learned is None:
            if cfg.model_path is None:
                raise ValueError(
                    "routing.kind='learned' needs a model: pass learned= or model_path"
                )
            learned = LearnedRouter.load(cfg.model_path)
        self.learned = learned
        self._budgets: dict[str, LargeBudget] = {}
        self._lock = Lock()

    def override(self, features: TurnFeatures) -> RouteDecision | None:
        """Only the safety rules: HUMAN / CLARIFY, or None. Needs no retrieval."""
        return safety_override(
            features, tau=self.cfg.asr_confidence_tau, escalation=self.escalation
        )

    def route(
        self, features: TurnFeatures, *, call_id: str = "", embedding: Sequence[float] = ()
    ) -> RouteDecision:
        """Rules first, then the kind's choice, then the per-call large budget."""
        early = self.override(features)
        if early is not None:
            return early
        route, reason = self._choose(features, embedding)
        with self._lock:
            budget = self._budgets.setdefault(call_id, LargeBudget(self.cfg.max_large_ratio))
            if route is Route.LARGE and self.cfg.kind in _BUDGETED and not budget.allows_large():
                route = Route.SMALL
                reason = f"{reason}; large budget spent ({budget.large}/{budget.total})"
            budget.record(route)
        return RouteDecision(route=route, reason=reason, features=features)

    def large_ratio(self, call_id: str = "") -> float:
        with self._lock:
            budget = self._budgets.get(call_id)
            return budget.ratio if budget else 0.0

    def end_call(self, call_id: str = "") -> None:
        """Forget a finished call's running counter."""
        with self._lock:
            self._budgets.pop(call_id, None)

    def _choose(self, f: TurnFeatures, embedding: Sequence[float]) -> tuple[Route, str]:
        kind = self.cfg.kind
        if kind in ("always_small", "small_guarded"):
            return Route.SMALL, kind
        if kind == "always_large":
            return Route.LARGE, "always_large"
        if kind == "rules":
            hard = hard_turn_reason(f, tau=self.cfg.asr_confidence_tau)
            return (Route.LARGE, f"hard: {hard}") if hard else (Route.SMALL, "easy")
        assert self.learned is not None
        p = self.learned.prob_large(f, embedding)
        route = Route.LARGE if p >= self.learned.threshold else Route.SMALL
        return route, f"learned p_large={p:.2f}"
