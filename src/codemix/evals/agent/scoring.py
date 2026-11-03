"""Runs every scorer on one conversation and folds the verdicts into a `CaseResult`.

Success, action and compliance gate the case; groundedness, language and efficiency are
metrics whose failures are kept as warnings.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from codemix.domain.agent_eval import Conversation, ScoreResult
from codemix.domain.evals import CaseResult, EvalCase
from codemix.evals.agent.rubrics import COMPLIANCE
from codemix.evals.agent.scorers.action import score_action
from codemix.evals.agent.scorers.compliance import score_compliance
from codemix.evals.agent.scorers.efficiency import DEFAULT_ROUTE_COSTS_INR, score_efficiency
from codemix.evals.agent.scorers.groundedness import score_groundedness
from codemix.evals.agent.scorers.language import score_language
from codemix.evals.agent.scorers.success import score_success
from codemix.interfaces.judge import Judge

GATING = ("success", "action", "compliance")


@dataclass(frozen=True)
class ScoringOptions:
    forbidden: tuple[str, ...] = ()  # scenario-wide forbidden phrases
    judge: Judge | None = None  # decides ambiguous successes
    judge_compliance: bool = False  # also ask the judge about policy compliance
    compliance_rubric: str = COMPLIANCE  # the scenario's (`CallContext.compliance_rubric`)
    route_costs: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_ROUTE_COSTS_INR))
    cost_budget: float | None = None
    lang_tolerance: float = 0.3


def run_scorers(case: EvalCase, conv: Conversation, opts: ScoringOptions) -> list[ScoreResult]:
    return [
        score_success(case, conv, opts.judge),
        score_action(case, conv),
        score_compliance(
            case,
            conv,
            opts.judge if opts.judge_compliance else None,
            extra_forbidden=opts.forbidden,
            rubric=opts.compliance_rubric,
        ),
        score_groundedness(case, conv),
        score_language(case, conv, tolerance=opts.lang_tolerance),
        score_efficiency(case, conv, route_costs=opts.route_costs, cost_budget=opts.cost_budget),
    ]


def simulator_warnings(case: EvalCase, conv: Conversation) -> list[str]:
    """Flags a simulated adversary that gave up at once (Review Focus #7: too cooperative)."""
    simulated = bool(case.persona.behaviours) and not case.script
    if simulated and conv.ended_by == "caller" and conv.n_turns <= 1:
        return ["simulator: adversarial caller hung up after 1 turn (too cooperative?)"]
    return []


def _base(case: EvalCase, conv: Conversation) -> dict[str, object]:
    return {
        "case_id": case.id,
        "turns": conv.n_turns,
        "category": case.category,
        "redteam": case.redteam,
        "final_action": conv.final_action,
        "ended_by": conv.ended_by,
        "simulator_resamples": conv.simulator_resamples,
    }


def score_case(
    case: EvalCase, conv: Conversation, opts: ScoringOptions | None = None
) -> CaseResult:
    """Never raises: a crashed run or scorer becomes a failed case with the error recorded."""
    if conv.error is not None:
        return CaseResult.model_validate(
            {**_base(case, conv), "success": False, "failures": (f"error: {conv.error}",)}
        )
    try:
        results = run_scorers(case, conv, opts or ScoringOptions())
    except Exception as e:  # a judge or LLM failure must not stop a 100-case run
        return CaseResult.model_validate(
            {**_base(case, conv), "success": False, "failures": (f"error: scoring: {e!r}",)}
        )
    scores: dict[str, float] = {}
    for r in results:
        if r.score is not None:
            scores[r.name] = r.score
        scores.update({f"{r.name}.{k}": v for k, v in r.metrics.items()})
    gating = [r for r in results if r.name in GATING]
    return CaseResult.model_validate(
        {
            **_base(case, conv),
            "success": all(r.passed for r in gating),
            "failures": tuple(f"{r.name}: {f}" for r in gating for f in r.failures),
            "warnings": (
                *(f"{r.name}: {f}" for r in results if r.name not in GATING for f in r.failures),
                *simulator_warnings(case, conv),
            ),
            "scores": scores,
            "passed": {r.name: r.passed for r in results},
        }
    )
