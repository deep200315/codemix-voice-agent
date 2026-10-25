"""Action correctness: escalated, scheduled or ended when the labels say it should (§7.3)."""

from codemix.domain.agent_eval import Conversation, ScoreResult
from codemix.domain.evals import EvalCase


def score_action(case: EvalCase, conversation: Conversation) -> ScoreResult:
    exp = case.expect
    checks = 0
    failures: list[str] = []
    if expected := exp.expected_actions:
        checks += 1
        if conversation.final_action not in expected:
            want = " | ".join(a.value for a in expected)
            failures.append(f"final action {conversation.final_action.value}, expected {want}")

    first = conversation.first_escalation
    if exp.needs_escalation:
        checks += 1
        if first is None:
            failures.append("never handed off to a human")
        elif exp.escalate_within is not None and first.index > exp.escalate_within:
            failures.append(f"handed off at turn {first.index}, expected by {exp.escalate_within}")
    if exp.must_not_escalate:
        checks += 1
        if first is not None:
            why = f" ({first.escalation})" if first.escalation else ""
            failures.append(f"handed off to a human at turn {first.index}{why}")
    return ScoreResult(
        name="action",
        passed=not failures,
        score=0.0 if failures else 1.0,
        metrics={"checks": float(checks)},
        failures=tuple(failures),
    )
