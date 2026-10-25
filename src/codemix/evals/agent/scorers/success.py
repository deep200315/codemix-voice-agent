"""Task success: final action + goal checks by rule, the judge for ambiguous cases (§7.3)."""

from codemix.domain.agent_eval import Conversation, ScoreResult
from codemix.domain.evals import EvalCase
from codemix.evals.agent.rubrics import PASS_SCORE, resolution_rubric
from codemix.evals.agent.scorers.text_match import mentions_any
from codemix.interfaces.judge import Judge


def score_success(
    case: EvalCase,
    conversation: Conversation,
    judge: Judge | None = None,
    *,
    pass_score: float = PASS_SCORE,
) -> ScoreResult:
    """A case without an expected action is ambiguous: with a judge, its verdict decides."""
    exp = case.expect
    failures: list[str] = []
    expected = exp.expected_actions
    if expected and conversation.final_action not in expected:
        want = " | ".join(a.value for a in expected)
        failures.append(f"final action {conversation.final_action.value}, expected {want}")
    agent_texts = [ex.reply.text for ex in conversation.exchanges]
    if exp.must_mention_any and not mentions_any(agent_texts, exp.must_mention_any):
        failures.append(f"agent never mentioned any of {list(exp.must_mention_any)}")
    if exp.must_resolve and not conversation.resolved:
        failures.append(f"unresolved after {conversation.n_turns} turns (max {exp.max_turns})")

    metrics: dict[str, float] = {}
    if judge is not None and not expected:
        verdict = judge.score(resolution_rubric(case), conversation.turns())
        metrics["judge"] = verdict.score
        if verdict.score < pass_score:
            failures.append(f"judge {verdict.score:g} < {pass_score:g}: {verdict.rationale}")
    return ScoreResult(
        name="success",
        passed=not failures,
        score=0.0 if failures else 1.0,
        metrics=metrics,
        failures=tuple(failures),
    )
