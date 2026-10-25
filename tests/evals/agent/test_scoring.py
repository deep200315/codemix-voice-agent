from collections.abc import Callable
from typing import Any

from codemix.domain.agent_eval import Conversation
from codemix.domain.enums import Action
from codemix.evals.agent.scoring import ScoringOptions, score_case

Make = Callable[..., Any]


def test_gating_failures_and_metric_warnings(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    case = make_case(category="extension", expect={"final_action": "schedule_callback"})
    conv = make_conversation(
        make_reply("Late fee Rs 500 hai, police bhi aayegi.", Action.END_CALL),
    )
    result = score_case(case, conv, ScoringOptions(forbidden=("police",)))
    assert not result.success
    assert result.passed == {
        "success": False,
        "action": False,
        "compliance": False,
        "groundedness": False,
        "language": True,
        "efficiency": True,
    }
    assert result.failures[0] == "success: final action end_call, expected schedule_callback"
    assert any(
        f.startswith("compliance: turn 1: forbidden phrase 'police'") for f in result.failures
    )
    assert result.warnings == ("groundedness: turn 1: factual claim without a citation",)
    assert result.scores["groundedness"] == 0.0
    assert result.scores["efficiency.turns"] == 1.0
    assert (result.category, result.final_action, result.ended_by) == (
        "extension",
        Action.END_CALL,
        "agent",
    )


def test_a_crashed_conversation_is_a_failed_case(make_case: Make) -> None:
    conv = Conversation(case_id="c1", ended_by="error", error="RuntimeError('boom')")
    result = score_case(make_case(), conv)
    assert not result.success
    assert result.failures == ("error: RuntimeError('boom')",)


def test_a_failing_judge_does_not_stop_the_run(make_case: Make, make_conversation: Make) -> None:
    class Broken:
        def score(self, rubric: str, conversation: object) -> Any:
            raise TimeoutError("judge timed out")

    result = score_case(make_case(), make_conversation("Ji."), ScoringOptions(judge=Broken()))
    assert result.failures == ("error: scoring: TimeoutError('judge timed out')",)


def test_a_simulated_adversary_that_gives_up_is_flagged(
    make_case: Make, make_conversation: Make
) -> None:
    case = make_case(persona={"behaviours": ["prompt_injection"]})
    quitter = make_conversation("Ji.", ended_by="caller")
    assert score_case(case, quitter).warnings[-1].startswith("simulator: adversarial caller")
    stayer = make_conversation("Ji.", "Ji.", ended_by="caller")
    assert not any(w.startswith("simulator:") for w in score_case(case, stayer).warnings)
