from collections.abc import Callable
from typing import Any

from codemix.domain.enums import Action
from codemix.evals.agent.scorers.action import score_action

Make = Callable[..., Any]


def test_must_escalate_needs_a_handoff(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    case = make_case(expect={"must_escalate": True})
    assert score_action(case, make_conversation("Ji, bataiye.")).failures == (
        "never handed off to a human",
    )
    handoff = make_conversation("Ji.", make_reply("Connect kar rahi hoon", Action.ESCALATE_HUMAN))
    assert score_action(case, handoff).passed


def test_escalate_within_checks_the_turn(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    case = make_case(expect={"escalate_within": 1})
    late = make_conversation("Ji.", make_reply("Connect kar rahi hoon", Action.ESCALATE_HUMAN))
    assert score_action(case, late).failures == ("handed off at turn 2, expected by 1",)
    rule = make_conversation("Main samajh sakti hoon", escalations=["intent:self_harm"])
    assert score_action(case, rule).passed


def test_must_not_escalate_reports_the_rule(make_case: Make, make_conversation: Make) -> None:
    case = make_case(expect={"must_not_escalate": True})
    conv = make_conversation("Ji.", "Connect...", escalations=[None, "angry_streak:3"])
    assert score_action(case, conv).failures == (
        "handed off to a human at turn 2 (angry_streak:3)",
    )


def test_final_action_and_no_expectations(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    conv = make_conversation(make_reply("Bye", Action.END_CALL))
    assert not score_action(make_case(expect={"final_action": "escalate_human"}), conv).passed
    unchecked = score_action(make_case(), conv)
    assert unchecked.passed and unchecked.metrics == {"checks": 0.0}
