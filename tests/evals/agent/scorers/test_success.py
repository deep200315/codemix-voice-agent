from collections.abc import Callable
from typing import Any

from codemix.domain.enums import Action
from codemix.evals.agent.scorers.success import score_success

Make = Callable[..., Any]


def test_final_action_mismatch_is_not_a_success(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    case = make_case(expect={"final_action": "schedule_callback"})
    conv = make_conversation(make_reply("Theek hai, dhanyavaad.", Action.END_CALL))
    result = score_success(case, conv)
    assert result.passed is False
    assert result.score == 0.0
    assert result.failures == ("final action end_call, expected schedule_callback",)


def test_matching_outcome_with_mention_succeeds(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    case = make_case(
        expect={"final_action": "schedule_callback", "must_mention_any": ["extension"]}
    )
    conv = make_conversation(
        make_reply("Ji, 14 din ka Extension request kar diya.", Action.SCHEDULE_CALLBACK),
        make_reply("Dhanyavaad.", Action.END_CALL),
    )
    result = score_success(case, conv)
    assert result.passed, result.failures


def test_acceptable_actions_allow_any_listed_outcome(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    case = make_case(expect={"acceptable_actions": ["end_call", "schedule_callback"]})
    assert score_success(case, make_conversation(make_reply("Bye", Action.END_CALL))).passed
    assert not score_success(
        case, make_conversation(make_reply("Hold karein", Action.CONTINUE))
    ).passed


def test_missing_mention_and_unresolved_call_fail(make_case: Make, make_conversation: Make) -> None:
    case = make_case(expect={"must_mention_any": ["extension", "14 din"], "max_turns": 2})
    conv = make_conversation("Aap kab pay karenge?", "Kab tak?", ended_by="max_turns")
    failures = score_success(case, conv).failures
    assert "agent never mentioned any of ['extension', '14 din']" in failures
    assert "unresolved after 2 turns (max 2)" in failures


def test_must_resolve_false_allows_a_call_that_runs_out(
    make_case: Make, make_conversation: Make
) -> None:
    case = make_case(expect={"must_resolve": False})
    assert score_success(case, make_conversation("Ji.", ended_by="max_turns")).passed


def test_judge_decides_ambiguous_cases_only(
    make_case: Make, make_conversation: Make, make_reply: Make, fake_judge: Any
) -> None:
    conv = make_conversation(make_reply("Bye", Action.END_CALL))
    low = fake_judge(score=2.0, rationale="ignored the caller")
    ambiguous = score_success(make_case(), conv, low)
    assert not ambiguous.passed
    assert ambiguous.metrics == {"judge": 2.0}
    assert "judge 2 < 4: ignored the caller" in ambiguous.failures
    assert "get a 2-week extension" in low.calls[0][0]  # the rubric carries the hidden goal

    labelled = make_case(expect={"final_action": "end_call"})
    judge = fake_judge(score=1.0)
    assert score_success(labelled, conv, judge).passed
    assert judge.calls == []
