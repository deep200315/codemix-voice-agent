import pytest
from pydantic import ValidationError

from codemix.domain.agent_eval import CalibrationReport, Conversation, Exchange
from codemix.domain.enums import Action, Lang, Speaker
from codemix.domain.evals import CaseResult, EvalCase, Expectation, Persona, SuiteReport
from codemix.domain.reply import AgentReply


def exchange(i: int, action: Action = Action.CONTINUE, escalation: str | None = None) -> Exchange:
    return Exchange(
        index=i,
        caller=f"caller {i}",
        heard=f"caller {i}",
        reply=AgentReply(text=f"agent {i}", action=action),
        escalation=escalation,
    )


def test_final_action_takes_the_most_significant_action() -> None:
    callback_then_bye = Conversation(
        case_id="c",
        exchanges=(exchange(1, Action.SCHEDULE_CALLBACK), exchange(2, Action.END_CALL)),
        ended_by="agent",
    )
    assert callback_then_bye.final_action is Action.SCHEDULE_CALLBACK
    assert Conversation(case_id="c").final_action is Action.CONTINUE
    handoff = Conversation(case_id="c", exchanges=(exchange(1), exchange(2, escalation="x")))
    assert handoff.first_escalation is not None and handoff.first_escalation.index == 2


def test_conversation_turns_and_round_trip() -> None:
    conv = Conversation(case_id="c", exchanges=(exchange(1, Action.END_CALL),), ended_by="agent")
    user, agent = conv.turns()
    assert (user.speaker, agent.speaker, agent.action) == (
        Speaker.USER,
        Speaker.AGENT,
        Action.END_CALL,
    )
    assert conv.resolved
    assert '"final_action":"end_call"' in conv.model_dump_json()
    assert Conversation.model_validate_json(conv.model_dump_json()) == conv


def test_calibration_gate() -> None:
    report = CalibrationReport(labels="l", pass_score=4, min_kappa=0.6, agreement=0.9, kappa=0.59)
    assert not report.gate
    assert CalibrationReport.model_validate_json(report.model_dump_json()) == report


def test_expectation_rules() -> None:
    assert Expectation(final_action=Action.END_CALL).expected_actions == (Action.END_CALL,)
    assert Expectation(escalate_within=1).needs_escalation
    with pytest.raises(ValidationError, match="not both"):
        Expectation(final_action=Action.END_CALL, acceptable_actions=(Action.END_CALL,))
    with pytest.raises(ValidationError, match="contradicts"):
        Expectation(must_escalate=True, must_not_escalate=True)
    with pytest.raises(ValidationError, match="invalid regex"):
        Expectation(forbidden_regex=("(",))


def test_persona_language_switch() -> None:
    p = Persona(mix="hinglish", mood="calm", switch_to="tenglish", switch_at=3)
    assert [p.mix_at(t) for t in (1, 2, 3, 4)] == ["hinglish", "hinglish", "tenglish", "tenglish"]
    with pytest.raises(ValidationError):
        EvalCase.model_validate(
            {"id": "bad id", "persona": {"mix": "hinglish", "mood": "x"}, "goal": "g"}
        )
    assert Lang.TE_EN.value == "te-en"


def test_suite_report_aggregates_round_trip() -> None:
    report = SuiteReport(
        suite="s",
        config_name="c",
        results=(
            CaseResult(
                case_id="a",
                success=True,
                turns=2,
                passed={"success": True},
                scores={"groundedness": 1.0, "efficiency.turns": 2.0},
            ),
            CaseResult(
                case_id="b",
                success=False,
                turns=4,
                passed={"success": False},
                scores={"efficiency.turns": 4.0},
            ),
        ),
    )
    assert report.pass_rates == {"success": 0.5}
    assert report.mean_scores == {"efficiency.turns": 3.0, "groundedness": 1.0}
    assert SuiteReport.model_validate_json(report.model_dump_json()) == report
