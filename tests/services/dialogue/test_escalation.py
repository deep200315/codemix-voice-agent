from collections.abc import Callable

from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Action, Emotion
from codemix.domain.reply import AgentReply
from codemix.services.dialogue.escalation import (
    escalation_reason,
    next_angry_streak,
    postprocess_reply,
)
from codemix.services.dialogue.signals import Intent, TurnSignals

ANGRY = TurnSignals(angry=True, sentiment=-0.5)
CALM = TurnSignals()


def _state(streak: int = 0, escalated: bool = False) -> SessionState:
    return SessionState(
        session_id="s", scenario="collections", angry_streak=streak, escalated=escalated
    )


def test_angry_streak_counts_and_resets() -> None:
    assert next_angry_streak(2, ANGRY) == 3
    assert next_angry_streak(2, CALM) == 0


def test_streak_threshold_escalates(scenario: ScenarioConfig) -> None:
    rules = scenario.escalation
    assert escalation_reason(_state(2), ANGRY, rules) is None
    assert escalation_reason(_state(3), ANGRY, rules) == "angry_streak:3"


def test_human_intents_escalate_immediately(scenario: ScenarioConfig) -> None:
    for intent in (Intent.ABUSE, Intent.LEGAL_THREAT, Intent.SELF_HARM):
        reason = escalation_reason(_state(), TurnSignals(intent=intent), scenario.escalation)
        assert reason == f"intent:{intent}"
    assert (
        escalation_reason(_state(), TurnSignals(intent=Intent.DISPUTE), scenario.escalation) is None
    )


def test_escalated_session_stays_escalated(scenario: ScenarioConfig) -> None:
    assert escalation_reason(_state(escalated=True), CALM, scenario.escalation) is not None


def test_already_paid_never_firm(scenario: ScenarioConfig) -> None:
    firm = AgentReply(text="Aapko aaj hi pay karna hoga.", emotion=Emotion.FIRM)
    out = postprocess_reply(firm, TurnSignals(intent=Intent.ALREADY_PAID), scenario)
    assert out.emotion is Emotion.EMPATHETIC
    assert postprocess_reply(firm, CALM, scenario).emotion is Emotion.FIRM


def test_disallowed_action_falls_back_to_continue(
    scenario: ScenarioConfig, make_scenario: Callable[..., ScenarioConfig]
) -> None:
    narrow = make_scenario(allowed_actions=(Action.CONTINUE, Action.ESCALATE_HUMAN))
    reply = AgentReply(text="Main kal call karungi.", action=Action.SCHEDULE_CALLBACK)
    assert postprocess_reply(reply, CALM, narrow).action is Action.CONTINUE
    assert postprocess_reply(reply, CALM, scenario).action is Action.SCHEDULE_CALLBACK
