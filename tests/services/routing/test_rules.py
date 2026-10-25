from collections.abc import Callable

import pytest

from codemix.config.scenario import EscalationRules
from codemix.domain.enums import Route
from codemix.domain.routing import TurnFeatures
from codemix.services.routing.rules import safety_override

MakeFeatures = Callable[..., TurnFeatures]
RULES = EscalationRules()


@pytest.mark.parametrize("intent", ["abuse", "legal_threat", "self_harm"])
def test_human_on_intents(make_features: MakeFeatures, intent: str) -> None:
    decision = safety_override(make_features(intent=intent), tau=0.5, escalation=RULES)
    assert decision is not None and decision.route is Route.HUMAN
    assert decision.reason == f"intent:{intent}"


def test_three_angry_turns_go_to_human(make_features: MakeFeatures) -> None:
    assert safety_override(make_features(angry_streak=2), tau=0.5, escalation=RULES) is None
    decision = safety_override(make_features(angry_streak=3), tau=0.5, escalation=RULES)
    assert decision is not None and decision.route is Route.HUMAN
    assert decision.reason == "angry_streak:3"


def test_low_asr_confidence_clarifies(make_features: MakeFeatures) -> None:
    decision = safety_override(make_features(asr_confidence=0.49), tau=0.5, escalation=RULES)
    assert decision is not None and decision.route is Route.CLARIFY
    assert "0.49" in decision.reason
    assert safety_override(make_features(asr_confidence=0.5), tau=0.5, escalation=RULES) is None


def test_safety_beats_clarify(make_features: MakeFeatures) -> None:
    f = make_features(intent="self_harm", asr_confidence=0.1)
    decision = safety_override(f, tau=0.5, escalation=RULES)
    assert decision is not None and decision.route is Route.HUMAN
    assert decision.features == f


def test_ordinary_turn_has_no_override(make_features: MakeFeatures) -> None:
    assert safety_override(make_features(intent="dispute"), tau=0.5, escalation=RULES) is None
