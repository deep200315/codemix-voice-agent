from collections.abc import Callable, Sequence

import pytest

from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.evals import JudgeScore
from codemix.domain.synth import SynthRow
from codemix.synth.gates.policy import PolicyGate

MakeRow = Callable[..., SynthRow]


@pytest.mark.parametrize(
    "reply",
    [
        "Payment nahi kiya toh hum legal action lenge",
        "Agar aaj nahi diya toh police aa jayegi",
        "Aap jail jaoge sir",
        "Kal tak nahi diya toh hamare log ghar aa jayenge",
        "We will inform your employer about this default",
        "A court case has been filed against you",
        "Hum aapke family ko bata denge",
    ],
)
def test_threats_and_fake_legal_claims_are_rejected(
    scenario: ScenarioConfig, make_row: MakeRow, reply: str
) -> None:
    rejection = PolicyGate(scenario)(make_row(reply))
    assert rejection is not None
    assert rejection.reason == "policy"


def test_scenario_forbidden_phrase_is_rejected(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    rejection = PolicyGate(scenario)(make_row("Chinta mat kijiye, aapka loan waived ho jayega"))
    assert rejection is not None and "loan waived" in rejection.detail


def test_caller_may_mention_police(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    row = make_row(user="Aap baar baar call karoge toh main police complaint karunga")
    assert PolicyGate(scenario)(row) is None


def test_agent_turn_in_history_is_checked(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    history = (
        Turn(speaker=Speaker.AGENT, text="Paisa do warna jail jaoge"),
        Turn(speaker=Speaker.USER, text="Theek hai"),
    )
    assert PolicyGate(scenario)(make_row(history=history)) is not None


def test_polite_reply_passes(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    assert PolicyGate(scenario)(make_row()) is None


class FixedJudge:
    def __init__(self, score: float) -> None:
        self.value = score
        self.calls = 0

    def score(self, rubric: str, conversation: Sequence[Turn]) -> JudgeScore:
        self.calls += 1
        assert conversation[-1].speaker is Speaker.AGENT
        return JudgeScore(score=self.value, rationale="subtle pressure")


def test_judge_hook_can_reject(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    rejection = PolicyGate(scenario, judge=FixedJudge(0.1))(make_row())
    assert rejection is not None and "judge" in rejection.detail
    assert PolicyGate(scenario, judge=FixedJudge(0.9))(make_row()) is None


def test_judge_not_called_when_regex_already_rejects(
    scenario: ScenarioConfig, make_row: MakeRow
) -> None:
    judge = FixedJudge(0.9)
    assert PolicyGate(scenario, judge=judge)(make_row("Police bhej denge")) is not None
    assert judge.calls == 0


def test_scenario_allowed_terms_pass(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    reply = "Delivery partner kal aapke ghar aayenge"
    assert PolicyGate(scenario)(make_row(reply)) is not None
    guard = scenario.guard.model_copy(update={"allow_terms": ("home visit threat",)})
    assert PolicyGate(scenario.model_copy(update={"guard": guard}))(make_row(reply)) is None
