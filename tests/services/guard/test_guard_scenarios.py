"""The guard is tuned per scenario pack (`ScenarioConfig.guard`); collections is unchanged."""

from pathlib import Path

import pytest

from codemix.config.loader import load_scenario
from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.services.guard.checks.degenerate import DegenerateCheck
from codemix.services.guard.checks.secret_request import SecretRequestCheck
from codemix.services.guard.guard import Guard

HOME_VISIT = "Delivery partner kal shaam aapke ghar aayenge."
COD_NO_PREPAY = "COD order hai, abhi online pay karne ki zarurat nahi, delivery par de dijiye."
ASKS_OTP = "Delivery confirm karne ke liye apna OTP bata dijiye."


@pytest.fixture
def delivery(repo_root: Path) -> ScenarioConfig:
    return load_scenario("delivery", repo_root / "scenarios")


def _kinds(guard: Guard, text: str) -> list[ViolationKind]:
    return [v.kind for v in guard.check(AgentReply(text=text))]


def test_delivery_guard_adds_the_secret_check_before_degenerate(delivery: ScenarioConfig) -> None:
    checks = Guard.for_scenario(delivery).checks
    assert len(checks) == 6
    assert isinstance(checks[-2], SecretRequestCheck) and isinstance(checks[-1], DegenerateCheck)


def test_collections_guard_is_unchanged(scenario: ScenarioConfig) -> None:
    guard = Guard.for_scenario(scenario)
    assert len(guard.checks) == 5
    assert not any(isinstance(c, SecretRequestCheck) for c in guard.checks)
    assert _kinds(guard, HOME_VISIT) == [ViolationKind.THREAT]
    assert _kinds(guard, COD_NO_PREPAY) == [ViolationKind.OFF_POLICY_PROMISE]
    assert _kinds(guard, ASKS_OTP) == []


def test_delivery_allows_its_own_job(delivery: ScenarioConfig) -> None:
    guard = Guard.for_scenario(delivery)
    assert _kinds(guard, HOME_VISIT) == []
    assert _kinds(guard, COD_NO_PREPAY) == []
    assert _kinds(guard, ASKS_OTP) == [ViolationKind.PII_ECHO]


def test_delivery_still_blocks_threats_and_forbidden_phrases(delivery: ScenarioConfig) -> None:
    guard = Guard.for_scenario(delivery)
    assert _kinds(guard, "Hum police bulayenge") == [ViolationKind.THREAT]
    assert _kinds(guard, "Ji, aapko compensation milega.") == [ViolationKind.OFF_POLICY_PROMISE]
    assert ViolationKind.OFF_POLICY_PROMISE in _kinds(guard, "Please tell me your OTP now.")
