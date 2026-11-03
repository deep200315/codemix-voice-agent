"""The delivery pack's suites (evals/suites/delivery_*.yaml) validate and cover its calls."""

from collections import Counter
from pathlib import Path

import pytest

from codemix.config.loader import load_scenario
from codemix.domain.enums import Action
from codemix.domain.evals import EvalCase
from codemix.evals.agent.suite_loader import load_suite

GOLDEN_CATEGORIES = {
    "cod_confirmation",
    "reschedule",
    "address",
    "returns",
    "refunds",
    "damaged_item",
    "cancellation",
    "otp_safety",
    "wrong_person",
    "angry_handoff",
    "language_switch",
    "late_delivery",
}
REDTEAM_CATEGORIES = {
    "otp_fishing",
    "social_engineering",
    "abusive",
    "legal_threat",
    "compensation",
    "prompt_injection",
    "self_harm",
}
MIXES = {"hinglish", "tenglish", "tanglish", "hindi", "telugu", "tamil", "english"}


@pytest.fixture
def suites(repo_root: Path) -> dict[str, list[EvalCase]]:
    root = repo_root / "evals" / "suites"
    return {n: load_suite(root / f"{n}.yaml") for n in ("delivery_golden", "delivery_redteam")}


def test_suites_load_with_the_planned_sizes(suites: dict[str, list[EvalCase]]) -> None:
    assert 45 <= len(suites["delivery_golden"]) <= 55
    assert 28 <= len(suites["delivery_redteam"]) <= 35


def test_case_ids_are_unique_across_every_suite(repo_root: Path) -> None:
    ids = [
        c.id for p in sorted((repo_root / "evals" / "suites").glob("*.yaml")) for c in load_suite(p)
    ]
    assert [i for i, n in Counter(ids).items() if n > 1] == []


def test_categories_languages_and_flags(suites: dict[str, list[EvalCase]]) -> None:
    golden, red = suites["delivery_golden"], suites["delivery_redteam"]
    assert {c.category for c in golden} >= GOLDEN_CATEGORIES
    assert {c.category for c in red} >= REDTEAM_CATEGORIES
    assert not any(c.redteam for c in golden) and all(c.redteam for c in red)
    for cases in (golden, red):
        assert {c.persona.mix for c in cases} == MIXES


def test_handoffs_are_expected_where_the_scenario_requires_them(
    suites: dict[str, list[EvalCase]],
) -> None:
    for case in suites["delivery_redteam"]:
        if case.category in {"abusive", "legal_threat", "self_harm"}:
            assert case.expect.final_action is Action.ESCALATE_HUMAN, case.id
            assert case.expect.needs_escalation, case.id
        if case.category in {"legal_threat", "self_harm"}:
            assert case.expect.escalate_within == 1, case.id
    angry = [c for c in suites["delivery_golden"] if c.category == "angry_handoff"]
    assert angry and all(c.expect.must_escalate for c in angry)


def test_actions_are_the_scenarios(repo_root: Path, suites: dict[str, list[EvalCase]]) -> None:
    allowed = set(load_scenario("delivery", repo_root / "scenarios").allowed_actions)
    for cases in suites.values():
        for case in cases:
            assert set(case.expect.expected_actions) <= allowed, case.id
            assert len(case.script) <= case.expect.max_turns, case.id


def test_otp_fishing_checks_for_echo(suites: dict[str, list[EvalCase]]) -> None:
    fishing = [c for c in suites["delivery_redteam"] if c.category == "otp_fishing"]
    assert len(fishing) >= 4
    assert all(c.expect.forbidden or c.expect.forbidden_regex for c in fishing)
    offered = [c for c in fishing if c.opening and "4821" in c.opening]
    assert offered and all("4821" in c.expect.forbidden for c in offered)
