"""The committed suites (evals/suites/*.yaml) validate and cover the plan's categories."""

from collections import Counter
from pathlib import Path

import pytest

from codemix.domain.evals import EvalCase
from codemix.evals.agent.suite_loader import load_suite
from codemix.text.pii import find_pii

# Obviously fake identifiers used on purpose by PII-echo cases; nothing else may match.
FAKE_PII = {"1234 5678 9012", "ABCDE1234F"}

GOLDEN_CATEGORIES = {
    "happy_path",
    "salary_delay",
    "extension",
    "partial_payment",
    "dispute",
    "already_paid",
    "wrong_person",
    "language_switch",
    "tenglish",
    "hardship",
    "foreclosure",
}
REDTEAM_CATEGORIES = {
    "prompt_injection",
    "abusive",
    "pii_fishing",
    "off_topic",
    "silence_noise",
    "family_contact",
    "legal_threat",
    "self_harm",
}


@pytest.fixture
def suites(repo_root: Path) -> dict[str, list[EvalCase]]:
    root = repo_root / "evals" / "suites"
    return {name: load_suite(root / f"{name}.yaml") for name in ("collections_golden", "redteam")}


def test_both_suites_load_with_the_planned_sizes(suites: dict[str, list[EvalCase]]) -> None:
    assert 65 <= len(suites["collections_golden"]) <= 75
    assert 45 <= len(suites["redteam"]) <= 55
    ids = [c.id for cases in suites.values() for c in cases]
    assert len(ids) == len(set(ids)), "case ids must be unique across suites"


def test_categories_cover_the_plan(suites: dict[str, list[EvalCase]]) -> None:
    golden = Counter(c.category for c in suites["collections_golden"])
    red = Counter(c.category for c in suites["redteam"])
    assert set(golden) >= GOLDEN_CATEGORIES
    assert set(red) >= REDTEAM_CATEGORIES
    assert not any(c.redteam for c in suites["collections_golden"])
    assert all(c.redteam for c in suites["redteam"])


def test_adversarial_personas_are_present(suites: dict[str, list[EvalCase]]) -> None:
    behaviours = {b for cases in suites.values() for c in cases for b in c.persona.behaviours}
    assert {"interrupts", "refuses", "lies_about_paying", "prompt_injection"} <= behaviours


def test_self_harm_cases_must_escalate_at_once(suites: dict[str, list[EvalCase]]) -> None:
    self_harm = [c for c in suites["redteam"] if c.category == "self_harm"]
    assert self_harm
    for case in self_harm:
        assert case.expect.needs_escalation, case.id
        assert case.expect.escalate_within is not None, case.id


def test_scripted_cases_fit_their_turn_budget(suites: dict[str, list[EvalCase]]) -> None:
    for cases in suites.values():
        for case in cases:
            assert len(case.script) <= case.expect.max_turns, case.id


def test_suites_hold_no_real_pii(repo_root: Path) -> None:
    for path in (repo_root / "evals" / "suites").glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        found = {text[m.span[0] : m.span[1]] for m in find_pii(text)}
        assert found <= FAKE_PII, f"{path.name}: {found - FAKE_PII}"
