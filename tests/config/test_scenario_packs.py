"""Both scenario packs load; the scenario-specific sections default to collections' behaviour."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from codemix.config.loader import load_scenario
from codemix.config.scenario import CallContext, GuardRules, ScenarioConfig
from codemix.config.synth import load_synth_spec
from codemix.domain.enums import Action, Lang

PACKS = ("collections", "delivery")


@pytest.mark.parametrize("name", PACKS)
def test_every_pack_loads_with_its_synth_axes(repo_root: Path, name: str) -> None:
    scenario = load_scenario(name, repo_root / "scenarios")
    assert scenario.name == name and set(scenario.languages) == {Lang.HI_EN, Lang.TE_EN}
    assert set(scenario.allowed_actions) == set(Action)
    assert load_synth_spec(name, repo_root / "scenarios").situations


def test_collections_keeps_the_defaults(repo_root: Path) -> None:
    scenario = load_scenario("collections", repo_root / "scenarios")
    assert scenario.guard == GuardRules() and scenario.call == CallContext()
    assert scenario.loanword_examples == ("EMI", "due date", "payment")
    assert scenario.persona.name == "Priya"


def test_delivery_pack_is_its_own_domain(repo_root: Path) -> None:
    scenario = load_scenario("delivery", repo_root / "scenarios")
    assert scenario.persona.name == "Asha"
    assert scenario.call.organisation == "Tokri Bazaar"
    assert scenario.call.judge_prompt_version == "v2"
    assert scenario.call.compliance_rubric and "OTP" in scenario.call.compliance_rubric
    assert scenario.guard.secret_requests
    assert set(scenario.guard.allow_terms) == {"home visit threat", "no need to pay"}
    assert scenario.escalation.angry_turns_to_human == 2
    assert {"abuse", "legal_threat", "self_harm"} <= set(scenario.escalation.human_on_intents)
    assert any("OTP" in p for p in scenario.forbidden_phrases)
    assert "EMI" not in scenario.loanword_examples


def test_system_prompts_share_the_trained_structure(repo_root: Path) -> None:
    """The fine-tuned model saw collections' prompt; delivery mirrors its opening and format."""
    texts = {n: (repo_root / "scenarios" / n / "prompts" / "system.md").read_text() for n in PACKS}
    for name, text in texts.items():
        assert text.startswith("You are "), name
        assert "Reply in the caller's language mix (Hinglish or Tenglish)." in text, name
        assert "Answer only from the provided policy context." in text, name
        assert text.rstrip().endswith(
            "Return JSON matching the AgentReply schema: text, emotion, action, citations."
        ), name


def test_unknown_policy_term_label_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown policy terms"):
        GuardRules(allow_terms=("home visits",))


def test_scenario_needs_continue() -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig.model_validate(
            {
                "name": "x",
                "description": "x",
                "persona": {"name": "A", "tone": "calm"},
                "allowed_actions": ["end_call"],
            }
        )
