"""The language instruction's example words come from the scenario pack."""

from pathlib import Path

from codemix.components.llm.prompt_builder import build_messages
from codemix.components.llm.scenario_prompt import load_scenario_prompt


def _system(repo_root: Path, name: str) -> str:
    prompt = load_scenario_prompt(name, repo_root / "scenarios")
    return build_messages(prompt.scenario, prompt.system_prompt, [], [])[0].content


def test_collections_keeps_the_trained_wording(repo_root: Path) -> None:
    system = _system(repo_root, "collections")
    assert "keep English words they use (EMI, due date, payment) as is." in system


def test_delivery_prompt_speaks_its_own_domain(repo_root: Path) -> None:
    system = _system(repo_root, "delivery")
    assert system.startswith("You are Asha")
    assert "keep English words they use (order, delivery, refund) as is." in system
    assert "Scenario: Order and delivery support" in system
    assert '"tell me your OTP"' in system  # scenario forbidden phrases reach the policy
    assert "EMI" not in system and "Priya" not in system
    for heading in ("## Persona", "## Policy", "## Language", "## Policy context"):
        assert heading in system
