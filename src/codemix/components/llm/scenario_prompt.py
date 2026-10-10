"""A scenario pack's config plus its system-prompt text, as the LLMs consume them."""

from dataclasses import dataclass
from pathlib import Path

from codemix.config.loader import load_scenario
from codemix.config.scenario import ScenarioConfig


@dataclass(frozen=True)
class ScenarioPrompt:
    scenario: ScenarioConfig
    system_prompt: str


def load_scenario_prompt(name: str, scenarios_dir: str | Path) -> ScenarioPrompt:
    """Load `scenarios/<name>/config.yaml` and the system prompt it points to."""
    scenario = load_scenario(name, scenarios_dir)
    path = Path(scenarios_dir) / name / scenario.system_prompt
    return ScenarioPrompt(scenario, path.read_text(encoding="utf-8").strip())
