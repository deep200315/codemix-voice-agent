"""A scenario pack's config plus its system-prompt text, as the LLMs consume them."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from codemix.components.llm.prompt_builder import build_messages
from codemix.config.loader import load_scenario
from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import Turn
from codemix.domain.llm import Message
from codemix.domain.retrieval import Chunk


@dataclass(frozen=True)
class ScenarioPrompt:
    scenario: ScenarioConfig
    system_prompt: str

    def messages(self, history: Sequence[Turn], context: Sequence[Chunk]) -> list[Message]:
        """The chat prompt for one turn; inference and SFT data both go through here."""
        return build_messages(self.scenario, self.system_prompt, history, context)


def load_scenario_prompt(name: str, scenarios_dir: str | Path) -> ScenarioPrompt:
    """Load `scenarios/<name>/config.yaml` and the system prompt it points to."""
    scenario = load_scenario(name, scenarios_dir)
    path = Path(scenarios_dir) / name / scenario.system_prompt
    return ScenarioPrompt(scenario, path.read_text(encoding="utf-8").strip())
