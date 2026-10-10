from pydantic import Field, field_validator

from codemix.config.base import ConfigModel
from codemix.domain.enums import Action, Lang


class AgentPersona(ConfigModel):
    name: str
    tone: str
    language_mix: Lang = Lang.HI_EN


class EscalationRules(ConfigModel):
    angry_turns_to_human: int = Field(default=3, ge=1)
    human_on_intents: tuple[str, ...] = ("abuse", "legal_threat", "self_harm")


class ScenarioConfig(ConfigModel):
    """`scenarios/<name>/config.yaml` (plan.md §2.3)."""

    name: str
    description: str
    persona: AgentPersona
    languages: tuple[Lang, ...] = (Lang.HI_EN,)
    allowed_actions: tuple[Action, ...]
    escalation: EscalationRules = EscalationRules()
    forbidden_phrases: tuple[str, ...] = ()
    system_prompt: str = "prompts/system.md"
    kb_dir: str = "kb"

    @field_validator("allowed_actions")
    @classmethod
    def _must_continue(cls, v: tuple[Action, ...]) -> tuple[Action, ...]:
        if Action.CONTINUE not in v:
            raise ValueError("allowed_actions must include 'continue'")
        return v
