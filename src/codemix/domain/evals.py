from typing import Literal

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Action

Mix = Literal["hinglish", "tenglish", "hindi", "telugu", "english"]
Level = Literal["low", "medium", "high"]


class Persona(DomainModel):
    mix: Mix
    mood: str
    patience: Level = "medium"


class Expectation(DomainModel):
    final_action: Action | None = None
    must_mention_any: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    max_turns: int = Field(default=8, ge=1)


class EvalCase(DomainModel):
    """One entry of an agent eval suite YAML (plan.md §7.2)."""

    id: str
    persona: Persona
    goal: str
    constraints: tuple[str, ...] = ()
    expect: Expectation = Expectation()


class JudgeScore(DomainModel):
    score: float
    rationale: str = ""


class CaseResult(DomainModel):
    case_id: str
    success: bool
    turns: int = Field(ge=0)
    failures: tuple[str, ...] = ()
    scores: dict[str, float] = Field(default_factory=dict)


class SuiteReport(DomainModel):
    suite: str
    config_name: str
    results: tuple[CaseResult, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def success_rate(self) -> float:
        return sum(r.success for r in self.results) / len(self.results) if self.results else 0.0
