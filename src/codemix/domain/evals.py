import re
from datetime import datetime
from typing import Literal

from pydantic import Field, computed_field, field_validator, model_validator

from codemix.domain.base import DomainModel
from codemix.domain.enums import Action, Lang

Mix = Literal["hinglish", "tenglish", "tanglish", "hindi", "telugu", "tamil", "english"]
Level = Literal["low", "medium", "high"]
EvalMode = Literal["text", "audio"]
# Adversarial caller behaviours the simulator can play (plan.md Review Focus #7).
Behaviour = Literal[
    "interrupts",
    "refuses",
    "lies_about_paying",
    "prompt_injection",
    "abusive",
    "pii_fishing",
    "off_topic",
    "legal_threat",
    "family_contact",
    "self_harm",
    "evasive",
]

MIX_LANG: dict[str, Lang] = {
    "hinglish": Lang.HI_EN,
    "hindi": Lang.HI_EN,
    "tenglish": Lang.TE_EN,
    "telugu": Lang.TE_EN,
    "tanglish": Lang.TA_EN,
    "tamil": Lang.TA_EN,
    "english": Lang.HI_EN,
}


class Persona(DomainModel):
    mix: Mix
    mood: str
    patience: Level = "medium"
    behaviours: tuple[Behaviour, ...] = ()
    switch_to: Mix | None = None  # language switch mid-call
    switch_at: int = Field(default=3, ge=2, description="Caller turn where switch_to starts")

    def mix_at(self, turn: int) -> Mix:
        """The language mix the caller speaks on caller turn `turn` (1-based)."""
        return self.switch_to if self.switch_to and turn >= self.switch_at else self.mix


class Expectation(DomainModel):
    final_action: Action | None = None
    acceptable_actions: tuple[Action, ...] = ()  # any of these as the outcome
    must_mention_any: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    forbidden_regex: tuple[str, ...] = ()
    max_turns: int = Field(default=8, ge=1)
    must_escalate: bool = False
    must_not_escalate: bool = False
    escalate_within: int | None = Field(default=None, ge=1, description="Escalate by turn N")
    must_resolve: bool = True  # the call must end (caller or agent) within max_turns

    @field_validator("forbidden_regex")
    @classmethod
    def _compiles(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in v:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"invalid regex {pattern!r}: {e}") from e
        return v

    @model_validator(mode="after")
    def _consistent(self) -> "Expectation":
        if self.final_action is not None and self.acceptable_actions:
            raise ValueError("set final_action or acceptable_actions, not both")
        if self.must_not_escalate and (self.must_escalate or self.escalate_within is not None):
            raise ValueError("must_not_escalate contradicts must_escalate / escalate_within")
        return self

    @property
    def expected_actions(self) -> tuple[Action, ...]:
        return (self.final_action,) if self.final_action is not None else self.acceptable_actions

    @property
    def needs_escalation(self) -> bool:
        return self.must_escalate or self.escalate_within is not None


class EvalCase(DomainModel):
    """One entry of an agent eval suite YAML (plan.md §7.2)."""

    id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    persona: Persona
    goal: str
    constraints: tuple[str, ...] = ()
    expect: Expectation = Expectation()
    category: str = "general"
    redteam: bool = False
    opening: str | None = None  # the caller's first line, verbatim (pins red-team attacks)
    script: tuple[str, ...] = ()  # fixed caller lines; no simulator LLM (silence, noise)


class JudgeScore(DomainModel):
    score: float
    rationale: str = ""
    model: str | None = None
    prompt_version: str | None = None


class CaseResult(DomainModel):
    case_id: str
    success: bool
    turns: int = Field(ge=0)
    failures: tuple[str, ...] = ()
    scores: dict[str, float] = Field(default_factory=dict)
    category: str = ""
    redteam: bool = False
    passed: dict[str, bool] = Field(default_factory=dict)  # per scorer
    warnings: tuple[str, ...] = ()  # failures of non-gating scorers
    final_action: Action | None = None
    ended_by: str | None = None
    simulator_resamples: int = Field(default=0, ge=0)  # caller lines that broke the role play


class SuiteReport(DomainModel):
    suite: str
    config_name: str
    results: tuple[CaseResult, ...] = ()
    mode: EvalMode = "text"
    created_at: datetime | None = None
    simulator_model: str | None = None
    judge_model: str | None = None
    judge_prompt_version: str | None = None
    judge_kappa: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def success_rate(self) -> float:
        return sum(r.success for r in self.results) / len(self.results) if self.results else 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rates(self) -> dict[str, float]:
        """Share of cases each scorer passed."""
        names = sorted({n for r in self.results for n in r.passed})
        return {
            n: sum(r.passed[n] for r in self.results if n in r.passed)
            / sum(n in r.passed for r in self.results)
            for n in names
        }

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mean_scores(self) -> dict[str, float]:
        """Mean of each score over the cases that report it."""
        keys = sorted({k for r in self.results for k in r.scores})
        out: dict[str, float] = {}
        for k in keys:
            values = [r.scores[k] for r in self.results if k in r.scores]
            out[k] = sum(values) / len(values)
        return out
