"""Synthetic dialogue data: templates, generated rows and gate verdicts (plan.md §3.1)."""

from typing import Annotated, Literal

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang
from codemix.domain.reply import AgentReply

RejectReason = Literal["schema", "language_mix", "pii", "policy", "duplicate"]
REJECT_REASONS: tuple[RejectReason, ...] = ("schema", "language_mix", "pii", "policy", "duplicate")


class SynthPersona(DomainModel):
    """The simulated caller. `english_share` is the target share of English words."""

    lang: Lang
    english_share: float = Field(ge=0.0, le=1.0)
    mood: str
    age_band: str


class Situation(DomainModel):
    key: str
    description: str


class DialogueTemplate(DomainModel):
    """One cell of scenario x persona x situation. Train/test are split on `template_id`."""

    template_id: str
    scenario: str
    persona: SynthPersona
    situation: Situation


class SynthRow(DomainModel):
    """One training example: the dialogue so far and the agent's next reply."""

    kind: Literal["row"] = "row"
    template_id: str
    dialogue_id: str
    scenario: str
    persona: SynthPersona
    situation: str
    history: tuple[Turn, ...]
    reply: AgentReply


class UnparsedRow(DomainModel):
    """LLM output (or a JSONL line) that could not be parsed into rows; the schema gate drops it."""

    kind: Literal["unparsed"] = "unparsed"
    template_id: str
    scenario: str
    raw: str
    error: str


Candidate = Annotated[SynthRow | UnparsedRow, Field(discriminator="kind")]


class Rejection(DomainModel):
    reason: RejectReason
    detail: str


class RejectedRow(DomainModel):
    row: Candidate
    rejection: Rejection


class GateStats(DomainModel):
    total: int = Field(ge=0)
    kept: int = Field(ge=0)
    rejected_by_reason: dict[RejectReason, int]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rejection_rate_by_reason(self) -> dict[RejectReason, float]:
        return {
            r: (n / self.total if self.total else 0.0) for r, n in self.rejected_by_reason.items()
        }


class GateResult(DomainModel):
    kept: tuple[SynthRow, ...]
    rejected: tuple[RejectedRow, ...]

    @property
    def stats(self) -> GateStats:
        counts = dict.fromkeys(REJECT_REASONS, 0)
        for r in self.rejected:
            counts[r.rejection.reason] += 1
        return GateStats(
            total=len(self.kept) + len(self.rejected),
            kept=len(self.kept),
            rejected_by_reason=counts,
        )
