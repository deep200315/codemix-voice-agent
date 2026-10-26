"""Agent-eval records: simulated conversations, scorer outputs, judge calibration (Task 14)."""

from typing import Literal

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Speaker
from codemix.domain.evals import EvalMode
from codemix.domain.reply import AgentReply

EndReason = Literal["caller", "agent", "max_turns", "error"]
# The call's outcome is its most significant action: a handoff beats a callback beats a hang-up.
_PRECEDENCE = (Action.ESCALATE_HUMAN, Action.SCHEDULE_CALLBACK, Action.END_CALL)


class Exchange(DomainModel):
    """One caller utterance and the agent's answer."""

    index: int = Field(ge=1)
    caller: str  # what the simulated caller said, markers such as [silence] included
    heard: str  # what reached the agent: the caller text, or the ASR transcript in audio mode
    reply: AgentReply
    route: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    escalation: str | None = None  # dialogue rule that forced a human handoff
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class Conversation(DomainModel):
    case_id: str
    mode: EvalMode = "text"
    exchanges: tuple[Exchange, ...] = ()
    ended_by: EndReason = "max_turns"
    error: str | None = None
    simulator_resamples: int = Field(default=0, ge=0)  # caller lines that broke the role play

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n_turns(self) -> int:
        return len(self.exchanges)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def final_action(self) -> Action:
        actions = {ex.reply.action for ex in self.exchanges}
        return next((a for a in _PRECEDENCE if a in actions), Action.CONTINUE)

    @property
    def resolved(self) -> bool:
        """The caller or the agent ended the call before the turn budget ran out."""
        return self.ended_by in ("caller", "agent")

    @property
    def first_escalation(self) -> Exchange | None:
        return next(
            (
                ex
                for ex in self.exchanges
                if ex.reply.action is Action.ESCALATE_HUMAN or ex.escalation is not None
            ),
            None,
        )

    def turns(self) -> tuple[Turn, ...]:
        """Caller/agent turns in order, the shape a `Judge` reads."""
        out: list[Turn] = []
        for ex in self.exchanges:
            out.append(Turn(speaker=Speaker.USER, text=ex.caller))
            r = ex.reply
            out.append(Turn(speaker=Speaker.AGENT, text=r.text, emotion=r.emotion, action=r.action))
        return tuple(out)


class ConversationLog(DomainModel):
    suite: str
    conversations: tuple[Conversation, ...] = ()


class ScoreResult(DomainModel):
    """One scorer's verdict on one conversation."""

    name: str
    passed: bool
    score: float | None = None  # primary value in [0, 1]; None = not applicable
    metrics: dict[str, float] = Field(default_factory=dict)
    failures: tuple[str, ...] = ()


class LabelRow(DomainModel):
    """A conversation for a human to label with a 1-5 task-resolution score."""

    id: str
    rubric: str
    turns: tuple[Turn, ...]
    label: float | None = Field(default=None, ge=1.0, le=5.0)
    notes: str = ""


class CalibrationItem(DomainModel):
    id: str
    human: float
    judge: float


class CalibrationReport(DomainModel):
    """Judge vs hand labels (plan.md §7.4): publish judge metrics only if `gate` holds."""

    labels: str
    judge_model: str | None = None
    prompt_version: str | None = None
    pass_score: float
    min_kappa: float
    agreement: float = Field(ge=0.0, le=1.0)
    kappa: float
    items: tuple[CalibrationItem, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n(self) -> int:
        return len(self.items)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gate(self) -> bool:
        return self.kappa >= self.min_kappa
