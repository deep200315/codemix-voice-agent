from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Action, Emotion, Lang, Speaker


class Turn(DomainModel):
    speaker: Speaker
    text: str
    emotion: Emotion | None = None
    action: Action | None = None
    lang: Lang | None = None
    sentiment: float | None = Field(default=None, ge=-1.0, le=1.0)


class SessionState(DomainModel):
    """Immutable per-call state; services produce a new copy per turn."""

    session_id: str
    scenario: str
    lang: Lang = Lang.HI_EN
    turns: tuple[Turn, ...] = ()
    angry_streak: int = Field(default=0, ge=0)
    # Agent turns in a row answered with a "please say that again" fallback (clarify /
    # rephrase) instead of a model reply; any other reply resets it.
    fallback_streak: int = Field(default=0, ge=0)
    escalated: bool = False

    @property
    def turn_index(self) -> int:
        return len(self.turns)

    def with_turn(self, turn: Turn) -> "SessionState":
        return self.model_copy(update={"turns": (*self.turns, turn)})
