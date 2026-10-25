"""Blind MOS / emotion-agreement ratings and their aggregate report (plan.md §4, Task 12)."""

from datetime import datetime

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Emotion

# plan.md §4: "MOS naturalness 1-5 (>=5 raters x 20 clips)".
MIN_RATERS = 5
MIN_CLIPS = 20


class MosRating(DomainModel):
    """One JSONL row written by the rating app; the rater never sees `system`."""

    rater_id: str = Field(min_length=1)
    clip_id: str = Field(min_length=1)
    system: str
    mos: int = Field(ge=1, le=5, description="ACR naturalness: 1 bad .. 5 excellent")
    emotion_guess: Emotion
    intended_emotion: Emotion = Field(description="From the clip manifest, for agreement")
    ts: datetime


class MeanCI(DomainModel):
    n: int = Field(ge=1)
    mean: float
    ci95: float | None = Field(description="Half-width of the t-based 95% CI; None when n < 2")


class MosCell(DomainModel):
    """MOS and emotion agreement for one system, overall (`emotion=None`) or per emotion."""

    system: str
    emotion: Emotion | None = None
    mos: MeanCI
    agreement: float = Field(ge=0.0, le=1.0, description="Share of guesses == intended")
    n_raters: int = Field(ge=1)
    n_clips: int = Field(ge=1)


class MosReport(DomainModel):
    created_at: datetime
    n_ratings: int = Field(ge=0)
    n_raters: int = Field(ge=0)
    systems: tuple[MosCell, ...] = ()
    by_emotion: tuple[MosCell, ...] = ()
    confusion: dict[str, dict[Emotion, dict[Emotion, int]]] = Field(
        default_factory=dict, description="system -> intended -> guessed -> count"
    )
    min_raters: int = MIN_RATERS
    min_clips: int = MIN_CLIPS

    @computed_field  # type: ignore[prop-decorator]
    @property
    def meets_plan(self) -> bool:
        """Every system has >= `min_raters` distinct raters over >= `min_clips` clips."""
        return bool(self.systems) and all(
            c.n_raters >= self.min_raters and c.n_clips >= self.min_clips for c in self.systems
        )
