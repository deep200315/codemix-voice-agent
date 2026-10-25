"""What a fine-tuning run logged: loss curves and the final test loss (Tasks 10, 11)."""

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel


class LossPoint(DomainModel):
    iteration: int = Field(ge=0)
    loss: float
    tokens_per_s: float | None = None
    seconds: float | None = Field(default=None, description="Time the validation pass took")


class TrainingLog(DomainModel):
    command: tuple[str, ...] = ()
    log_path: str = ""
    returncode: int | None = None
    wall_s: float | None = Field(default=None, ge=0.0)
    trainable: str | None = Field(default=None, description='e.g. "0.371% (11.5M/3085.9M)"')
    train: tuple[LossPoint, ...] = ()
    val: tuple[LossPoint, ...] = ()
    test_loss: float | None = None
    test_ppl: float | None = None
    checkpoints: tuple[str, ...] = ()
    truncation_warnings: int = Field(
        default=0, description="Batches with a sequence over max_seq_length (targets cut off)"
    )
    nan_losses: int = Field(default=0, description="Reported losses that were nan/inf")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def final_train_loss(self) -> float | None:
        return self.train[-1].loss if self.train else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def best_val(self) -> LossPoint | None:
        return min(self.val, key=lambda p: p.loss) if self.val else None
