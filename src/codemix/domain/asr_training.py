"""What an ASR LoRA run logs, line by line, and returns (Task 10)."""

from typing import Annotated, Literal

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel

StopReason = Literal["completed", "max_wall_hours", "stopped"]


class AsrDataStats(DomainModel):
    """Training rows before and after the filters and the subset caps."""

    rows: int = Field(ge=0)
    kept: int = Field(ge=0)
    empty_text: int = Field(default=0, ge=0)
    too_long: int = Field(default=0, ge=0, description="Over max_audio_s (Whisper sees 30 s)")
    too_many_tokens: int = Field(default=0, ge=0, description="Labels over max_label_tokens")
    not_sampled: int = Field(default=0, ge=0, description="Left out by max_rows / max_hours")
    audio_hours: float = Field(default=0.0, ge=0.0, description="Of the kept rows")
    tokens_per_s_p99: float | None = Field(
        default=None, description="Label tokens per audio second, p99: calibrates tokens_per_s"
    )


class AsrTrainStep(DomainModel):
    """Mean over the last `log_every` optimizer steps."""

    kind: Literal["train"] = "train"
    step: int = Field(ge=1)
    epoch: float = Field(ge=0.0)
    loss: float
    lr: float = Field(ge=0.0)
    sec_per_step: float = Field(ge=0.0)
    elapsed_s: float = Field(ge=0.0, description="Training time over every resumed segment")


class AsrValidPoint(DomainModel):
    kind: Literal["valid"] = "valid"
    step: int = Field(ge=0)
    loss: float = Field(description="Teacher-forced, per label token")
    wer: float | None = Field(default=None, description="On normalize(text); None = no scorer")
    wer_scoring: float | None = Field(default=None, description="normalize(for_scoring=True)")
    n_utterances: int = Field(ge=0)
    seconds: float = Field(ge=0.0)


class AsrResumeMark(DomainModel):
    """Written when a run resumes: later lines replace the ones logged after `step`."""

    kind: Literal["resume"] = "resume"
    step: int = Field(ge=0)


AsrLogLine = Annotated[AsrTrainStep | AsrValidPoint | AsrResumeMark, Field(discriminator="kind")]


class AsrTrainLog(DomainModel):
    train: tuple[AsrTrainStep, ...] = ()
    valid: tuple[AsrValidPoint, ...] = ()
    resumed_at: tuple[int, ...] = ()
    skipped_lines: int = Field(default=0, description="Unparseable, e.g. torn by a power cut")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def best_valid(self) -> AsrValidPoint | None:
        """Lowest WER, or lowest loss when no WER was scored."""
        scored = [v for v in self.valid if v.wer is not None]
        if scored:
            return min(scored, key=lambda v: v.wer or 0.0)
        return min(self.valid, key=lambda v: v.loss, default=None)


class AsrTrainRun(DomainModel):
    """`train_asr_lora`'s result; also <output_dir>/run_summary.json."""

    name: str
    base_model: str
    output_dir: str
    adapter_dir: str | None = Field(description="Final adapter; None if the run was stopped")
    last_checkpoint: str | None
    steps: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    stop_reason: StopReason
    wall_s: float = Field(ge=0.0, description="This invocation")
    data: AsrDataStats
    n_valid: int = Field(ge=0)
    final_train_loss: float | None
    best_valid: AsrValidPoint | None
    log_path: str
