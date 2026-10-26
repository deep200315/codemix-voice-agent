"""Hyper-parameters of the Whisper LoRA fine-tune (Task 10); see configs/train/*.yaml."""

import math
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from codemix.config.base import ConfigModel

# A resume may change these; any other difference would not continue the same run.
RESUME_FREE = frozenset(
    {"log_every", "eval_every", "save_every", "max_wall_hours", "num_workers", "valid_batch_size"}
    | {"device", "output_dir"}
)


class AsrTrainConfig(ConfigModel):
    name: str = "asr_lora_whisper_small"
    base_model: str = Field(default="openai/whisper-small", description="HF id or local path")
    language: str = "hi"

    lora_r: int = Field(default=32, ge=1)
    lora_alpha: float = Field(default=64.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_encoder: bool = Field(
        default=True, description="False = decoder only: no backward pass through the encoder"
    )

    learning_rate: float = Field(default=1e-4, gt=0.0)
    warmup_steps: int = Field(default=100, ge=0, description="Then linear decay to 0")
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float | None = Field(default=1.0, gt=0.0)
    batch_size: int = Field(default=2, ge=1, description="4 swapped on a 24 GB Mac mini")
    grad_accum: int = Field(default=8, ge=1)
    max_steps: int | None = Field(default=2000, ge=1, description="Optimizer steps; wins")
    epochs: float | None = Field(default=None, gt=0.0)

    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    precision: Literal["auto", "fp32", "fp16"] = Field(
        default="auto", description="auto = fp16 autocast on CUDA, fp32 elsewhere (MPS)"
    )
    gradient_checkpointing: bool = True
    num_workers: int = Field(default=2, ge=0, description="DataLoader feature workers")

    max_audio_s: float = Field(default=30.0, gt=0.0, le=30.0)
    max_label_tokens: int = Field(default=448, ge=8, le=448)
    max_train_rows: int | None = Field(default=None, ge=1, description="Seeded subset")
    max_train_hours: float | None = Field(default=None, gt=0.0, description="Seeded subset")
    valid_fraction: float = Field(
        default=0.02, ge=0.0, lt=1.0, description="Recordings held out without --valid"
    )
    valid_max_rows: int = Field(default=200, ge=1, description="Fixed, seeded subset")
    valid_batch_size: int = Field(default=8, ge=1)

    log_every: int = Field(default=10, ge=1)
    eval_every: int = Field(default=250, ge=1)
    save_every: int = Field(default=250, ge=1)
    max_wall_hours: float | None = Field(
        default=6.0, gt=0.0, description="Safety stop, summed over resumes"
    )
    seed: int = 0
    output_dir: Path = Path("models/asr_lora_whisper_small")

    @model_validator(mode="after")
    def _has_length(self) -> "AsrTrainConfig":
        if self.max_steps is None and self.epochs is None:
            raise ValueError("set max_steps or epochs")
        return self

    def batches_per_epoch(self, n_examples: int) -> int:
        if n_examples < self.batch_size:
            raise ValueError(f"{n_examples} training examples < batch_size {self.batch_size}")
        return n_examples // self.batch_size

    def total_steps(self, n_examples: int) -> int:
        if self.max_steps is not None:
            return self.max_steps
        micro = (self.epochs or 0.0) * self.batches_per_epoch(n_examples)
        return max(1, math.ceil(micro / self.grad_accum))

    def resolved_precision(self, device: str) -> Literal["fp32", "fp16"]:
        if self.precision != "auto":
            return self.precision
        return "fp16" if device == "cuda" else "fp32"

    def resume_diff(self, saved: "AsrTrainConfig") -> dict[str, tuple[object, object]]:
        """Fields that differ from the run being resumed: (saved, now)."""
        mine, theirs = self.model_dump(mode="json"), saved.model_dump(mode="json")
        return {
            k: (theirs[k], v) for k, v in mine.items() if k not in RESUME_FREE and theirs[k] != v
        }
