"""Resuming an interrupted mlx-lm LoRA run from its last numbered checkpoint (Task 11).

mlx-lm's `resume_adapter_file` restores the LoRA weights only: the AdamW moments and the
step counter start over. So the resumed run:

- trains the remaining `total - start` steps, from the learning rate the original
  schedule had reached (`lr_at`, mlx-lm's exact warm-up + cosine), decaying to the same
  floor, after a short re-warm-up while the reset Adam moments settle;
- shuffles with a different seed (the original seed would replay epoch 1's first batches);
- writes to `<adapter_path>/resume_<start>/`, because it numbers checkpoints from its own
  step 1 and would overwrite the original run's `0000100_adapters.safetensors`, ...;
- appends to the original train.log after a marker, so parsers report global steps.
"""

import math
import re
import shutil
from pathlib import Path

from pydantic import BaseModel

from codemix.domain.training import LossPoint, TrainingLog
from codemix.training.llm_lora_mlx import LoraTrainConfig
from codemix.training.mlx_log import parse_training_log

RESUME_WARMUP = 10
_CHECKPOINT = re.compile(r"^(\d{7})_adapters\.safetensors$")
_MARKER = re.compile(r"^codemix: resumed from iteration (\d+)\s*$", re.M)


class Checkpoint(BaseModel):
    iteration: int
    path: Path


def resume_marker(iteration: int) -> str:
    return f"codemix: resumed from iteration {iteration}"


def latest_checkpoint(adapter_dir: Path) -> Checkpoint | None:
    """The highest numbered `NNNNNNN_adapters.safetensors` (not the rolling copy)."""
    if not adapter_dir.is_dir():
        return None
    found = [
        Checkpoint(iteration=int(m[1]), path=p)
        for p in adapter_dir.iterdir()
        if (m := _CHECKPOINT.match(p.name))
    ]
    return max(found, key=lambda c: c.iteration, default=None)


def lr_at(cfg: LoraTrainConfig, total: int, step: int) -> float:
    """The learning rate mlx-lm's schedule gives at optimizer `step` of a `total`-step run."""
    if cfg.lr_schedule == "constant":
        return cfg.learning_rate
    warmup = min(cfg.warmup_steps, total - 1)
    if step <= warmup:
        return cfg.learning_rate * step / warmup if warmup else cfg.learning_rate
    decay = max(total - warmup, 1)
    s = min(step - warmup - 1, decay)
    cos = 0.5 * (1.0 + math.cos(math.pi * s / decay))
    return cfg.min_learning_rate + cos * (cfg.learning_rate - cfg.min_learning_rate)


def resume_config(
    cfg: LoraTrainConfig, *, total: int, start: int, checkpoint: Path
) -> LoraTrainConfig:
    remaining = total - start
    if remaining < 1:
        raise ValueError(f"checkpoint at {start} of {total}: nothing left to train")
    return cfg.model_copy(
        update={
            "iters": remaining,
            "epochs": None,
            "learning_rate": lr_at(cfg, total, start),
            "warmup_steps": min(RESUME_WARMUP, remaining - 1),
            "seed": cfg.seed + start,
            "adapter_path": cfg.adapter_path / f"resume_{start:07d}",
            "resume_adapter_file": checkpoint,
        }
    )


def _shift(points: tuple[LossPoint, ...], offset: int) -> list[LossPoint]:
    return [p.model_copy(update={"iteration": p.iteration + offset}) for p in points]


def parse_resumed_log(text: str) -> TrainingLog:
    """One curve over every segment of a log, with the resumed steps made global."""
    cuts = [(m.start(), m.end(), int(m[1])) for m in _MARKER.finditer(text)]
    if not cuts:
        return parse_training_log(text)
    segments = [(0, text[: cuts[0][0]])]
    for i, (_, end, offset) in enumerate(cuts):
        stop = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
        segments.append((offset, text[end:stop]))
    logs = [(off, parse_training_log(seg)) for off, seg in segments]
    last = logs[-1][1]
    return last.model_copy(
        update={
            "train": tuple(p for off, log in logs for p in _shift(log.train, off)),
            "val": tuple(p for off, log in logs for p in _shift(log.val, off)),
            "checkpoints": tuple(c for _, log in logs for c in log.checkpoints),
            "truncation_warnings": sum(log.truncation_warnings for _, log in logs),
            "nan_losses": sum(log.nan_losses for _, log in logs),
            "trainable": logs[0][1].trainable or last.trainable,
        }
    )


def finalize_resume(resume_dir: Path, adapter_dir: Path) -> None:
    """Copy the resumed run's final adapter up, where eval configs point."""
    for name in ("adapters.safetensors", "adapter_config.json"):
        if (resume_dir / name).is_file():
            shutil.copy2(resume_dir / name, adapter_dir / name)
