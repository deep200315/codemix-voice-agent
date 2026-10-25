"""Adapter-only checkpoints of an ASR LoRA run, with everything a resume needs (Task 10).

<output_dir>/checkpoint-0000500/ holds the PEFT adapter (adapter_config.json and
adapter_model.safetensors: ~14 MB for r=32 on Whisper-small's q/v projections),
trainer_state.pt (AdamW moments, LR schedule, grad scaler, RNG states) and state.json.
It is written under a temporary name and renamed, so a power cut never leaves a half-written
checkpoint for `latest_checkpoint` to pick. <output_dir>/run.json records what was trained.
"""

import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from codemix.training.asr_config import AsrTrainConfig

STATE_FILE = "state.json"
TRAINER_FILE = "trainer_state.pt"
RUN_FILE = "run.json"
_CHECKPOINT = re.compile(r"^checkpoint-(\d{7})$")


class CheckpointState(BaseModel):
    step: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    elapsed_s: float = Field(ge=0.0, description="Wall time over every segment of the run")
    saved_at: datetime


class RunMeta(BaseModel):
    config: AsrTrainConfig
    n_train: int
    n_valid: int


def checkpoint_dir(output_dir: Path, step: int) -> Path:
    return output_dir / f"checkpoint-{step:07d}"


def latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    done = [
        (int(m[1]), p)
        for p in output_dir.iterdir()
        if (m := _CHECKPOINT.match(p.name)) and (p / STATE_FILE).is_file()
    ]
    return max(done, key=lambda sp: sp[0])[1] if done else None


def _rng_state(torch: Any) -> dict[str, Any]:
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _set_rng_state(torch: Any, state: dict[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(
    output_dir: Path,
    state: CheckpointState,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    torch: Any,
) -> Path:
    final = checkpoint_dir(output_dir, state.step)
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(tmp))
    trainer = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": _rng_state(torch),
    }
    torch.save(trainer, tmp / TRAINER_FILE)
    (tmp / STATE_FILE).write_text(state.model_dump_json(indent=2), encoding="utf-8")
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final


def read_state(checkpoint: Path) -> CheckpointState:
    return CheckpointState.model_validate_json((checkpoint / STATE_FILE).read_text("utf-8"))


def restore_trainer_state(
    checkpoint: Path, *, optimizer: Any, scheduler: Any, scaler: Any, torch: Any
) -> CheckpointState:
    """Load the optimizer, schedule, scaler and RNG saved with `checkpoint`; return its state."""
    trainer = torch.load(checkpoint / TRAINER_FILE, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(trainer["optimizer"])
    scheduler.load_state_dict(trainer["scheduler"])
    if scaler is not None and trainer["scaler"] is not None:
        scaler.load_state_dict(trainer["scaler"])
    _set_rng_state(torch, trainer["rng"])
    return read_state(checkpoint)


def write_run_meta(output_dir: Path, meta: RunMeta) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RUN_FILE).write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def read_run_meta(output_dir: Path) -> RunMeta | None:
    path = output_dir / RUN_FILE
    return RunMeta.model_validate_json(path.read_text("utf-8")) if path.is_file() else None


def prepare_output_dir(output_dir: Path, meta: RunMeta, *, resume: bool) -> Path | None:
    """The checkpoint to resume from (None = a fresh run), after checking it is the same run.

    A fresh run refuses a folder that already has checkpoints instead of overwriting them.
    """
    ckpt = latest_checkpoint(output_dir)
    if not resume:
        if ckpt is not None:
            raise ValueError(f"{output_dir} has checkpoints: resume, or use another output dir")
        write_run_meta(output_dir, meta)
        return None
    saved = read_run_meta(output_dir)
    if ckpt is None or saved is None:
        raise ValueError(f"{output_dir}: no checkpoint to resume from")
    if diff := meta.config.resume_diff(saved.config):
        raise ValueError(f"config differs from the run being resumed (saved, now): {diff}")
    if (saved.n_train, saved.n_valid) != (meta.n_train, meta.n_valid):
        raise ValueError(
            f"training rows changed: {saved.n_train} train / {saved.n_valid} valid examples "
            f"then, {meta.n_train} / {meta.n_valid} now"
        )
    return ckpt
