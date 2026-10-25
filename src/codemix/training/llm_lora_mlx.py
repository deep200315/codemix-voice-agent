"""QLoRA fine-tuning of the dialogue LLM with mlx-lm on Apple Silicon (Task 11).

A 4-bit base model (mlx-community/*-4bit) makes mlx-lm's LoRA a QLoRA. This module only
writes mlx-lm's YAML config and runs `python -m mlx_lm lora --config ...` in a
subprocess, so nothing here imports mlx. Keys follow mlx-lm 0.32 (`mlx_lm/lora.py`
CONFIG_DEFAULTS): there is no `epochs`, so epochs become `iters`, and LoRA strength is
`lora_parameters.scale` (applied as-is, unlike PEFT's alpha / rank).
"""

import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from codemix.config.base import ConfigModel
from codemix.domain.training import TrainingLog
from codemix.training.mlx_log import parse_training_log

Runner = Callable[..., "subprocess.CompletedProcess[Any]"]


class LoraTrainConfig(ConfigModel):
    name: str = "llm_lora_mlx"
    model: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    rank: int = Field(default=16, ge=1)
    alpha: float = Field(default=32.0, gt=0.0, description="PEFT-style; scale = alpha / rank")
    scale: float | None = Field(default=None, gt=0.0, description="Overrides alpha / rank")
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    num_layers: int = Field(default=16, ge=-1, description="Last N blocks get LoRA; -1 = all")
    lora_keys: tuple[str, ...] | None = Field(
        default=None, description="Module paths, e.g. self_attn.q_proj; None = every linear"
    )
    optimizer: Literal["adam", "adamw"] = "adamw"
    weight_decay: float = Field(default=0.01, ge=0.0, description="adamw only")
    learning_rate: float = Field(default=1e-4, gt=0.0)
    lr_schedule: Literal["constant", "cosine"] = "cosine"
    warmup_steps: int = Field(default=50, ge=0)
    min_learning_rate: float = Field(default=1e-6, ge=0.0)
    epochs: float | None = Field(default=2.0, gt=0.0)
    iters: int | None = Field(default=None, ge=1, description="Overrides epochs")
    batch_size: int = Field(default=4, ge=1)
    grad_accumulation_steps: int = Field(default=1, ge=1)
    max_seq_length: int = Field(default=2048, ge=64)
    mask_prompt: bool = Field(default=True, description="Loss on the reply only")
    grad_checkpoint: bool = True
    seed: int = 0
    steps_per_report: int = Field(default=10, ge=1)
    steps_per_eval: int = Field(default=100, ge=1)
    val_batches: int = Field(default=-1, ge=-1, description="-1 = the whole valid split")
    save_every: int = Field(default=100, ge=1)
    test: bool = Field(default=True, description="Report test loss/ppl after training")
    test_batches: int = Field(default=-1, ge=-1)
    adapter_path: Path = Path("models/llm_lora_mlx/collections")
    resume_adapter_file: Path | None = Field(
        default=None, description="LoRA weights to start from (see training/lora_resume.py)"
    )

    @model_validator(mode="after")
    def _has_length(self) -> "LoraTrainConfig":
        if self.epochs is None and self.iters is None:
            raise ValueError("set epochs or iters")
        return self

    @property
    def lora_scale(self) -> float:
        return self.scale if self.scale is not None else self.alpha / self.rank

    @property
    def mlx_config_path(self) -> Path:
        return self.adapter_path / "mlx_lora.yaml"


def count_examples(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def total_iters(cfg: LoraTrainConfig, n_train: int) -> int:
    """mlx-lm drops the last partial batch, so one epoch is n_train // batch_size steps."""
    if cfg.iters is not None:
        return cfg.iters
    per_epoch = n_train // cfg.batch_size
    if per_epoch < 1:
        raise ValueError(f"{n_train} train examples < batch_size {cfg.batch_size}")
    return max(1, math.ceil((cfg.epochs or 0.0) * per_epoch))


def _schedule(cfg: LoraTrainConfig, iters: int) -> dict[str, Any] | None:
    if cfg.lr_schedule == "constant":
        return None
    warmup = min(cfg.warmup_steps, iters - 1)
    args = [cfg.learning_rate, max(iters - warmup, 1), cfg.min_learning_rate]
    return {"name": "cosine_decay", "arguments": args, "warmup": warmup, "warmup_init": 0.0}


def to_mlx_lora_yaml(cfg: LoraTrainConfig, data_dir: str | Path) -> dict[str, Any]:
    """The dict for `mlx_lm lora --config`; `data_dir` holds {train,valid,test}.jsonl."""
    data_dir = Path(data_dir)
    iters = total_iters(cfg, 0 if cfg.iters else count_examples(data_dir / "train.jsonl"))
    lora: dict[str, Any] = {"rank": cfg.rank, "scale": cfg.lora_scale, "dropout": cfg.dropout}
    if cfg.lora_keys is not None:
        lora["keys"] = list(cfg.lora_keys)
    return {
        "model": cfg.model,
        "train": True,
        "test": cfg.test,
        "fine_tune_type": "lora",
        "data": str(data_dir),
        "seed": cfg.seed,
        "num_layers": cfg.num_layers,
        "batch_size": cfg.batch_size,
        "iters": iters,
        "val_batches": cfg.val_batches,
        "test_batches": cfg.test_batches,
        "learning_rate": cfg.learning_rate,
        "lr_schedule": _schedule(cfg, iters),
        "optimizer": cfg.optimizer,
        "optimizer_config": {"adamw": {"weight_decay": cfg.weight_decay}},
        "steps_per_report": cfg.steps_per_report,
        "steps_per_eval": cfg.steps_per_eval,
        "save_every": cfg.save_every,
        "adapter_path": str(cfg.adapter_path),
        "max_seq_length": cfg.max_seq_length,
        "mask_prompt": cfg.mask_prompt,
        "grad_checkpoint": cfg.grad_checkpoint,
        "grad_accumulation_steps": cfg.grad_accumulation_steps,
        "lora_parameters": lora,
        **(
            {"resume_adapter_file": str(cfg.resume_adapter_file)} if cfg.resume_adapter_file else {}
        ),
    }


def write_mlx_lora_yaml(cfg: LoraTrainConfig, data_dir: str | Path) -> Path:
    path = cfg.mlx_config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(to_mlx_lora_yaml(cfg, data_dir), sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8")
    return path


def train_command(cfg: LoraTrainConfig, data_dir: str | Path) -> list[str]:
    """`data_dir` is baked into the YAML that `write_mlx_lora_yaml` writes."""
    return [sys.executable, "-m", "mlx_lm", "lora", "--config", str(cfg.mlx_config_path)]


def run_training(
    cfg: LoraTrainConfig,
    data_dir: str | Path,
    *,
    runner: Runner = subprocess.run,
    log_path: str | Path | None = None,
    resume_from: int | None = None,
) -> TrainingLog:
    """Write the YAML, run mlx-lm with its output streamed to `log_path`, parse the log.

    With `resume_from`, the log is appended to after a marker and parsed with global steps.
    """
    write_mlx_lora_yaml(cfg, data_dir)
    cmd = train_command(cfg, data_dir)
    log = Path(log_path) if log_path is not None else cfg.adapter_path / "train.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    t0 = time.perf_counter()
    with log.open("a" if resume_from is not None else "w", encoding="utf-8") as f:
        if resume_from is not None:
            from codemix.training.lora_resume import resume_marker

            f.write(f"\n{resume_marker(resume_from)}\n")
            f.flush()
        proc = runner(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    text = log.read_text(encoding="utf-8", errors="replace")
    if resume_from is not None:
        from codemix.training.lora_resume import parse_resumed_log

        parsed = parse_resumed_log(text)
    else:
        parsed = parse_training_log(text)
    return parsed.model_copy(
        update={
            "command": tuple(cmd),
            "log_path": str(log),
            "returncode": proc.returncode,
            "wall_s": time.perf_counter() - t0,
        }
    )
