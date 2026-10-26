"""One optimizer step of the Whisper LoRA loop: loss, AdamW, linear schedule, AMP (Task 10).

fp16 autocast with a grad scaler on CUDA only; MPS and CPU train in fp32.
"""

import contextlib
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

from codemix.training.asr_config import AsrTrainConfig


def lr_factor(step: int, *, warmup: int, total: int) -> float:
    """LR multiplier for 0-based optimizer step `step`: linear warm-up, then decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


@dataclass
class Optim:
    params: list[Any]
    optimizer: Any
    scheduler: Any
    scaler: Any  # torch.amp.GradScaler with fp16, else None

    def state_parts(self) -> dict[str, Any]:
        """What a checkpoint saves and a resume restores."""
        return {"optimizer": self.optimizer, "scheduler": self.scheduler, "scaler": self.scaler}


@dataclass(frozen=True)
class StepResult:
    loss: float  # mean over the step's micro-batches
    lr: float  # the learning rate the step used
    seconds: float


def build_optim(model: Any, cfg: AsrTrainConfig, total: int, *, fp16: bool, torch: Any) -> Optim:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    schedule = partial(lr_factor, warmup=cfg.warmup_steps, total=total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda") if fp16 else None
    return Optim(params=params, optimizer=optimizer, scheduler=scheduler, scaler=scaler)


def batch_loss(model: Any, batch: dict[str, Any], device: str, *, fp16: bool, torch: Any) -> Any:
    amp = torch.autocast("cuda", dtype=torch.float16) if fp16 else contextlib.nullcontext()
    with amp:
        out = model(
            input_features=batch["input_features"].to(device),
            labels=batch["labels"].to(device),
            use_cache=False,
        )
    return out.loss


def train_step(
    model: Any,
    batches: Iterator[dict[str, Any]],
    optim: Optim,
    cfg: AsrTrainConfig,
    device: str,
    *,
    fp16: bool,
    torch: Any,
) -> StepResult:
    """`grad_accum` micro-batches, gradient clipping, one AdamW step, one schedule step."""
    t0, loss_sum = time.perf_counter(), 0.0
    scaler = optim.scaler
    for _ in range(cfg.grad_accum):
        loss = batch_loss(model, next(batches), device, fp16=fp16, torch=torch) / cfg.grad_accum
        (scaler.scale(loss) if scaler is not None else loss).backward()
        loss_sum += float(loss.detach())
    lr = float(optim.optimizer.param_groups[0]["lr"])
    if scaler is not None:
        scaler.unscale_(optim.optimizer)
    if cfg.max_grad_norm:
        torch.nn.utils.clip_grad_norm_(optim.params, cfg.max_grad_norm)
    if scaler is not None:
        scaler.step(optim.optimizer)
        scaler.update()
    else:
        optim.optimizer.step()
    optim.optimizer.zero_grad(set_to_none=True)
    optim.scheduler.step()
    return StepResult(loss=loss_sum, lr=lr, seconds=time.perf_counter() - t0)
