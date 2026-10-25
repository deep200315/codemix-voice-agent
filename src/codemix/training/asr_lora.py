"""LoRA fine-tune of Whisper on code-mixed Hindi-English (Task 10): a plain PyTorch loop.

Easier to control on MPS than Seq2SeqTrainer (fp32, no accelerate), and small enough to test
with a tiny random Whisper. Rows come in already read and WER comes in as `wer_fn`: training
may not import evals (independent layers). Writes to `cfg.output_dir`:

- train_log.jsonl, one `AsrLogLine` per line (asr_log.py);
- checkpoint-NNNNNNN/ every `save_every` steps: adapter, AdamW state, schedule, RNG. A resume
  continues from the latest in the same batch order, so it matches an uninterrupted run;
- adapter/ (the final adapter, unless stopped early) and run_summary.json.
"""

import importlib
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from typing import Any

from codemix.components.tts.parler_backend import pick_device
from codemix.domain.asr_eval import AsrManifestRow
from codemix.domain.asr_training import (
    AsrResumeMark,
    AsrTrainRun,
    AsrTrainStep,
    AsrValidPoint,
    StopReason,
)
from codemix.training.asr_batches import AsrCollator, AsrDataset, micro_batches
from codemix.training.asr_checkpoint import (
    CheckpointState,
    RunMeta,
    prepare_output_dir,
    restore_trainer_state,
    save_checkpoint,
)
from codemix.training.asr_config import AsrTrainConfig
from codemix.training.asr_data import prepare_examples
from codemix.training.asr_log import append_log, read_log, window_line
from codemix.training.asr_model import load_processor, load_trainable
from codemix.training.asr_split import train_and_valid
from codemix.training.asr_step import build_optim, train_step
from codemix.training.asr_valid import WerFn, validate

LOG_FILE = "train_log.jsonl"
ADAPTER_DIR = "adapter"
SUMMARY_FILE = "run_summary.json"
LogFn = Callable[[AsrTrainStep | AsrValidPoint], None]
StopFn = Callable[[int], bool]
Rows = Sequence[AsrManifestRow]


def _stop_reason(
    cfg: AsrTrainConfig, step: int, total: int, elapsed_s: float, stop: StopFn | None
) -> StopReason | None:
    if step >= total:
        return "completed"
    if cfg.max_wall_hours is not None and elapsed_s >= cfg.max_wall_hours * 3600:
        return "max_wall_hours"
    if stop is not None and stop(step):
        return "stopped"
    return None


def train_asr_lora(
    cfg: AsrTrainConfig,
    train_rows: Rows,
    *,
    valid_rows: Rows | None = None,
    test_rows: Rows | None = None,
    wer_fn: WerFn | None = None,
    resume: bool = False,
    stop: StopFn | None = None,
    on_log: LogFn | None = None,
) -> AsrTrainRun:
    """Train or `resume`; validation defaults to held-out recordings of `train_rows`.

    `test_rows` are only checked for shared recordings. `stop(step)` returning True (the CLI
    wires it to Ctrl-C) ends the run after saving a checkpoint to resume from.
    """
    t0 = time.perf_counter()
    torch: Any = importlib.import_module("torch")
    train_rows, valid_rows = train_and_valid(
        train_rows, valid_rows, test_rows, valid_fraction=cfg.valid_fraction, seed=cfg.seed
    )
    processor = load_processor(cfg)
    prepare = partial(
        prepare_examples,
        tokenizer=processor.tokenizer,
        max_audio_s=cfg.max_audio_s,
        max_label_tokens=cfg.max_label_tokens,
        seed=cfg.seed,
    )
    train_set, stats = prepare(
        train_rows, max_rows=cfg.max_train_rows, max_hours=cfg.max_train_hours
    )
    valid_set, _ = prepare(valid_rows, max_rows=cfg.valid_max_rows)
    total, per_epoch = cfg.total_steps(len(train_set)), cfg.batches_per_epoch(len(train_set))
    meta = RunMeta(config=cfg, n_train=len(train_set), n_valid=len(valid_set))
    ckpt = prepare_output_dir(cfg.output_dir, meta, resume=resume)

    device = pick_device(cfg.device, torch)
    fp16 = cfg.resolved_precision(device) == "fp16"
    torch.manual_seed(cfg.seed)
    model = load_trainable(cfg, device, adapter_dir=ckpt)
    optim = build_optim(model, cfg, total, fp16=fp16, torch=torch)
    log_path = cfg.output_dir / LOG_FILE
    start = CheckpointState(step=0, total_steps=total, elapsed_s=0.0, saved_at=datetime.now(UTC))
    if ckpt is not None:
        start = restore_trainer_state(ckpt, **optim.state_parts(), torch=torch)
        append_log(log_path, AsrResumeMark(step=start.step))

    def emit(line: AsrTrainStep | AsrValidPoint) -> None:
        append_log(log_path, line)
        if on_log is not None:
            on_log(line)

    def elapsed() -> float:
        return start.elapsed_s + time.perf_counter() - t0

    collator = AsrCollator(int(model.config.decoder_start_token_id))
    valid = AsrDataset(valid_set, processor.feature_extractor)
    batches = micro_batches(
        AsrDataset(train_set, processor.feature_extractor),
        collator,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        start=start.step * cfg.grad_accum,
        num_workers=cfg.num_workers,
    )
    step, last_ckpt, window = start.step, ckpt, []
    reason: StopReason | None = "completed" if step >= total else None
    model.train()
    while reason is None:
        window.append(train_step(model, batches, optim, cfg, device, fp16=fp16, torch=torch))
        step += 1
        if step % cfg.log_every == 0 or step == total:
            epoch = step * cfg.grad_accum / per_epoch
            emit(window_line(step, window, epoch=epoch, elapsed_s=elapsed()))
            window = []
        reason = _stop_reason(cfg, step, total, elapsed(), stop)
        if len(valid) and (step % cfg.eval_every == 0 or reason in ("completed", "max_wall_hours")):
            point = validate(
                model, processor, valid, collator, step=step, cfg=cfg, device=device, wer_fn=wer_fn
            )
            emit(point)
        if step % cfg.save_every == 0 or reason is not None:
            state = CheckpointState(
                step=step, total_steps=total, elapsed_s=elapsed(), saved_at=datetime.now(UTC)
            )
            last_ckpt = save_checkpoint(
                cfg.output_dir, state, model=model, **optim.state_parts(), torch=torch
            )

    adapter = None
    if reason != "stopped":
        adapter = cfg.output_dir / ADAPTER_DIR
        model.save_pretrained(str(adapter))
    log = read_log(log_path) if log_path.is_file() else None
    run = AsrTrainRun(
        name=cfg.name,
        base_model=cfg.base_model,
        output_dir=str(cfg.output_dir),
        adapter_dir=str(adapter) if adapter else None,
        last_checkpoint=str(last_ckpt) if last_ckpt else None,
        steps=step,
        total_steps=total,
        stop_reason=reason,
        wall_s=time.perf_counter() - t0,
        data=stats,
        n_valid=len(valid_set),
        final_train_loss=log.train[-1].loss if log and log.train else None,
        best_valid=log.best_valid if log else None,
        log_path=str(log_path),
    )
    (cfg.output_dir / SUMMARY_FILE).write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return run
