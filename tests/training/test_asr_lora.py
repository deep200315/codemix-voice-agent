from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.asr_eval import AsrManifestRow
from codemix.evals.metrics.wer import wer
from codemix.training.asr_step import lr_factor

Clips = Callable[..., list[AsrManifestRow]]


def test_lr_warms_up_then_decays_linearly_to_zero() -> None:
    lrs = [lr_factor(s, warmup=4, total=12) for s in range(12)]
    assert lrs[:4] == [0.25, 0.5, 0.75, 1.0]
    assert lrs[4] == 1.0 and lrs[8] == 0.5 and lrs[-1] == pytest.approx(1 / 8)
    assert lr_factor(12, warmup=4, total=12) == 0.0
    assert lr_factor(0, warmup=0, total=5) == 1.0


def _adapter(path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    return dict(load_file(path / "adapter_model.safetensors"))


def test_one_step_reduces_loss_on_a_fixed_batch(tiny_train_cfg: Any, asr_clips: Clips) -> None:
    import torch

    from codemix.training.asr_batches import AsrCollator, AsrDataset
    from codemix.training.asr_data import prepare_examples
    from codemix.training.asr_model import load_processor, load_trainable
    from codemix.training.asr_step import batch_loss

    cfg = tiny_train_cfg(lora_dropout=0.0)
    processor = load_processor(cfg)
    examples, _ = prepare_examples(asr_clips(2, 1), processor.tokenizer)
    torch.manual_seed(0)
    model = load_trainable(cfg, "cpu")
    dataset = AsrDataset(examples, processor.feature_extractor)
    batch = AsrCollator(model.config.decoder_start_token_id)([dataset[0], dataset[1]])
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    before = batch_loss(model, batch, "cpu", fp16=False, torch=torch)
    before.backward()
    optimizer.step()
    with torch.no_grad():
        after = batch_loss(model, batch, "cpu", fp16=False, torch=torch)
    assert float(after) < float(before.detach())


def test_run_logs_validates_checkpoints_and_saves_the_adapter(
    tiny_train_cfg: Any, asr_clips: Clips
) -> None:
    from codemix.training.asr_checkpoint import latest_checkpoint, read_state
    from codemix.training.asr_log import read_log
    from codemix.training.asr_lora import train_asr_lora

    cfg = tiny_train_cfg(eval_every=2)
    lines: list[Any] = []
    run = train_asr_lora(cfg, asr_clips(5, 2), wer_fn=wer, on_log=lines.append)
    assert (run.steps, run.total_steps, run.stop_reason) == (4, 4, "completed")
    assert run.data.kept == 8 and run.n_valid == 2  # 1 of 5 recordings held out, 2 rows
    log = read_log(cfg.output_dir / "train_log.jsonl")
    assert [p.step for p in log.train] == [1, 2, 3, 4]
    assert [v.step for v in log.valid] == [2, 4]
    assert all(v.wer is not None and v.wer >= 0 for v in log.valid)
    assert log.train[0].lr == pytest.approx(1e-2) and log.train[-1].lr < 1e-2
    assert log.train[-1].epoch == pytest.approx(4 * 2 / 4)  # 8 rows / batch 2 = 4 per epoch
    assert lines == [*log.train[:2], log.valid[0], *log.train[2:], log.valid[1]]
    ckpt = latest_checkpoint(cfg.output_dir)
    assert ckpt is not None and read_state(ckpt).step == 4
    assert sorted(p.name for p in cfg.output_dir.glob("checkpoint-*")) == [
        "checkpoint-0000002",
        "checkpoint-0000004",
    ]
    assert run.adapter_dir is not None
    assert _adapter(Path(run.adapter_dir)).keys() == _adapter(ckpt).keys()
    with pytest.raises(ValueError, match="has checkpoints"):
        train_asr_lora(cfg, asr_clips(5, 2))  # never silently overwrites a run


def test_resumed_run_matches_an_uninterrupted_one(tiny_train_cfg: Any, asr_clips: Clips) -> None:
    import torch

    from codemix.training.asr_log import read_log
    from codemix.training.asr_lora import train_asr_lora

    rows = asr_clips(5, 2)
    whole = tiny_train_cfg(output_dir=tiny_train_cfg().output_dir / "whole")
    cut = tiny_train_cfg(output_dir=tiny_train_cfg().output_dir / "cut")
    train_asr_lora(whole, rows)
    stopped = train_asr_lora(cut, rows, stop=lambda step: step == 3)
    assert (stopped.steps, stopped.stop_reason, stopped.adapter_dir) == (3, "stopped", None)
    resumed = train_asr_lora(cut, rows, resume=True)
    assert (resumed.steps, resumed.stop_reason) == (4, "completed")
    a, b = _adapter(whole.output_dir / "adapter"), _adapter(cut.output_dir / "adapter")
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=1e-7)
    log = read_log(cut.output_dir / "train_log.jsonl")
    assert [p.step for p in log.train] == [1, 2, 3, 4] and log.resumed_at == (3,)
    whole_log = read_log(whole.output_dir / "train_log.jsonl")
    assert [p.loss for p in log.train] == pytest.approx([p.loss for p in whole_log.train])


def test_resume_restores_step_optimizer_and_schedule(tiny_train_cfg: Any, asr_clips: Clips) -> None:
    import torch

    from codemix.training.asr_checkpoint import latest_checkpoint, restore_trainer_state
    from codemix.training.asr_lora import train_asr_lora
    from codemix.training.asr_model import load_trainable

    cfg = tiny_train_cfg()
    train_asr_lora(cfg, asr_clips(5, 2), stop=lambda step: step == 3)
    ckpt = latest_checkpoint(cfg.output_dir)
    assert ckpt is not None and ckpt.name == "checkpoint-0000003"
    model = load_trainable(cfg, "cpu", adapter_dir=ckpt)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
    state = restore_trainer_state(
        ckpt, optimizer=optimizer, scheduler=scheduler, scaler=None, torch=torch
    )
    assert state.step == 3 and state.total_steps == 4
    assert scheduler.last_epoch == 3
    moments = [optimizer.state[p] for p in params]
    assert all(int(m["step"]) == 3 and float(m["exp_avg"].abs().sum()) > 0 for m in moments[1::2])


def test_resume_refuses_a_different_config(tiny_train_cfg: Any, asr_clips: Clips) -> None:
    from codemix.training.asr_lora import train_asr_lora

    rows = asr_clips(5, 2)
    train_asr_lora(tiny_train_cfg(), rows, stop=lambda step: step == 1)
    with pytest.raises(ValueError, match="learning_rate"):
        train_asr_lora(tiny_train_cfg(learning_rate=1e-3), rows, resume=True)
    with pytest.raises(ValueError, match="training rows changed"):
        train_asr_lora(tiny_train_cfg(), rows[:-2], resume=True)
    train_asr_lora(tiny_train_cfg(log_every=2, eval_every=1), rows, resume=True)  # cadence is free


def test_training_refuses_rows_that_leak_into_test(tiny_train_cfg: Any, asr_clips: Clips) -> None:
    from codemix.training.asr_lora import train_asr_lora
    from codemix.training.asr_split import LeakageError

    train = asr_clips(5, 2, folder="train")
    test = [r.model_copy(update={"id": f"t{r.id}"}) for r in asr_clips(6, 1, folder="test")[4:]]
    with pytest.raises(LeakageError, match="rec4"):  # train has rec0-4, test rec4-5
        train_asr_lora(tiny_train_cfg(), train, test_rows=test)
    with pytest.raises(LeakageError, match="validation"):
        train_asr_lora(tiny_train_cfg(), train, valid_rows=train[:2])
    assert not (tiny_train_cfg().output_dir / "run.json").exists()
