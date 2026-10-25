import math
import subprocess
from pathlib import Path
from typing import Any

import pytest

from codemix.training.llm_lora_mlx import LoraTrainConfig, run_training, to_mlx_lora_yaml
from codemix.training.lora_resume import (
    RESUME_WARMUP,
    finalize_resume,
    latest_checkpoint,
    lr_at,
    parse_resumed_log,
    resume_config,
    resume_marker,
)

CFG = LoraTrainConfig(iters=968, warmup_steps=50, learning_rate=1e-4, min_learning_rate=1e-6)


def test_latest_checkpoint_ignores_the_unnumbered_copy(tmp_path: Path) -> None:
    for name in (
        "0000100_adapters.safetensors",
        "0000700_adapters.safetensors",
        "adapters.safetensors",
    ):
        (tmp_path / name).write_bytes(b"x")
    ckpt = latest_checkpoint(tmp_path)
    assert ckpt is not None and ckpt.iteration == 700
    assert ckpt.path.name == "0000700_adapters.safetensors"
    assert latest_checkpoint(tmp_path / "missing") is None


def test_lr_follows_warmup_then_cosine() -> None:
    assert lr_at(CFG, 968, 0) == 0.0
    assert lr_at(CFG, 968, 50) == pytest.approx(1e-4)
    # mlx-lm joins warm-up and cosine at W + 1, so the cosine sees step - W - 1.
    t = (700 - 51) / (968 - 50)
    assert lr_at(CFG, 968, 700) == pytest.approx(
        1e-6 + 0.5 * (1e-4 - 1e-6) * (1 + math.cos(math.pi * t))
    )
    assert lr_at(CFG, 968, 968) == pytest.approx(1e-6, abs=1e-9)


def test_resume_config_continues_the_schedule(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "0000700_adapters.safetensors"
    cfg = CFG.model_copy(update={"adapter_path": tmp_path})
    resumed = resume_config(cfg, total=968, start=700, checkpoint=ckpt_path)
    assert resumed.iters == 268
    assert resumed.adapter_path == tmp_path / "resume_0000700"
    assert resumed.resume_adapter_file == ckpt_path
    assert resumed.learning_rate == pytest.approx(lr_at(cfg, 968, 700))
    assert resumed.warmup_steps == RESUME_WARMUP
    assert resumed.min_learning_rate == cfg.min_learning_rate
    assert resumed.seed != cfg.seed  # a fresh shuffle, not epoch 1's first batches again
    yaml = to_mlx_lora_yaml(resumed, tmp_path)
    assert yaml["resume_adapter_file"] == str(ckpt_path)
    assert yaml["iters"] == 268


def test_resume_needs_steps_left(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nothing left"):
        resume_config(CFG, total=968, start=968, checkpoint=tmp_path / "x")


ORIGINAL = "\n".join(
    [
        "     1    val 3.247    170.35s",
        "   700    val 1.025    170.03s",
        "   700    0.708 ▼       44    265.2k",
    ]
)
RESUMED = "\n".join(
    [
        "   100    0.650 ▼       44     37.0k",
        "   100    val 1.010    170.00s",
        "Test loss 1.001, Test ppl 2.721.",
    ]
)


def test_resumed_log_uses_global_iterations() -> None:
    log = parse_resumed_log(ORIGINAL + "\n" + resume_marker(700) + "\n" + RESUMED)
    assert [p.iteration for p in log.val] == [1, 700, 800]
    assert [p.iteration for p in log.train] == [700, 800]
    assert log.test_loss == pytest.approx(1.001)
    assert parse_resumed_log(ORIGINAL).val[-1].iteration == 700  # no marker: unchanged


def test_run_training_appends_with_a_marker(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(ORIGINAL + "\n", encoding="utf-8")
    cfg = resume_config(
        CFG.model_copy(update={"adapter_path": tmp_path}),
        total=968,
        start=700,
        checkpoint=tmp_path / "0000700_adapters.safetensors",
    )

    def runner(cmd: list[str], *, stdout: Any, **kw: Any) -> "subprocess.CompletedProcess[Any]":
        stdout.write(RESUMED + "\n")
        return subprocess.CompletedProcess(cmd, 0)

    result = run_training(cfg, tmp_path, runner=runner, log_path=log, resume_from=700)
    text = log.read_text(encoding="utf-8")
    assert text.startswith(ORIGINAL) and resume_marker(700) in text
    assert [p.iteration for p in result.val] == [1, 700, 800]


def test_finalize_copies_the_final_adapter_up(tmp_path: Path) -> None:
    sub = tmp_path / "resume_0000700"
    sub.mkdir()
    (sub / "adapters.safetensors").write_bytes(b"final")
    (sub / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapters.safetensors").write_bytes(b"step700")
    finalize_resume(sub, tmp_path)
    assert (tmp_path / "adapters.safetensors").read_bytes() == b"final"
    assert (tmp_path / "adapter_config.json").read_text(encoding="utf-8") == "{}"
