import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from codemix.config.loader import load_yaml
from codemix.training.llm_lora_mlx import (
    LoraTrainConfig,
    run_training,
    to_mlx_lora_yaml,
    total_iters,
    train_command,
    write_mlx_lora_yaml,
)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "sft"
    data.mkdir()
    (data / "train.jsonl").write_text('{"messages": []}\n' * 101, encoding="utf-8")
    return data


@pytest.fixture
def cfg(tmp_path: Path) -> LoraTrainConfig:
    return LoraTrainConfig(adapter_path=tmp_path / "adapter")


def test_epochs_become_iters(cfg: LoraTrainConfig) -> None:
    assert total_iters(cfg, 101) == 50  # 2 epochs x (101 // 4) full batches
    assert total_iters(cfg.model_copy(update={"epochs": 2.5}), 101) == 63
    assert total_iters(cfg.model_copy(update={"iters": 7}), 101) == 7
    with pytest.raises(ValueError, match="batch_size"):
        total_iters(cfg, 3)


def test_mlx_yaml_uses_mlx_lm_keys(cfg: LoraTrainConfig, data_dir: Path) -> None:
    out = to_mlx_lora_yaml(cfg, data_dir)
    assert out["model"] == "mlx-community/Qwen2.5-3B-Instruct-4bit"
    assert out["data"] == str(data_dir) and out["iters"] == 50
    assert out["train"] is True and out["mask_prompt"] is True and out["grad_checkpoint"] is True
    assert out["lora_parameters"] == {"rank": 16, "scale": 2.0, "dropout": 0.05}
    assert out["adapter_path"] == str(cfg.adapter_path)
    assert out["lr_schedule"] == {
        "name": "cosine_decay",
        "arguments": [1e-4, 1, 1e-6],
        "warmup": 49,  # clamped below iters
        "warmup_init": 0.0,
    }
    short = to_mlx_lora_yaml(cfg.model_copy(update={"warmup_steps": 10}), data_dir)
    assert short["lr_schedule"]["arguments"] == [1e-4, 40, 1e-6]
    constant = to_mlx_lora_yaml(cfg.model_copy(update={"lr_schedule": "constant"}), data_dir)
    assert constant["lr_schedule"] is None
    keyed = cfg.model_copy(update={"lora_keys": ("self_attn.q_proj",), "scale": 8.0})
    assert to_mlx_lora_yaml(keyed, data_dir)["lora_parameters"]["keys"] == ["self_attn.q_proj"]
    assert to_mlx_lora_yaml(keyed, data_dir)["lora_parameters"]["scale"] == 8.0


def test_yaml_keys_are_known_to_installed_mlx_lm(cfg: LoraTrainConfig, data_dir: Path) -> None:
    lora = pytest.importorskip("mlx_lm.lora")
    assert set(to_mlx_lora_yaml(cfg, data_dir)) <= set(lora.CONFIG_DEFAULTS)


def test_written_yaml_round_trips(cfg: LoraTrainConfig, data_dir: Path) -> None:
    path = write_mlx_lora_yaml(cfg, data_dir)
    assert path == cfg.adapter_path / "mlx_lora.yaml"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == to_mlx_lora_yaml(cfg, data_dir)


def test_train_command(cfg: LoraTrainConfig, data_dir: Path) -> None:
    assert train_command(cfg, data_dir) == [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--config",
        str(cfg.adapter_path / "mlx_lora.yaml"),
    ]


def test_run_training_streams_the_log_and_parses_it(cfg: LoraTrainConfig, data_dir: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[Any]:
        seen["cmd"], seen["kw"] = cmd, kw
        kw["stdout"].write("Iter 1: Val loss 2.000, Val took 1.0s\nIter 10: Train loss 1.500\n")
        return subprocess.CompletedProcess(cmd, 0)

    log = run_training(cfg, data_dir, runner=fake_run)
    assert seen["cmd"] == train_command(cfg, data_dir)
    assert seen["kw"]["stderr"] is subprocess.STDOUT and seen["kw"]["env"]["PYTHONUNBUFFERED"]
    assert log.returncode == 0 and log.command == tuple(seen["cmd"])
    assert [p.loss for p in log.val] == [2.0] and [p.loss for p in log.train] == [1.5]
    assert Path(log.log_path).read_text(encoding="utf-8").startswith("Iter 1")
    assert cfg.mlx_config_path.is_file()


def test_repo_config_loads(repo_root: Path) -> None:
    cfg = load_yaml(repo_root / "configs" / "train" / "llm_lora_mlx.yaml", LoraTrainConfig)
    assert cfg.rank == 16 and cfg.mask_prompt and cfg.epochs


def test_config_needs_a_length_and_rejects_typos() -> None:
    with pytest.raises(ValidationError):
        LoraTrainConfig(epochs=None, iters=None)
    with pytest.raises(ValidationError):
        LoraTrainConfig(rnak=8)  # type: ignore[call-arg]
