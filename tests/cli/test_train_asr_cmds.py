from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings
from codemix.data.manifest import write_manifest
from codemix.domain.asr_eval import AsrManifestRow

Clips = Callable[..., list[AsrManifestRow]]


@pytest.fixture
def setup(tiny_whisper: Path, asr_clips: Clips, tmp_path: Path) -> dict[str, Path]:
    cfg = {
        "base_model": str(tiny_whisper), "lora_r": 4, "batch_size": 2, "grad_accum": 1,
        "max_steps": 2, "warmup_steps": 0, "device": "cpu", "num_workers": 0,
        "valid_fraction": 0.25, "valid_max_rows": 2, "output_dir": str(tmp_path / "run"),
    }  # fmt: skip
    config = tmp_path / "asr_lora.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    train = write_manifest(asr_clips(4, 2, folder="train"), tmp_path / "m" / "train.jsonl")
    test = asr_clips(5, 1, folder="test")[3:]  # rec3.wav is also a training recording
    leaky = write_manifest(test, tmp_path / "m" / "test_leaky.jsonl")
    clean = write_manifest(test[1:], tmp_path / "m" / "test.jsonl")
    return {"config": config, "train": train, "leaky": leaky, "clean": clean, "tmp": tmp_path}


def _train(p: dict[str, Path], *extra: str) -> Any:
    args = ["train-asr", "--config", str(p["config"]), "--train", str(p["train"]), *extra]
    return CliRunner().invoke(app, args)


def test_train_then_merge(setup: dict[str, Path]) -> None:
    result = _train(setup, "--test-manifest", str(setup["clean"]))
    assert result.exit_code == 0, result.output
    assert "completed at step 2/2" in result.output
    assert "valid @ 2" in result.output
    assert list(get_settings().results_dir.rglob("train_asr_lora_whisper_small.json"))
    adapter = setup["tmp"] / "run" / "adapter"
    assert (adapter / "adapter_model.safetensors").is_file()
    merged = CliRunner().invoke(app, ["merge-asr", str(adapter), str(setup["tmp"] / "merged")])
    assert merged.exit_code == 0, merged.output
    assert (setup["tmp"] / "merged" / "model.safetensors").is_file()


def test_smoke_run_overrides_steps_and_folder(setup: dict[str, Path]) -> None:
    out = setup["tmp"] / "smoke"
    missing = setup["tmp"] / "no_test_manifest.jsonl"  # not the repo's data/: it may exist
    result = _train(
        setup, "--max-steps", "1", "--output-dir", str(out), "--test-manifest", str(missing)
    )
    assert result.exit_code == 0, result.output
    assert "leakage NOT checked" in result.output
    assert "completed at step 1/1" in result.output
    assert not list(get_settings().results_dir.rglob("*.json"))  # smoke runs stay out of results/
    assert (out / "checkpoint-0000001").is_dir()


def test_leaky_training_manifest_is_refused(setup: dict[str, Path]) -> None:
    result = _train(setup, "--test-manifest", str(setup["leaky"]))
    assert result.exit_code == 1
    assert "rec3" in result.output and "test rows" in result.output
    assert not (setup["tmp"] / "run").exists()


def test_missing_manifest_and_adapter_explain_themselves(setup: dict[str, Path]) -> None:
    missing = _train({**setup, "train": setup["tmp"] / "nope.jsonl"})
    assert missing.exit_code == 1 and "prep-mucs" in missing.output
    merge = CliRunner().invoke(app, ["merge-asr", str(setup["tmp"]), str(setup["tmp"] / "x")])
    assert merge.exit_code == 1 and "adapter_config.json" in merge.output


def test_ctrl_c_asks_the_loop_to_checkpoint_and_stop(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal

    from codemix.domain.asr_training import AsrDataStats, AsrTrainRun
    from codemix.training import asr_lora

    def fake_train(cfg: Any, rows: Any, *, stop: Callable[[int], bool], **kw: Any) -> AsrTrainRun:
        assert not stop(1)
        os.kill(os.getpid(), signal.SIGINT)  # no KeyboardInterrupt: the CLI's handler takes it
        assert stop(2)
        return AsrTrainRun(
            name=cfg.name, base_model=cfg.base_model, output_dir="run", adapter_dir=None,
            last_checkpoint="run/checkpoint-0000002", steps=2, total_steps=9,
            stop_reason="stopped", wall_s=1.0, data=AsrDataStats(rows=8, kept=8), n_valid=2,
            final_train_loss=1.0, best_valid=None, log_path="run/train_log.jsonl",
        )  # fmt: skip

    monkeypatch.setattr(asr_lora, "train_asr_lora", fake_train)
    result = _train(setup)
    assert result.exit_code == 0, result.output
    assert "Ctrl-C" in result.output and "stopped at step 2/9" in result.output
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
