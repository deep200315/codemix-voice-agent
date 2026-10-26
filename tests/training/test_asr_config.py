from pathlib import Path

import pytest
from pydantic import ValidationError

from codemix.config.loader import load_yaml
from codemix.training.asr_config import AsrTrainConfig


def test_train_config_follows_the_plan(repo_root: Path) -> None:
    cfg = load_yaml(repo_root / "configs" / "train" / "asr_lora_whisper_small.yaml", AsrTrainConfig)
    assert cfg == AsrTrainConfig()  # the YAML spells out the defaults
    assert (cfg.base_model, cfg.lora_r, cfg.lora_alpha) == ("openai/whisper-small", 32, 64.0)
    assert cfg.target_modules == ("q_proj", "v_proj") and cfg.learning_rate == 1e-4
    assert cfg.resolved_precision("mps") == "fp32" and cfg.resolved_precision("cuda") == "fp16"
    assert cfg.max_wall_hours == 6.0


def test_train_config_length_and_resume_rules() -> None:
    with pytest.raises(ValidationError, match="max_steps or epochs"):
        AsrTrainConfig(max_steps=None)
    by_epochs = AsrTrainConfig(max_steps=None, epochs=1.5, batch_size=4, grad_accum=4)
    assert by_epochs.total_steps(1000) == 94  # ceil(1.5 * 250 / 4)
    with pytest.raises(ValueError, match="batch_size"):
        AsrTrainConfig().batches_per_epoch(1)  # fewer rows than one batch (default 2)
    base = AsrTrainConfig()
    assert base.resume_diff(base.model_copy(update={"eval_every": 5, "device": "cpu"})) == {}
    assert base.resume_diff(base.model_copy(update={"lora_r": 8})) == {"lora_r": (8, 32)}
