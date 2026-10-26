from pathlib import Path

import pytest
from pydantic import ValidationError

from codemix.config.loader import load_pipeline_config
from codemix.config.stages import HfWhisperASRConfig, MlxWhisperASRConfig


@pytest.mark.parametrize(
    ("name", "adapter"), [("asr_hf_whisper_base", None), ("asr_hf_whisper_lora", "adapter")]
)
def test_hf_whisper_configs_differ_only_by_adapter(
    repo_root: Path, name: str, adapter: str | None
) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / f"{name}.yaml")
    assert cfg.name == name
    assert isinstance(cfg.asr, HfWhisperASRConfig)
    assert cfg.asr.loop_guard and cfg.asr.language == "hi"
    assert (cfg.asr.adapter or "").endswith(adapter or "")
    assert cfg.asr.adapter is None if adapter is None else cfg.asr.adapter is not None
    assert cfg.asr.no_repeat_ngram_size == 0 and cfg.asr.num_beams == 1


def test_mlx_loop_guard_config_is_the_baseline_plus_the_guard(repo_root: Path) -> None:
    guarded = load_pipeline_config(repo_root / "configs" / "asr_mlx_loop_guard.yaml").asr
    baseline = load_pipeline_config(repo_root / "configs" / "baseline.yaml").asr
    assert isinstance(guarded, MlxWhisperASRConfig) and guarded.loop_guard
    assert guarded.model_copy(update={"loop_guard": False}) == baseline


def test_hf_whisper_budget_cannot_exceed_the_decoder() -> None:
    with pytest.raises(ValidationError):
        HfWhisperASRConfig(max_new_tokens=445)
