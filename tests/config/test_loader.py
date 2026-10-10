from pathlib import Path

import pytest

from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario
from codemix.config.stages import MlxWhisperASRConfig
from codemix.domain.enums import Action


@pytest.mark.parametrize("name", ["baseline", "improved", "stub"])
def test_shipped_configs_load(repo_root: Path, name: str) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / f"{name}.yaml")
    assert cfg.name == name


def test_improved_uses_lora_whisper(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "improved.yaml")
    assert isinstance(cfg.asr, MlxWhisperASRConfig)
    assert cfg.asr.adapter is not None


def test_unknown_kind_is_rejected(tmp_path: Path, repo_root: Path) -> None:
    text = (repo_root / "configs" / "stub.yaml").read_text()
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("kind: stub", "kind: wav2vec", 1))
    with pytest.raises(ConfigError, match=r"bad\.yaml"):
        load_pipeline_config(bad)


def test_missing_file_is_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_pipeline_config(tmp_path / "nope.yaml")


def test_scenario_loads(repo_root: Path) -> None:
    scenario = load_scenario("collections", repo_root / "scenarios")
    assert Action.ESCALATE_HUMAN in scenario.allowed_actions
    assert scenario.escalation.angry_turns_to_human == 3
