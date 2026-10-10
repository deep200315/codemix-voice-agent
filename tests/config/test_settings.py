from pathlib import Path

import pytest

from codemix.config.settings import AppSettings


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEMIX_CONFIG_PATH", "configs/improved.yaml")
    monkeypatch.setenv("CODEMIX_LLM_API_KEY", "test-key")
    s = AppSettings(_env_file=None)
    assert s.config_path == Path("configs/improved.yaml")
    assert s.llm_api_key is not None
    assert s.llm_api_key.get_secret_value() == "test-key"
    assert "test-key" not in repr(s)


def test_defaults() -> None:
    s = AppSettings(_env_file=None)
    assert s.config_path == Path("configs/baseline.yaml")
    assert s.judge.model
