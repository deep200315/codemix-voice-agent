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


@pytest.mark.parametrize("name", ["CODEMIX_DEEPGRAM_API_KEY", "DEEPGRAM_API_KEY"])
def test_deepgram_key_from_either_variable(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.delenv("CODEMIX_DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setenv(name, "dg-key")
    s = AppSettings(_env_file=None)
    assert s.deepgram_api_key is not None
    assert s.deepgram_api_key.get_secret_value() == "dg-key"
    assert "dg-key" not in repr(s)


def test_deepgram_key_prefixed_variable_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEMIX_DEEPGRAM_API_KEY", "prefixed")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "plain")
    key = AppSettings(_env_file=None).deepgram_api_key
    assert key is not None and key.get_secret_value() == "prefixed"


def test_deepgram_key_from_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("CODEMIX_DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("DEEPGRAM_API_KEY=from-dotenv\n", encoding="utf-8")
    key = AppSettings(_env_file=env).deepgram_api_key
    assert key is not None and key.get_secret_value() == "from-dotenv"
    assert AppSettings(_env_file=None).deepgram_api_key is None
