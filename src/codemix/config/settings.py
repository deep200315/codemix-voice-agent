from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class JudgeSettings(BaseModel):
    """Pinned judge, recorded with every result (plan.md §7.4)."""

    model: str = "claude-sonnet-5-5"
    prompt_version: str = "v1"
    min_kappa: float = 0.6


class AppSettings(BaseSettings):
    """Runtime settings from env (`CODEMIX_*`, nested with `__`) and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="CODEMIX_", env_file=".env", env_nested_delimiter="__", extra="ignore"
    )

    config_path: Path = Path("configs/baseline.yaml")
    scenarios_dir: Path = Path("scenarios")
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    registry_dir: Path = Path("data/registry")  # file-based model registry (plan.md §8.2)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    llm_api_key: SecretStr | None = None
    otel_endpoint: str | None = None
    trace_jsonl: Path = Path("results/traces.jsonl")
    traffic_dir: Path = Path("data/traffic/server")  # served turns + clips (apps/turn_log.py)
    judge: JudgeSettings = JudgeSettings()


@lru_cache
def get_settings() -> AppSettings:
    return AppSettings()
