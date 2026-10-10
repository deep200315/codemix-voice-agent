from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from codemix.config.pipeline import PipelineConfig
from codemix.config.scenario import ScenarioConfig

M = TypeVar("M", bound=BaseModel)


class ConfigError(ValueError):
    """A config file is missing, not valid YAML, or fails validation."""


def load_yaml(path: str | Path, model: type[M]) -> M:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"{path}: cannot read ({e.strerror})") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    try:
        return model.model_validate(data or {})
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    return load_yaml(path, PipelineConfig)


def load_scenario(name: str, scenarios_dir: str | Path = "scenarios") -> ScenarioConfig:
    root = Path(scenarios_dir) / name
    scenario = load_yaml(root / "config.yaml", ScenarioConfig)
    if not (root / scenario.system_prompt).is_file():
        raise ConfigError(f"{root}: system_prompt {scenario.system_prompt!r} not found")
    return scenario
