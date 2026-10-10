from pathlib import Path

import pytest

from codemix.components.llm.scenario_prompt import load_scenario_prompt
from codemix.config.loader import ConfigError


def test_loads_config_and_prompt_text(repo_root: Path) -> None:
    sp = load_scenario_prompt("collections", repo_root / "scenarios")
    assert sp.scenario.name == "collections"
    assert sp.system_prompt.startswith("You are Priya")


def test_unknown_scenario_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_scenario_prompt("nope", tmp_path)
