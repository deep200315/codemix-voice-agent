"""The LLM stages prompt with the pipeline's scenario unless they name their own."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from codemix.config.loader import load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import FaissRetrieverConfig, MlxLLMConfig, StubLLMConfig


def _local_best(repo_root: Path, **update: Any) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((repo_root / "configs" / "local_best.yaml").read_text())
    return {**data, **update}


def test_llm_follows_the_pipeline_scenario(repo_root: Path) -> None:
    cfg = PipelineConfig.model_validate(_local_best(repo_root, scenario="delivery"))
    assert isinstance(cfg.llm.small, MlxLLMConfig) and cfg.llm.small.scenario == "delivery"


def test_an_explicit_llm_scenario_is_kept(repo_root: Path) -> None:
    data = _local_best(repo_root, scenario="delivery")
    data["llm"]["small"]["scenario"] = "collections"
    cfg = PipelineConfig.model_validate(data)
    assert isinstance(cfg.llm.small, MlxLLMConfig) and cfg.llm.small.scenario == "collections"


def test_llm_models_passed_in_are_rescoped_too(repo_root: Path) -> None:
    data = _local_best(repo_root, scenario="delivery")
    data["llm"] = {"small": MlxLLMConfig(model="m"), "large": StubLLMConfig()}
    cfg = PipelineConfig.model_validate(data)
    assert isinstance(cfg.llm.small, MlxLLMConfig) and cfg.llm.small.scenario == "delivery"
    assert isinstance(cfg.llm.large, StubLLMConfig)  # no scenario field: left alone


def test_stub_llm_dicts_are_left_alone(repo_root: Path) -> None:
    data = yaml.safe_load((repo_root / "configs" / "stub.yaml").read_text())
    cfg = PipelineConfig.model_validate({**data, "scenario": "delivery"})
    assert isinstance(cfg.llm.small, StubLLMConfig) and cfg.scenario == "delivery"


@pytest.mark.parametrize(
    ("name", "twin"),
    [
        ("local_best_delivery", "local_best"),
        ("local_demo_te_parler_delivery", "local_demo_te_parler"),
    ],
)
def test_delivery_configs_differ_from_their_twin_only_in_scenario(
    repo_root: Path, name: str, twin: str
) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / f"{name}.yaml")
    base = load_pipeline_config(repo_root / "configs" / f"{twin}.yaml")
    assert cfg.scenario == "delivery" and base.scenario == "collections"
    assert isinstance(cfg.llm.small, MlxLLMConfig) and cfg.llm.small.scenario == "delivery"
    assert isinstance(cfg.retriever, FaissRetrieverConfig)
    assert cfg.retriever.index_dir == Path("data/indexes/delivery/bge_m3")
    for stage in ("vad", "asr", "tts", "routing"):
        assert getattr(cfg, stage) == getattr(base, stage), stage
    small = cfg.llm.small.model_copy(update={"scenario": "collections"})
    assert small == base.llm.small
