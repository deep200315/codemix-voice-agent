from pathlib import Path

import numpy as np
import pytest

from codemix.apps.pipeline_cache import PipelineCache, UnknownConfigError, with_scenario
from codemix.config.loader import ConfigError, load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import FaissRetrieverConfig, QwenLLMConfig
from codemix.services.pipeline.pipeline import Pipeline


@pytest.fixture
def stub_cfg(repo_root: Path) -> PipelineConfig:
    return load_pipeline_config(repo_root / "configs" / "stub.yaml")


def test_builds_lazily_once_and_runs(stub_cfg: PipelineConfig, repo_root: Path) -> None:
    built: list[str] = []

    def build(cfg: PipelineConfig, scenarios_dir: Path) -> Pipeline:
        built.append(cfg.name)
        return Pipeline.from_config(cfg, scenarios_dir)

    cache = PipelineCache({"a": stub_cfg}, repo_root / "scenarios", build=build)
    assert "a" in cache and "b" not in cache and cache.names == ["a"]
    assert not cache.is_loaded("a") and built == []

    result = cache.run("a", np.zeros(16_000, dtype=np.float32), 16_000, session_id="s")
    assert result.transcript is not None and result.audio.size > 0
    assert cache.get("a") is cache.get("a") and built == ["stub"]
    assert cache.is_loaded("a")


def test_run_and_run_text_pass_events_through(stub_cfg: PipelineConfig, repo_root: Path) -> None:
    heard: list[str] = []

    class Events:
        def on_transcript(self, transcript: object) -> None:
            heard.append("transcript")

        def on_reply(self, reply: object) -> None:
            heard.append("reply")

        def on_audio(self, chunk: np.ndarray, sample_rate: int) -> None:
            heard.append(f"audio@{sample_rate}")

    cache = PipelineCache({"a": stub_cfg}, repo_root / "scenarios")
    cache.run_text("a", "kal tak", session_id="s", events=Events())
    assert heard == ["transcript", "reply", "audio@24000", "audio@24000"]
    heard.clear()
    cache.run("a", np.zeros(16_000, dtype=np.float32), 16_000, session_id="s", events=Events())
    assert heard[:2] == ["transcript", "reply"] and heard[2:] == ["audio@24000"] * 2


def test_unknown_config_and_failed_builds_are_not_cached(
    stub_cfg: PipelineConfig, repo_root: Path
) -> None:
    broken = stub_cfg.model_copy(update={"scenario": "no-such-scenario"})
    cache = PipelineCache({"stub": stub_cfg, "broken": broken}, repo_root / "scenarios")
    with pytest.raises(UnknownConfigError, match="known: \\['stub', 'broken'\\]"):
        cache.get("nope")
    with pytest.raises(ConfigError):
        cache.get("broken")
    assert not cache.is_loaded("broken")


def test_with_scenario_rescopes_llm_prompts(stub_cfg: PipelineConfig) -> None:
    assert with_scenario(stub_cfg, stub_cfg.scenario) is stub_cfg
    cfg = stub_cfg.model_copy(
        update={"llm": stub_cfg.llm.model_copy(update={"small": QwenLLMConfig()})}
    )
    moved = with_scenario(cfg, "appointments")
    assert moved.scenario == "appointments"
    assert isinstance(moved.llm.small, QwenLLMConfig)
    assert moved.llm.small.scenario == "appointments"
    assert moved.llm.large == cfg.llm.large  # stub LLMs have no prompt to rescope
    assert moved.retriever == cfg.retriever
    no_large = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"large": None})})
    assert with_scenario(no_large, "appointments").llm.large is None


def test_with_scenario_moves_a_conventional_index(stub_cfg: PipelineConfig) -> None:
    faiss = FaissRetrieverConfig(index_dir=Path("data/indexes/collections/bge_m3"))
    cfg = stub_cfg.model_copy(update={"retriever": faiss})
    moved = with_scenario(cfg, "delivery").retriever
    assert isinstance(moved, FaissRetrieverConfig)
    assert moved.index_dir == Path("data/indexes/delivery/bge_m3")
    custom = cfg.model_copy(update={"retriever": FaissRetrieverConfig(index_dir=Path("my/idx"))})
    assert with_scenario(custom, "delivery").retriever == custom.retriever
