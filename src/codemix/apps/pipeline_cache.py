"""Lazily built pipelines, cached per (config, scenario), shared by the server and the demo.

Building loads models, so it happens on first use, once. Calls on one pipeline are
serialized: local model backends are not thread-safe and the tracer's cold flags assume
one call at a time.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from threading import Lock

import numpy as np

from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import LLMConfig, RetrieverConfig
from codemix.services.pipeline.events import PipelineEvents
from codemix.services.pipeline.pipeline import Pipeline, PipelineResult

BuildFn = Callable[[PipelineConfig, Path], Pipeline]


class UnknownConfigError(LookupError):
    """No config is registered under that name."""


def _rescope(llm: LLMConfig, scenario: str) -> LLMConfig:
    return llm.model_copy(update={"scenario": scenario}) if hasattr(llm, "scenario") else llm


def _reindex(retriever: RetrieverConfig, old: str, new: str) -> RetrieverConfig:
    """A conventional index path (data/indexes/<scenario>/<embedder>) moved to `new`."""
    index_dir = getattr(retriever, "index_dir", None)
    if not isinstance(index_dir, Path) or len(index_dir.parts) < 2 or index_dir.parts[-2] != old:
        return retriever
    moved = index_dir.parent.parent / new / index_dir.name
    return retriever.model_copy(update={"index_dir": moved})


def with_scenario(cfg: PipelineConfig, scenario: str) -> PipelineConfig:
    """Point the pipeline, its LLM prompts and its index at another scenario pack.

    An index at the conventional data/indexes/<scenario>/<embedder> path follows the
    scenario, so the prompt and the KB it cites match; any other retriever is left alone.
    """
    if scenario == cfg.scenario:
        return cfg
    small, large = cfg.llm.small, cfg.llm.large
    llm = cfg.llm.model_copy(
        update={
            "small": _rescope(small, scenario),
            "large": _rescope(large, scenario) if large is not None else None,
        }
    )
    retriever = _reindex(cfg.retriever, cfg.scenario, scenario)
    return cfg.model_copy(update={"scenario": scenario, "llm": llm, "retriever": retriever})


class PipelineCache:
    def __init__(
        self,
        configs: Mapping[str, PipelineConfig],
        scenarios_dir: str | Path = "scenarios",
        *,
        build: BuildFn = Pipeline.from_config,
    ) -> None:
        self.configs = dict(configs)
        self.scenarios_dir = Path(scenarios_dir)
        self._build = build
        self._pipelines: dict[tuple[str, str], Pipeline] = {}
        self._run_locks: dict[tuple[str, str], Lock] = {}
        self._build_lock = Lock()

    def __contains__(self, name: object) -> bool:
        return name in self.configs

    @property
    def names(self) -> list[str]:
        return list(self.configs)

    def _key(self, name: str, scenario: str | None) -> tuple[str, str]:
        if name not in self.configs:
            raise UnknownConfigError(f"unknown config {name!r}; known: {self.names}")
        return name, scenario or self.configs[name].scenario

    def is_loaded(self, name: str, scenario: str | None = None) -> bool:
        return self._key(name, scenario) in self._pipelines

    def get(self, name: str, scenario: str | None = None) -> Pipeline:
        """The cached pipeline, building it (and loading its models) on first use."""
        key = self._key(name, scenario)
        if key not in self._pipelines:
            with self._build_lock:
                if key not in self._pipelines:
                    cfg = with_scenario(self.configs[name], key[1])
                    pipeline = self._build(cfg, self.scenarios_dir)
                    self._run_locks[key] = Lock()  # before publishing: `run` reads both
                    self._pipelines[key] = pipeline
        return self._pipelines[key]

    def run(
        self,
        name: str,
        audio: np.ndarray,
        sr: int,
        *,
        session_id: str,
        scenario: str | None = None,
        events: PipelineEvents | None = None,
    ) -> PipelineResult:
        """One spoken turn; `events` hears the transcript, reply and each sentence as they come."""
        pipeline = self.get(name, scenario)
        with self._run_locks[self._key(name, scenario)]:
            return pipeline.run(audio, sr, session_id=session_id, events=events)

    def run_text(
        self,
        name: str,
        text: str,
        *,
        session_id: str,
        scenario: str | None = None,
        events: PipelineEvents | None = None,
    ) -> PipelineResult:
        """A typed caller turn (no VAD / ASR), serialized like `run`."""
        pipeline = self.get(name, scenario)
        with self._run_locks[self._key(name, scenario)]:
            return pipeline.run_text(text, session_id=session_id, events=events)
