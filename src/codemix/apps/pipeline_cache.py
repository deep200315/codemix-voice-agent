"""Lazily built pipelines, cached per (config, scenario), shared by the server and the demo.

Building loads models, so it happens on first use, once. Calls on one pipeline are
serialized: local model backends are not thread-safe and the tracer's cold flags assume
one call at a time. With a `traffic_log`, every turn is appended to it (drift, shadow replay).
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from threading import Lock

import numpy as np

from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import LLMConfig
from codemix.services.pipeline.pipeline import Pipeline, PipelineResult
from codemix.services.pipeline.traffic_log import TrafficLog, TrafficObserver

BuildFn = Callable[[PipelineConfig, Path], Pipeline]


class UnknownConfigError(LookupError):
    """No config is registered under that name."""


def _rescope(llm: LLMConfig, scenario: str) -> LLMConfig:
    return llm.model_copy(update={"scenario": scenario}) if hasattr(llm, "scenario") else llm


def with_scenario(cfg: PipelineConfig, scenario: str) -> PipelineConfig:
    """Point the pipeline and its LLM prompts at another scenario pack.

    The retriever is left alone: its index is built per scenario and named in the config.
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
    return cfg.model_copy(update={"scenario": scenario, "llm": llm})


class PipelineCache:
    def __init__(
        self,
        configs: Mapping[str, PipelineConfig],
        scenarios_dir: str | Path = "scenarios",
        *,
        build: BuildFn = Pipeline.from_config,
        traffic_log: TrafficLog | None = None,
    ) -> None:
        self.configs = dict(configs)
        self.scenarios_dir = Path(scenarios_dir)
        self.traffic_log = traffic_log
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
                    if self.traffic_log is not None:
                        observer = TrafficObserver(self.traffic_log, name)
                        pipeline.observers = (*pipeline.observers, observer)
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
    ) -> PipelineResult:
        pipeline = self.get(name, scenario)
        with self._run_locks[self._key(name, scenario)]:
            return pipeline.run(audio, sr, session_id=session_id)

    def run_text(
        self, name: str, text: str, *, session_id: str, scenario: str | None = None
    ) -> PipelineResult:
        """A typed caller turn (no VAD / ASR), serialized like `run`."""
        pipeline = self.get(name, scenario)
        with self._run_locks[self._key(name, scenario)]:
            return pipeline.run_text(text, session_id=session_id)
