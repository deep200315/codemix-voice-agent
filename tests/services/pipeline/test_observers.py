from pathlib import Path

import numpy as np

from codemix.components.factory import build_pipeline_components
from codemix.config.loader import load_pipeline_config, load_scenario
from codemix.services.pipeline.observers import PipelineObserver
from codemix.services.pipeline.pipeline import Pipeline, PipelineResult

SR = 16_000


class Recorder:
    def __init__(self) -> None:
        self.seen: list[tuple[PipelineResult, str]] = []

    def on_result(self, result: PipelineResult, *, session_id: str) -> None:
        self.seen.append((result, session_id))


def test_observers_see_every_result_with_its_session(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    a, b = Recorder(), Recorder()
    assert isinstance(a, PipelineObserver)
    pipeline = Pipeline(
        build_pipeline_components(cfg),
        load_scenario(cfg.scenario, repo_root / "scenarios"),
        observers=[a, b],
    )
    first = pipeline.run(np.zeros(SR, dtype=np.float32), SR, session_id="call-1")
    second = pipeline.run(np.zeros(0, dtype=np.float32), SR, session_id="call-2")

    assert a.seen == [(first, "call-1"), (second, "call-2")]
    assert b.seen == a.seen


def test_no_observers_by_default(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    assert Pipeline.from_config(cfg, repo_root / "scenarios").observers == ()
