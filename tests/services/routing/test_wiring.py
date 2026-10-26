from pathlib import Path
from typing import Any

from codemix.config.loader import load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.services.pipeline.pipeline import Pipeline
from codemix.services.routing.responder import RoutedResponder


def _small_only(repo_root: Path, kind: str) -> PipelineConfig:
    data: dict[str, Any] = load_pipeline_config(repo_root / "configs" / "stub.yaml").model_dump()
    data["llm"]["large"] = None
    data["routing"]["kind"] = kind
    return PipelineConfig.model_validate(data)


def test_small_guarded_routes_and_guards_without_a_large_model(repo_root: Path) -> None:
    cfg = _small_only(repo_root, "small_guarded")  # validates with no llm.large
    responder = Pipeline.from_config(cfg, repo_root / "scenarios").dialogue.responder
    assert isinstance(responder, RoutedResponder) and responder.guard is not None
    assert responder.large is responder.small


def test_always_small_stays_the_plain_baseline(repo_root: Path) -> None:
    cfg = _small_only(repo_root, "always_small")
    responder = Pipeline.from_config(cfg, repo_root / "scenarios").dialogue.responder
    assert not isinstance(responder, RoutedResponder)
