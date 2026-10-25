from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.config.settings import get_settings
from codemix.domain.registry import ModelStage
from codemix.ops.registry import register, set_stage

RegisteredModel = Callable[[str], tuple[str, str]]


@pytest.fixture
def production_model(tmp_path: Path) -> RegisteredModel:
    """Register a dummy artifact as production in the test's registry: (ref, artifact path)."""

    def make(name: str) -> tuple[str, str]:
        src = tmp_path / "artifacts" / name
        src.mkdir(parents=True)
        (src / "weights.safetensors").write_text("w", encoding="utf-8")
        mv = register(src, name=name, metrics={}, mirror=False)
        set_stage(name, mv.version, ModelStage.PRODUCTION)
        return f"models:/{name}/production", str(get_settings().registry_dir / mv.artifact_path)

    return make
