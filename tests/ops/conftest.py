import sys
from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLflow is an optional mirror; tests that need it install a fake module."""
    monkeypatch.setitem(sys.modules, "mlflow", None)


@pytest.fixture
def registry_dir(tmp_path: Path) -> Path:
    return tmp_path / "registry"


@pytest.fixture
def make_artifact(tmp_path: Path) -> Callable[[str], Path]:
    """A fake LoRA adapter directory whose weights file holds `content`."""

    def make(content: str, name: str = "adapter") -> Path:
        path = tmp_path / "src" / content / name
        path.mkdir(parents=True)
        (path / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
        (path / "adapter_model.safetensors").write_text(content, encoding="utf-8")
        return path

    return make
