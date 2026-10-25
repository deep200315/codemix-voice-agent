from pathlib import Path

import pytest

from codemix.config.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture(autouse=True)
def _isolated_results_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
):  # type: ignore[no-untyped-def]
    """No test touches the real results/ or registry folders (CLI commands use AppSettings)."""
    monkeypatch.setenv("CODEMIX_RESULTS_DIR", str(tmp_path_factory.mktemp("results")))
    monkeypatch.setenv("CODEMIX_REGISTRY_DIR", str(tmp_path_factory.mktemp("registry")))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
