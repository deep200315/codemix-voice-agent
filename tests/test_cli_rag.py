import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("CODEMIX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CODEMIX_RESULTS_DIR", str(tmp_path / "results"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_build_index_and_eval_rag_with_hashing(isolated_settings: Path, repo_root: Path) -> None:
    scenarios = str(repo_root / "scenarios")
    runner = CliRunner()
    built = runner.invoke(
        app, ["build-index", "collections", "--embedder", "hashing", "--scenarios-dir", scenarios]
    )
    assert built.exit_code == 0, built.output
    index = isolated_settings / "data" / "indexes" / "collections" / "hashing"
    assert (index / "manifest.json").is_file()

    result = runner.invoke(
        app, ["eval-rag", "collections", "--embedder", "hashing", "--scenarios-dir", scenarios]
    )
    assert result.exit_code == 0, result.output
    assert "Recall@4" in result.output and "| devanagari |" in result.output
    [report] = (isolated_settings / "results").glob("*/rag_collections_hashing.json")
    assert json.loads(report.read_text())["overall"]["n_queries"] == 100


def test_unknown_embedder_is_rejected(isolated_settings: Path) -> None:
    result = CliRunner().invoke(app, ["build-index", "collections", "--embedder", "nope"])
    assert result.exit_code != 0
