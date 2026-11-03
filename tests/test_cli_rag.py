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
    assert json.loads(report.read_text())["overall"]["n_queries"] == 128


def test_unknown_embedder_is_rejected(isolated_settings: Path) -> None:
    result = CliRunner().invoke(app, ["build-index", "collections", "--embedder", "nope"])
    assert result.exit_code != 0


def test_eval_rag_compares_query_forms(isolated_settings: Path, repo_root: Path) -> None:
    scenarios = str(repo_root / "scenarios")
    args = ["eval-rag", "delivery", "--embedder", "hashing", "--scenarios-dir", scenarios]
    forms = ["--query-form", "as_heard", "--query-form", "romanized", "--query-form", "fused"]
    grid = [*forms, "--fusion", "rrf", "--fusion", "max", "--k", "4", "--k", "6"]
    result = CliRunner().invoke(app, [*args, *grid])
    assert result.exit_code == 0, result.output
    assert "### k=6" in result.output and "| fused (max) |" in result.output
    [path] = (isolated_settings / "results").glob("*/rag_delivery_hashing_query_forms.json")
    runs = json.loads(path.read_text())["runs"]
    forms_run = [("as_heard", None), ("romanized", None), ("fused", "rrf"), ("fused", "max")]
    assert [(r["k"], r["query_form"], r["fusion"]) for r in runs] == [
        (k, form, fusion) for k in (4, 6) for form, fusion in forms_run
    ]
    # Latin-script slices are one search under every form: identical metrics.
    for k in (4, 6):
        latin = {json.dumps(r["slices"]["hinglish"]) for r in runs if r["k"] == k}
        assert len(latin) == 1

    one = CliRunner().invoke(app, [*args, "--query-form", "romanized"])
    assert one.exit_code == 0, one.output
    assert "query romanized" in one.output
    bad = CliRunner().invoke(app, [*args, "--query-form", "native"])
    assert bad.exit_code != 0
