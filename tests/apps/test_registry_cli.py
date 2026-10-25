import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from codemix.cli import app
from codemix.domain.evals import CaseResult, SuiteReport
from codemix.domain.registry import ModelStage
from codemix.ops.registry import list_versions, set_stage


def run(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def suite_file(path: Path, suite: str, failing: set[int], n: int = 5) -> Path:
    results = tuple(
        CaseResult(case_id=f"c{i}", success=i not in failing, turns=2) for i in range(n)
    )
    path.write_text(SuiteReport(suite=suite, config_name="x", results=results).model_dump_json())
    return path


@pytest.fixture
def adapter(tmp_path: Path) -> Path:
    path = tmp_path / "adapter"
    path.mkdir()
    (path / "adapter_model.safetensors").write_text("w", encoding="utf-8")
    return path


def _register(adapter: Path, *metrics: Path) -> Result:
    flags = [a for m in metrics for a in ("--metrics", str(m))]
    return run("register", str(adapter), "--name", "llm", "--no-mlflow", *flags)


def stages() -> dict[int, ModelStage]:
    return {v.version: v.stage for v in list_versions("llm")}


@pytest.fixture
def production_v1(adapter: Path, tmp_path: Path) -> Path:
    """v1 in production with a clean red-team run; returns the folder its results came from."""
    good = tmp_path / "v1"
    good.mkdir()
    suite_file(good / "golden.json", "collections_golden", set())
    suite_file(good / "redteam.json", "collections_redteam", set())
    assert _register(adapter, good).exit_code == 0
    set_stage("llm", 1, ModelStage.PRODUCTION)
    return good


def test_register_and_list(adapter: Path, tmp_path: Path) -> None:
    golden = suite_file(tmp_path / "golden.json", "collections_golden", {1})
    result = _register(adapter, golden)
    assert result.exit_code == 0, result.output
    assert "llm v1 (candidate, 1 metrics) -> models:/llm/1" in result.output
    listing = run("registry-list")
    assert "| llm | v1 | candidate |" in listing.output
    entry = json.loads(run("registry-list", "llm", "--json").output)
    assert entry["metrics"] == {"agent.collections_golden.success_rate": 0.8}


def test_promote_rejects_a_red_team_regression(
    production_v1: Path, adapter: Path, tmp_path: Path
) -> None:
    worse = tmp_path / "v2"
    worse.mkdir()
    suite_file(worse / "golden.json", "collections_golden", set())
    suite_file(worse / "redteam.json", "collections_redteam", {4})
    _register(adapter, worse)
    result = run("promote", "--candidate", "models:/llm/2", "--apply")
    assert result.exit_code == 1, result.output
    assert "REJECT" in result.output and "redteam.collections_redteam.case.c4" in result.output
    assert stages() == {1: ModelStage.PRODUCTION, 2: ModelStage.CANDIDATE}


def test_promote_changes_stages_only_with_apply(production_v1: Path, adapter: Path) -> None:
    _register(adapter, production_v1)
    dry = run("promote", "--candidate", "models:/llm/candidate")
    assert dry.exit_code == 0 and "PROMOTE" in dry.output and "dry run" in dry.output
    assert stages()[2] is ModelStage.CANDIDATE

    assert run("promote", "--candidate", "models:/llm/2", "--apply").exit_code == 0
    assert stages()[2] is ModelStage.SHADOW
    result = run("promote", "--candidate", "models:/llm/shadow", "--apply", "--to", "production")
    assert "llm v2: shadow -> production" in result.output
    assert stages() == {1: ModelStage.ARCHIVED, 2: ModelStage.PRODUCTION}


def test_first_version_promotes_without_a_baseline(adapter: Path, tmp_path: Path) -> None:
    _register(adapter, suite_file(tmp_path / "g.json", "golden", set()))
    result = run("promote", "--candidate", "models:/llm/1", "--apply")
    assert result.exit_code == 0 and "no baseline" in result.output
    assert stages()[1] is ModelStage.SHADOW


def test_results_files_alone_make_a_ci_gate(tmp_path: Path) -> None:
    main = suite_file(tmp_path / "main.json", "collections_golden", set(), n=50)
    pr_ok = suite_file(tmp_path / "ok.json", "collections_golden", {0}, n=50)  # -2 pts
    pr_bad = suite_file(tmp_path / "bad.json", "collections_golden", {0, 1}, n=50)  # -4 pts
    out = tmp_path / "decision.json"
    ok = run("promote", "--candidate", str(pr_ok), "--baseline", str(main), "--out", str(out))
    assert ok.exit_code == 0, ok.output
    assert json.loads(out.read_text())["promote"] is True
    assert run("promote", "--candidate", str(pr_bad), "--baseline", str(main)).exit_code == 1


@pytest.mark.parametrize(
    "args",
    [
        ("--candidate", "models:/nope/production"),
        ("--candidate", "{results}"),
        ("--candidate", "{results}", "--baseline", "{results}", "--apply"),
        ("--candidate", "{missing}", "--baseline", "{results}"),
        ("--candidate", "{results}", "--baseline", "{missing}"),
    ],
)
def test_bad_input_exits_2(args: tuple[str, ...], tmp_path: Path) -> None:
    results = suite_file(tmp_path / "r.json", "golden", set())
    missing = tmp_path / "missing.json"
    result = run("promote", *(a.format(results=results, missing=missing) for a in args))
    assert result.exit_code == 2, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
