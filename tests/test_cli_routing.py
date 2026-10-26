import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings
from codemix.domain.routing import TurnFeatures
from codemix.domain.routing_eval import RouterLabel, RoutingReport

pytest.importorskip("sklearn")


def _labels(path: Path, n: int = 80) -> Path:
    rows = []
    for i in range(n):
        hard = i % 4 == 0  # one dispute per 4-turn call, on its opening turn
        features = TurnFeatures(
            intent="dispute" if hard else "other",
            asr_confidence=0.9,
            turn_index=i % 4,
            dispute_flag=hard,
            utterance_length=5 + i % 7,
        )
        small, large = (2.0, 4.5) if hard else (4.5, 4.5)
        rows.append(
            RouterLabel(
                id=f"t{i}",
                call_id=f"c{i // 4}",
                features=features,
                small_score=small,
                large_score=large,
            ).model_dump_json()
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CODEMIX_RESULTS_DIR", str(tmp_path / "results"))
    get_settings.cache_clear()
    return tmp_path / "results"


def test_train_router_then_eval_routing(tmp_path: Path, results_dir: Path) -> None:
    labels = _labels(tmp_path / "router_labels.jsonl")
    model = tmp_path / "router.json"
    runner = CliRunner()

    trained = runner.invoke(app, ["train-router", str(labels), "--out", str(model), "--delta", "1"])
    assert trained.exit_code == 0, trained.output
    assert json.loads(trained.output)["n_large"] == 20 and model.is_file()

    result = runner.invoke(app, ["eval-routing", str(labels), "--model", str(model)])
    assert result.exit_code == 0, result.output
    assert "| learned |" in result.output and "| always_large |" in result.output
    [report_path] = results_dir.glob("*/routing_router_labels.json")
    report = RoutingReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    learned = report.policy("learned")
    assert learned is not None and learned.meets_target
    assert report_path.with_suffix(".svg").read_text(encoding="utf-8").startswith("<svg")
    assert report_path.with_suffix(".md").is_file()


def test_eval_routing_trains_on_a_holdout_split(tmp_path: Path, results_dir: Path) -> None:
    labels = _labels(tmp_path / "labels.jsonl")
    result = CliRunner().invoke(app, ["eval-routing", str(labels), "--delta", "1"])
    assert result.exit_code == 0, result.output
    assert "holdout 30% of calls" in result.output and "| learned |" in result.output


def test_train_router_reports_single_class_labels(tmp_path: Path) -> None:
    labels = _labels(tmp_path / "labels.jsonl")
    out = tmp_path / "r.pkl"
    result = CliRunner().invoke(
        app, ["train-router", str(labels), "--out", str(out), "--delta", "9"]
    )
    assert result.exit_code == 1 and "both classes" in result.output
