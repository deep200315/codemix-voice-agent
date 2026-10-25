from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.loader import load_pipeline_config
from codemix.config.settings import get_settings
from codemix.domain.latency_eval import LatencyReport
from codemix.evals.stage.latency import evaluate_latency, to_markdown
from codemix.services.pipeline.pipeline import Pipeline


def test_reports_one_cold_sample_and_warm_rest(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    pipeline = Pipeline.from_config(cfg, repo_root / "scenarios")
    clips = [np.zeros(16_000, dtype=np.float32), np.zeros(32_000, dtype=np.float32)]
    report = evaluate_latency(pipeline, clips, n=12, config_name=cfg.name)

    assert report.n_runs == 12 and report.n_utterances == 2
    assert [r.stage for r in report.stages] == [
        "vad",
        "lid",
        "asr",
        "rag",
        "route",
        "llm",
        "guard",
        "tts",
    ]
    for row in report.stages:
        assert row.cold is not None and row.cold.n == 1
        assert row.warm is not None and row.warm.n == 11
        assert row.budget_ms is not None
    assert report.total is not None and report.total.warm is not None
    assert LatencyReport.model_validate_json(report.model_dump_json()) == report
    assert "| asr |" in to_markdown(report)


def test_eval_latency_cli_writes_results(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEMIX_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("CODEMIX_SCENARIOS_DIR", str(repo_root / "scenarios"))
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(
            app, ["eval-latency", "--config", str(repo_root / "configs/stub.yaml"), "--n", "5"]
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    written = list(tmp_path.glob("*/latency_stub.json"))
    assert len(written) == 1
    report = LatencyReport.model_validate_json(written[0].read_text(encoding="utf-8"))
    assert report.n_runs == 5
    assert list(tmp_path.glob("*/latency_stub.md"))
