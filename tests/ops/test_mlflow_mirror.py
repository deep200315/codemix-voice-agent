import sys
import types
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.registry import ModelVersion
from codemix.ops.mlflow_mirror import mirror_registration

MV = ModelVersion(
    name="llm",
    version=2,
    artifact_path=Path("artifacts/llm/v2/adapter"),
    metrics={"rag.collections.overall.mrr_at_4": 0.6},
    created_at=datetime(2026, 10, 25, tzinfo=UTC),
)


def _fake_mlflow(calls: dict[str, Any], fail: bool = False) -> types.ModuleType:
    mod = types.ModuleType("mlflow")

    @contextmanager
    def start_run(run_name: str) -> Any:
        calls["run"] = run_name
        yield

    def log_metrics(metrics: dict[str, float]) -> None:
        if fail:
            raise RuntimeError("tracking server down")
        calls["metrics"] = metrics

    mod.start_run = start_run  # type: ignore[attr-defined]
    mod.set_tags = lambda tags: calls.setdefault("tags", tags)  # type: ignore[attr-defined]
    mod.log_metrics = log_metrics  # type: ignore[attr-defined]
    mod.log_artifacts = lambda p, artifact_path: calls.setdefault("artifacts", p)  # type: ignore[attr-defined]
    return mod


def test_skipped_without_mlflow(tmp_path: Path) -> None:
    assert mirror_registration(MV, tmp_path) is False


def test_logs_a_run_when_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "mlflow", _fake_mlflow(calls))
    assert mirror_registration(MV, tmp_path) is True
    assert calls["run"] == "llm-v2"
    assert calls["tags"]["codemix.version"] == "2"
    assert calls["metrics"] == MV.metrics and calls["artifacts"] == str(tmp_path)


def test_failures_warn_instead_of_raising(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", _fake_mlflow({}, fail=True))
    with pytest.warns(UserWarning, match="tracking server down"):
        assert mirror_registration(MV, tmp_path) is False
