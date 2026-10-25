import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings


def test_metrics_serve_simulates_traced_turns(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "traces.jsonl"
    monkeypatch.setenv("CODEMIX_TRACE_JSONL", str(out))
    monkeypatch.setenv("CODEMIX_SCENARIOS_DIR", str(repo_root / "scenarios"))
    monkeypatch.delenv("CODEMIX_OTEL_ENDPOINT", raising=False)
    get_settings.cache_clear()
    args = ["metrics-serve", "--port", "0", "--simulate", "--turns", "7", "--interval", "0"]
    result = CliRunner().invoke(app, [*args, "--config", str(repo_root / "configs" / "stub.yaml")])

    assert result.exit_code == 0, result.output
    assert "/metrics" in result.output
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    roots = [r for r in rows if r["name"] == "call_turn"]
    assert len(roots) == 7
    assert {r["attributes"]["session.id"] for r in roots} == {"demo-0", "demo-1"}
