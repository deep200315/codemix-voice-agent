import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings
from codemix.domain.enums import Emotion
from codemix.domain.mos import MosRating


def test_serve_builds_the_app_and_hands_it_to_uvicorn(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda api, **kw: calls.append((api, kw)))

    config = str(repo_root / "configs" / "stub.yaml")
    args = ["serve", "--config", config, "--port", "9001", "--scenarios-dir", "scenarios"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    [(api, kw)] = calls
    assert kw == {"host": "127.0.0.1", "port": 9001}
    assert api.state.pipelines.names[0] == "stub" and "baseline" in api.state.pipelines
    assert api.state.turn_log.root == get_settings().traffic_dir  # CODEMIX_TRAFFIC_DIR
    assert f"logging turns to {get_settings().traffic_dir}" in result.output

    # Several --config: only those, in order, the first being the default; --log-dir wins.
    improved = str(repo_root / "configs" / "improved.yaml")
    log_dir = str(get_settings().traffic_dir / "elsewhere")
    args = ["serve", "--config", improved, "--config", config, "--log-dir", log_dir]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    api = calls[-1][0]
    assert api.state.pipelines.names == ["improved", "stub"]
    assert api.state.turn_log.root == Path(log_dir)


def test_serve_rejects_a_broken_config(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    (tmp_path / "bad.yaml").write_text("name: bad\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["serve", "--config", str(tmp_path / "bad.yaml")])
    assert result.exit_code == 1 and "bad.yaml" in result.output


def test_demo_and_mos_launch_locally(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gr = pytest.importorskip("gradio")
    launches: list[dict[str, Any]] = []
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kw: launches.append(kw))
    stub = str(repo_root / "configs" / "stub.yaml")
    scenarios = str(repo_root / "scenarios")

    demo = ["demo", "--baseline", stub, "--improved", stub, "--scenarios-dir", scenarios]
    result = CliRunner().invoke(app, demo)
    assert result.exit_code == 0, result.output

    row = {
        "id": "firm-hi-en-01",
        "system": "improved",
        "text": "EMI kal due hai",
        "emotion": "firm",
        "lang": "hi-en",
        "audio_path": "wavs/firm-hi-en-01.wav",
        "sample_rate": 8000,
        "duration_s": 1.0,
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ratings = tmp_path / "ratings.jsonl"
    mos = ["mos", "--manifest", str(manifest), "--ratings", str(ratings), "--port", "7999"]
    result = CliRunner().invoke(app, mos)
    assert result.exit_code == 0, result.output
    assert launches == [
        {"server_name": "127.0.0.1", "server_port": 7860},
        {"server_name": "127.0.0.1", "server_port": 7999},
    ]


def test_mos_report_writes_results(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings.jsonl"
    rows = [
        MosRating(
            rater_id=f"r{i}",
            clip_id="c1",
            system="improved",
            mos=4,
            emotion_guess=Emotion.FIRM,
            intended_emotion=Emotion.FIRM,
            ts=datetime(2026, 10, 25, tzinfo=UTC),
        )
        for i in range(3)
    ]
    ratings.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")

    result = CliRunner().invoke(app, ["mos-report", str(ratings)])
    assert result.exit_code == 0, result.output
    assert "| improved | 4.00 ± 0.00 | 100.0% | 3 | 1 |" in result.output
    [out] = get_settings().results_dir.glob("*/mos.json")
    assert json.loads(out.read_text())["meets_plan"] is False
    assert out.with_suffix(".md").is_file()

    missing = CliRunner().invoke(app, ["mos-report", str(tmp_path / "nope.jsonl")])
    assert missing.exit_code == 1
