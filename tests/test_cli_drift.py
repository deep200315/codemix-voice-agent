import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings
from codemix.domain.enums import Lang, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.traffic import TrafficRecord, TurnFlags
from codemix.domain.transcript import Transcript

HINDI = ("kal", "paisa", "abhi", "nahi", "theek", "mahine", "karunga", "bahut")
ENGLISH = ("payment", "salary", "bank", "late", "amount", "transfer")


def _traffic(seed: int, n: int, hindi_share: float) -> list[TrafficRecord]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        words = [
            str(rng.choice(HINDI if rng.random() < hindi_share else ENGLISH)) for _ in range(8)
        ]
        conf = float(rng.beta(8, 2))
        out.append(
            TrafficRecord(
                session_id=f"s{seed}-{i // 4}",
                config_name="stub",
                trace_id=f"{seed}-{i}",
                lang=Lang.HI_EN,
                transcript=Transcript(text=" ".join(words), confidence=conf, audio_ms=2000),
                reply=AgentReply(text="Theek hai."),
                stage_ms={StageName.LLM: float(rng.normal(800, 50))},
                flags=TurnFlags(low_confidence=conf < 0.5),
            )
        )
    return out


def _write(path: Path, rows: Iterable[TrafficRecord]) -> Path:
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    return path


def test_build_reference_then_drift(tmp_path: Path) -> None:
    runner = CliRunner()
    ref = tmp_path / "ref.json"
    built = runner.invoke(
        app,
        [
            "build-reference",
            str(_write(tmp_path / "eval.jsonl", _traffic(0, 600, 0.8))),
            "--out",
            str(ref),
            "--embedder",
            "hashing",
        ],
    )
    assert built.exit_code == 0, built.output
    assert json.loads(ref.read_text())["embedder"].startswith("hashing")

    window = _write(tmp_path / "week.jsonl", _traffic(1, 400, 0.4))
    queue = tmp_path / "review.jsonl"
    args = ["drift", "--reference", str(ref), "--window", str(window), "--embedder", "hashing"]
    result = runner.invoke(app, [*args, "--review-queue", str(queue), "--fail-on-alert"])
    assert result.exit_code == 2, result.output
    assert "Status: **ALERT**" in result.output
    assert "| indic_share | psi |" in result.output and "| embedding | mmd |" in result.output

    out = get_settings().results_dir / date.today().isoformat()
    report = json.loads((out / "drift.json").read_text())
    assert report["alerting"] and (out / "drift.md").exists()
    flagged = sum(1 for r in _traffic(1, 400, 0.4) if r.flags.low_confidence)
    assert flagged > 0 and len(queue.read_text().splitlines()) == flagged

    calm = _write(tmp_path / "calm.jsonl", _traffic(2, 400, 0.8))
    again = runner.invoke(app, ["drift", "--reference", str(ref), "--window", str(calm)])
    assert again.exit_code == 0, again.output
    assert "Status: ok" in again.output
    assert "- embedding: window has no embeddings" in again.output  # no --embedder given


def test_shadow_command(tmp_path: Path, repo_root: Path) -> None:
    traffic = _write(tmp_path / "traffic.jsonl", _traffic(0, 6, 0.8))
    result = CliRunner().invoke(
        app,
        [
            "shadow",
            "--traffic",
            str(traffic),
            "--candidate",
            str(repo_root / "configs" / "stub.yaml"),
        ],
        env={"CODEMIX_SCENARIOS_DIR": str(repo_root / "scenarios")},
    )
    assert result.exit_code == 0, result.output
    assert "### Shadow replay: `stub` on `stub` traffic" in result.output
    day = get_settings().results_dir / date.today().isoformat()
    assert (day / "raw" / "shadow_stub.json").exists() and (day / "raw" / "shadow_stub.md").exists()
    summary = (day / "shadow_stub.md").read_text(encoding="utf-8")  # committable: no caller text
    turns = json.loads((day / "raw" / "shadow_stub.json").read_text(encoding="utf-8"))["turns"]
    assert "| Policy violations |" in summary
    assert turns and not any(t["caller_text"] in summary for t in turns)
    assert (day / "shadow_stub.json").exists()
