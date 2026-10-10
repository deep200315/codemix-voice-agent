import json
from pathlib import Path

from typer.testing import CliRunner

from codemix.cli import app

ROW = {
    "template_id": "tpl-a",
    "dialogue_id": "tpl-a-0",
    "scenario": "collections",
    "persona": {"lang": "hi-en", "english_share": 0.3, "mood": "calm", "age_band": "26-40"},
    "situation": "salary_delay",
    "history": [{"speaker": "user", "text": "Meri salary abhi tak nahi aayi hai"}],
    "reply": {"text": "Koi baat nahi, aap kab tak payment kar paayenge?"},
}


def test_synth_gate_command(tmp_path: Path, repo_root: Path) -> None:
    src = tmp_path / "rows.jsonl"
    src.write_text(json.dumps(ROW) + "\n{broken\n", encoding="utf-8")
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "synth-gate",
            str(src),
            "--out-dir",
            str(out),
            "--scenarios-dir",
            str(repo_root / "scenarios"),
        ],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads((out / "gate_stats.json").read_text(encoding="utf-8"))
    assert stats["total"] == 2 and stats["kept"] == 1
    assert stats["rejected_by_reason"]["schema"] == 1
    kept = (out / "train.jsonl").read_text().splitlines() + (
        out / "test.jsonl"
    ).read_text().splitlines()
    assert len(kept) == 1
