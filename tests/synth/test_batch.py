import json
from pathlib import Path

from codemix.config.loader import load_scenario
from codemix.config.synth import load_synth_spec
from codemix.domain.synth import SynthRow, UnparsedRow
from codemix.synth.batch import export_batches, ingest_outputs

DIALOGUE = {
    "turns": [
        {
            "speaker": "agent",
            "text": "Namaste ji, main Priya bol rahi hoon, EMI reminder ke liye call kiya.",
            "emotion": "neutral",
            "action": "continue",
            "citations": [],
        },
        {"speaker": "user", "text": "Haan bolo, salary late aayi hai is month."},
        {
            "speaker": "agent",
            "text": "Samajh sakti hoon. Aap kab tak pay kar payenge?",
            "emotion": "empathetic",
            "action": "continue",
            "citations": [],
        },
    ]
}


def test_export_then_ingest(tmp_path: Path, repo_root: Path) -> None:
    scenario = load_scenario("collections", repo_root / "scenarios")
    spec = load_synth_spec("collections", repo_root / "scenarios")
    paths = export_batches(scenario, spec, tmp_path / "in", n_batches=4, seed=0)
    assert len(paths) == 4
    jobs = [json.loads(line) for p in paths for line in p.read_text().splitlines()]
    assert len({j["template_id"] for j in jobs}) == len(jobs) == 1440
    assert "prompt" in jobs[0] and 4 <= jobs[0]["n_turns"] <= 8

    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"template_id": jobs[0]["template_id"], "dialogue": DIALOGUE})
        + "\n"
        + json.dumps({"template_id": jobs[1]["template_id"], "dialogue": "not json"})
        + "\n"
        + json.dumps({"template_id": "unknown", "dialogue": DIALOGUE})
        + "\n",
        encoding="utf-8",
    )
    rows = ingest_outputs([out], scenario, spec)
    assert sum(isinstance(r, SynthRow) for r in rows) == 1
    assert sum(isinstance(r, UnparsedRow) for r in rows) == 2  # bad JSON + unknown template
