from pathlib import Path

from codemix.data.manifest import write_manifest
from codemix.domain.asr_eval import AsrManifestRow
from codemix.evals.stage.asr import read_manifest


def test_round_trip_with_relative_paths(tmp_path: Path) -> None:
    audio = tmp_path / "raw" / "a.wav"
    rows = [
        AsrManifestRow(id="a", audio_path=audio, text="कल", tags=("x",), start_s=1.0, end_s=2.0)
    ]
    out = write_manifest(rows, tmp_path / "manifests" / "m.jsonl")
    assert '"../raw/a.wav"' in out.read_text(encoding="utf-8")
    assert read_manifest(out)[0].audio_path.resolve() == audio.resolve()
