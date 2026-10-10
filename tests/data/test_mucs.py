from pathlib import Path

from codemix.data.mucs import build_mucs_manifest
from codemix.evals.stage.asr import read_manifest


def test_build_mucs_manifest(tmp_path: Path) -> None:
    split = tmp_path / "test"
    (split / "transcripts").mkdir(parents=True)
    (split / "rec.wav").touch()
    (split / "transcripts" / "text").write_text(
        "u1 impress में स्लाइड\nu2 चलिए देखते हैं\n", encoding="utf-8"
    )
    (split / "transcripts" / "wav.scp").write_text("rec rec.wav\n")
    (split / "transcripts" / "segments").write_text("u1 rec 0.0 8.0\nu2 rec 8.0 9.5\n")

    rows = read_manifest(build_mucs_manifest(split, tmp_path / "m.jsonl"))
    assert [r.tags for r in rows] == [("mucs", "code_mixed"), ("mucs", "monolingual")]
    assert rows[0].audio_path.resolve() == (split / "rec.wav").resolve()
