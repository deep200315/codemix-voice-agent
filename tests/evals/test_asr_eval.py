import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from codemix.domain.transcript import Transcript
from codemix.evals.stage.asr import evaluate_asr, read_manifest

# Hand-computed (script-preserving WER after normalize()):
#   r1 5 words, "doonga" != "dunga"                -> 1 substitution
#   r2 4 words, "meri" != "मेरी"                   -> 1 substitution
#   r3 3 words, "ji" missing                        -> 1 deletion
#   3 errors / 12 words = 0.25.
# With for_scoring=True, r1 and r2 match across spellings/scripts -> 1 / 12.
ROWS = [
    ("u1", "kal 500 rupees de dunga", "Kal ₹500 de doonga", ["code_mixed", "clean"]),
    ("u2", "मेरी salary late hai", "meri salary late hai", ["code_mixed", "noisy"]),
    ("u3", "theek hai ji", "theek hai", ["clean"]),
]


class ScriptedASR:
    """Returns pre-set hypotheses in call order."""

    def __init__(self, hyps: list[str]) -> None:
        self._hyps: Iterator[str] = iter(hyps)

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        return Transcript(text=next(self._hyps), confidence=0.9, audio_ms=1000 * audio.size // sr)


def fake_loader(path: Path, start_s: float | None, end_s: float | None) -> np.ndarray:
    return np.zeros(16_000, dtype=np.float32)  # 1 s


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.jsonl"
    lines = [
        json.dumps({"id": i, "audio_path": f"{i}.wav", "text": ref, "tags": tags})
        for i, ref, _, tags in ROWS
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(manifest: Path, **kw: object):  # type: ignore[no-untyped-def]
    asr = ScriptedASR([hyp for _, _, hyp, _ in ROWS])
    return evaluate_asr(asr, manifest, loader=fake_loader, config_name="test", **kw)  # type: ignore[arg-type]


def test_exact_wer(manifest: Path) -> None:
    report = run(manifest)
    assert report.overall.wer == pytest.approx(0.25)
    assert report.overall.wer_scoring == pytest.approx(1 / 12)
    assert report.overall.n_utterances == 3
    assert report.overall.audio_s == pytest.approx(3.0)
    e = report.overall.errors
    assert (e.substitutions, e.deletions, e.insertions) == (2, 1, 0)


def test_slices(manifest: Path) -> None:
    report = run(manifest)
    assert set(report.slices) == {"code_mixed", "clean", "noisy"}
    assert report.slices["code_mixed"].wer == pytest.approx(2 / 9)
    assert report.slices["clean"].wer == pytest.approx(2 / 8)
    assert report.slices["noisy"].wer_scoring == 0.0


def test_utterances_recorded(manifest: Path) -> None:
    report = run(manifest)
    assert [u.id for u in report.utterances] == ["u1", "u2", "u3"]
    assert report.utterances[0].hyp_norm == "kal 500 rupees de doonga"


def test_limit(manifest: Path) -> None:
    assert run(manifest, limit=2).overall.n_utterances == 2


def test_relative_audio_paths_resolve_against_manifest(manifest: Path) -> None:
    rows = read_manifest(manifest)
    assert rows[0].audio_path == manifest.parent / "u1.wav"


def test_bad_manifest_row_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "audio_path": "x.wav"}\n')
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        read_manifest(bad)
