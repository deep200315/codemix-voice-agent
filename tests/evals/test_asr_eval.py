from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.domain.asr_eval import AsrReport
from codemix.evals.stage.asr import read_manifest

RunEval = Callable[..., AsrReport]


def test_exact_wer(run_eval: RunEval) -> None:
    report = run_eval()
    assert report.overall.wer == pytest.approx(0.25)
    assert report.overall.wer_scoring == pytest.approx(1 / 12)
    assert report.overall.n_utterances == 3
    assert report.overall.audio_s == pytest.approx(3.0)
    e = report.overall.errors
    assert (e.substitutions, e.deletions, e.insertions) == (2, 1, 0)


def test_slices(run_eval: RunEval) -> None:
    report = run_eval()
    assert set(report.slices) == {"code_mixed", "clean", "noisy"}
    assert report.slices["code_mixed"].wer == pytest.approx(2 / 9)
    assert report.slices["clean"].wer == pytest.approx(2 / 8)
    assert report.slices["noisy"].wer_scoring == 0.0


def test_utterances_recorded(run_eval: RunEval) -> None:
    report = run_eval()
    assert [u.id for u in report.utterances] == ["u1", "u2", "u3"]
    assert report.utterances[0].hyp_norm == "kal 500 rupees de doonga"


def test_limit(run_eval: RunEval) -> None:
    assert run_eval(limit=2).overall.n_utterances == 2


def test_relative_audio_paths_resolve_against_manifest(manifest: Path) -> None:
    rows = read_manifest(manifest)
    assert rows[0].audio_path == manifest.parent / "u1.wav"


def test_bad_manifest_row_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "audio_path": "x.wav"}\n')
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        read_manifest(bad)
