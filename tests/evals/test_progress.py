from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from codemix.domain.asr_eval import AsrReport, AsrRunMeta
from codemix.evals.stage.progress import ProgressLog

RunEval = Callable[..., AsrReport]
Rows = list[tuple[str, str, str, list[str]]]


def meta(total: int = 3) -> AsrRunMeta:
    return AsrRunMeta(
        config_name="test", model="m", manifest="x.jsonl", total=total, started_at=datetime.now(UTC)
    )


def test_meta_round_trip(tmp_path: Path) -> None:
    log = ProgressLog(tmp_path / "run.jsonl")
    log.start(meta())
    m, utts = log.read()
    assert m is not None and m.total == 3 and utts == []


def test_streams_every_utterance(tmp_path: Path, run_eval: RunEval) -> None:
    log = ProgressLog(tmp_path / "run.jsonl")
    report = run_eval(progress=log)
    m, utts = log.read()
    assert m is not None and m.total == 3
    assert [u.id for u in utts] == ["u1", "u2", "u3"]
    assert tuple(utts) == report.utterances


def test_resume_skips_done_rows(tmp_path: Path, run_eval: RunEval, rows: Rows) -> None:
    log = ProgressLog(tmp_path / "run.jsonl")
    with pytest.raises(StopIteration):  # the ASR "crashes" on the 3rd row
        run_eval([h for _, _, h, _ in rows[:2]], progress=log)

    report = run_eval([rows[2][2]], progress=log, resume=True)  # only row 3 is decoded
    assert [u.id for u in report.utterances] == ["u1", "u2", "u3"]
    assert report.overall.wer == pytest.approx(0.25)


def test_resume_refuses_a_different_run(tmp_path: Path, run_eval: RunEval) -> None:
    log = ProgressLog(tmp_path / "run.jsonl")
    log.start(meta().model_copy(update={"config_name": "other"}))
    with pytest.raises(ValueError, match="different run"):
        run_eval([], progress=log, resume=True)


def test_torn_last_line_is_ignored(tmp_path: Path, run_eval: RunEval) -> None:
    log = ProgressLog(tmp_path / "run.jsonl")
    run_eval(progress=log)
    with log.path.open("a") as f:
        f.write('{"id": "half')
    assert len(log.read()[1]) == 3
