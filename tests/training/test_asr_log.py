from pathlib import Path

from codemix.domain.asr_training import AsrResumeMark, AsrTrainLog, AsrTrainStep, AsrValidPoint
from codemix.training.asr_log import append_log, read_log


def _step(step: int, loss: float) -> AsrTrainStep:
    return AsrTrainStep(
        step=step, epoch=step / 100, loss=loss, lr=1e-4, sec_per_step=2.0, elapsed_s=2.0 * step
    )


def _valid(step: int, wer: float | None, loss: float = 1.0) -> AsrValidPoint:
    return AsrValidPoint(step=step, loss=loss, wer=wer, n_utterances=4, seconds=1.0)


def test_log_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "run" / "train_log.jsonl"
    for line in (_step(10, 2.0), _step(20, 1.5), _valid(20, 0.8), _step(30, 1.2), _valid(30, 0.6)):
        append_log(path, line)
    log = read_log(path)
    assert [p.step for p in log.train] == [10, 20, 30]
    assert log.best_valid == _valid(30, 0.6)
    assert AsrTrainLog.model_validate_json(log.model_dump_json()) == log


def test_resume_replaces_replayed_steps_and_skips_a_torn_line(tmp_path: Path) -> None:
    path = tmp_path / "train_log.jsonl"
    for line in (_step(10, 2.0), _step(20, 1.5), _step(30, 9.9), _valid(30, 0.9)):
        append_log(path, line)
    with path.open("a", encoding="utf-8") as f:
        f.write('{"kind": "train", "step": 4')  # power cut mid-write
        f.write("\n")
    for line in (AsrResumeMark(step=20), _step(30, 1.1), _step(40, 1.0)):
        append_log(path, line)
    log = read_log(path)
    assert [(p.step, p.loss) for p in log.train] == [(10, 2.0), (20, 1.5), (30, 1.1), (40, 1.0)]
    assert log.valid == ()
    assert log.resumed_at == (20,)
    assert log.skipped_lines == 1


def test_best_valid_falls_back_to_loss(tmp_path: Path) -> None:
    path = tmp_path / "train_log.jsonl"
    append_log(path, _valid(10, None, loss=2.0))
    append_log(path, _valid(20, None, loss=1.0))
    best = read_log(path).best_valid
    assert best is not None and best.step == 20
