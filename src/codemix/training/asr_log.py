"""The JSONL step log of an ASR LoRA run (Task 10): one `AsrLogLine` per line.

A resumed run first writes an `AsrResumeMark` at its checkpoint step and then replays the
steps after it, so the parser keeps the replayed lines instead of the ones they replace.
"""

from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from codemix.domain.asr_training import (
    AsrLogLine,
    AsrResumeMark,
    AsrTrainLog,
    AsrTrainStep,
    AsrValidPoint,
)
from codemix.training.asr_step import StepResult

LogLine = AsrTrainStep | AsrValidPoint | AsrResumeMark
_LINE: TypeAdapter[LogLine] = TypeAdapter(AsrLogLine)


def append_log(path: str | Path, line: LogLine) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line.model_dump_json() + "\n")


def read_log(path: str | Path) -> AsrTrainLog:
    train: dict[int, AsrTrainStep] = {}
    valid: dict[int, AsrValidPoint] = {}
    resumed: list[int] = []
    skipped = 0
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            line = _LINE.validate_json(raw)
        except ValidationError:
            skipped += 1
            continue
        if isinstance(line, AsrResumeMark):
            resumed.append(line.step)
            train = {s: p for s, p in train.items() if s <= line.step}
            valid = {s: p for s, p in valid.items() if s <= line.step}
        elif isinstance(line, AsrTrainStep):
            train[line.step] = line
        else:
            valid[line.step] = line
    return AsrTrainLog(
        train=tuple(train[s] for s in sorted(train)),
        valid=tuple(valid[s] for s in sorted(valid)),
        resumed_at=tuple(resumed),
        skipped_lines=skipped,
    )


def window_line(
    step: int, window: Sequence[StepResult], *, epoch: float, elapsed_s: float
) -> AsrTrainStep:
    """The log line for the optimizer steps since the last one; the lr is the latest step's."""
    return AsrTrainStep(
        step=step,
        epoch=epoch,
        loss=sum(r.loss for r in window) / len(window),
        lr=window[-1].lr,
        sec_per_step=sum(r.seconds for r in window) / len(window),
        elapsed_s=elapsed_s,
    )
