"""Parses `mlx_lm lora` console output into a `TrainingLog`.

mlx-lm 0.32 prints a rich table ("  10    1.234 ▼    1,234    12.3k", "  20    val 1.111
2.00s") with ANSI colours even when piped; releases before 0.31 printed
"Iter 10: Train loss 1.234, ...". Both are accepted so an upgrade doesn't silently
produce an empty curve.
"""

import math
import re

from codemix.domain.training import LossPoint, TrainingLog

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_NUM = r"([-+]?(?:nan|inf|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?))"
_TRAIN_ROW = re.compile(rf"^\s*(\d+)\s+{_NUM}\s+[▼▲]\s+([\d,.]+)\s+[\d.]+k\s*$")
_VAL_ROW = re.compile(rf"^\s*(\d+)\s+val\s+{_NUM}\s+([\d.]+)s\s*$")
_TRAIN_OLD = re.compile(rf"Iter (\d+): Train loss {_NUM}(?:.*?Tokens/sec ([\d.]+))?")
_VAL_OLD = re.compile(rf"Iter (\d+): Val loss {_NUM}(?:, Val took ([\d.]+)s)?")
_TEST = re.compile(rf"Test loss {_NUM}, Test ppl {_NUM}")
_TRAINABLE = re.compile(r"Trainable parameters: (.+?)\s*$")
_SAVE_ROW = re.compile(r"^\s*save\s+(\S+\.safetensors)\s*$")
_SAVE_OLD = re.compile(r"Saved adapter weights to \S+ and (\S+?)\.?$")
_TRUNCATED = "Some sequences are longer than"


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def _float(raw: str) -> float | None:
    value = float(raw)
    return value if math.isfinite(value) else None


def _point(it: str, loss: str, extra: str | None, *, timing: bool) -> LossPoint | None:
    value = _float(loss)
    if value is None:
        return None
    number = float(extra.replace(",", "")) if extra else None
    return LossPoint(
        iteration=int(it),
        loss=value,
        tokens_per_s=None if timing else number,
        seconds=number if timing else None,
    )


def parse_training_log(text: str) -> TrainingLog:
    curves: dict[str, list[LossPoint]] = {"train": [], "val": []}
    checkpoints: list[str] = []
    fields: dict[str, object] = {}
    truncated = nans = 0
    for line in re.split(r"[\r\n]+", strip_ansi(text)):
        if _TRUNCATED in line:
            truncated += 1
        elif (m := _VAL_ROW.match(line) or _VAL_OLD.search(line)) or (
            m := _TRAIN_ROW.match(line) or _TRAIN_OLD.search(line)
        ):
            is_val = m.re in (_VAL_ROW, _VAL_OLD)
            point = _point(*m.groups(), timing=is_val)
            if point is None:
                nans += 1
            else:
                curves["val" if is_val else "train"].append(point)
        elif m := _TEST.search(line):
            fields["test_loss"], fields["test_ppl"] = _float(m[1]), _float(m[2])
        elif m := _TRAINABLE.search(line):
            fields["trainable"] = m[1]
        elif m := _SAVE_ROW.match(line) or _SAVE_OLD.search(line):
            checkpoints.append(m[1])
    return TrainingLog(
        train=tuple(curves["train"]),
        val=tuple(curves["val"]),
        checkpoints=tuple(checkpoints),
        truncation_warnings=truncated,
        nan_losses=nans,
        **fields,
    )
