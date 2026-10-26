"""ASR manifest rows -> Whisper training examples: label ids, filters, subsets (Task 10).

Labels are the tokenizer's ids for `normalize(text)` (the script mix is kept; eval normalizes
the same way) behind Whisper's prompt <|startoftranscript|><|hi|><|transcribe|><|notimestamps|>
and followed by <|endoftext|>. Log-mel features are computed per batch (asr_batches.py):
90 h of them would not fit in memory.
"""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from codemix.audio.io import audio_duration_s
from codemix.domain.asr_eval import AsrManifestRow
from codemix.domain.asr_training import AsrDataStats
from codemix.text.normalize import normalize


@dataclass(frozen=True)
class AsrExample:
    row: AsrManifestRow
    labels: tuple[int, ...]
    audio_s: float


def row_duration_s(row: AsrManifestRow) -> float:
    if row.start_s is not None and row.end_s is not None:
        return row.end_s - row.start_s
    end = row.end_s if row.end_s is not None else audio_duration_s(row.audio_path)
    return end - (row.start_s or 0.0)


def subset(
    examples: Sequence[AsrExample],
    *,
    max_rows: int | None = None,
    max_hours: float | None = None,
    seed: int = 0,
) -> tuple[list[AsrExample], int]:
    """(a seeded random subset within both caps, in the original order; how many were left)."""
    if max_rows is None and max_hours is None:
        return list(examples), 0
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    limit_s = max_hours * 3600 if max_hours is not None else float("inf")
    picked: list[int] = []
    seconds = 0.0
    for i in order:
        if max_rows is not None and len(picked) >= max_rows:
            break
        if seconds + examples[i].audio_s > limit_s:
            break
        picked.append(i)
        seconds += examples[i].audio_s
    return [examples[i] for i in sorted(picked)], len(examples) - len(picked)


def _p99(values: list[float]) -> float | None:
    return sorted(values)[round(0.99 * (len(values) - 1))] if values else None


def prepare_examples(
    rows: Sequence[AsrManifestRow],
    tokenizer: Any,
    *,
    max_audio_s: float = 30.0,
    max_label_tokens: int = 448,
    max_rows: int | None = None,
    max_hours: float | None = None,
    seed: int = 0,
) -> tuple[list[AsrExample], AsrDataStats]:
    """Drop empty, over-long (Whisper sees 30 s) and over-448-token rows, then subset.

    The decoder sees the labels minus their start token, so `max_label_tokens` bounds that.
    """
    drops: Counter[str] = Counter()
    examples = []
    for row in rows:
        text = normalize(row.text)
        if not text:
            drops["empty_text"] += 1
            continue
        audio_s = row_duration_s(row)
        if audio_s > max_audio_s:
            drops["too_long"] += 1
            continue
        labels = tuple(int(i) for i in tokenizer(text).input_ids)
        if len(labels) - 1 > max_label_tokens:
            drops["too_many_tokens"] += 1
            continue
        examples.append(AsrExample(row=row, labels=labels, audio_s=audio_s))
    examples, not_sampled = subset(examples, max_rows=max_rows, max_hours=max_hours, seed=seed)
    overhead = len(tokenizer.prefix_tokens) + 1  # the prompt and <|endoftext|>
    return examples, AsrDataStats(
        rows=len(rows),
        kept=len(examples),
        not_sampled=not_sampled,
        audio_hours=sum(ex.audio_s for ex in examples) / 3600,
        tokens_per_s_p99=_p99([(len(ex.labels) - overhead) / ex.audio_s for ex in examples]),
        **drops,
    )
