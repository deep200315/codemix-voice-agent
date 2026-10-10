"""Aggregates per-utterance error counts into slice metrics (sums, so it is incremental)."""

from collections.abc import Sequence
from functools import reduce

from codemix.domain.asr_eval import AsrSliceMetrics, AsrUtterance, ErrorCounts


def _total(counts: Sequence[ErrorCounts]) -> ErrorCounts:
    return reduce(lambda a, b: a + b, counts, ErrorCounts.zero())


def aggregate(utts: Sequence[AsrUtterance]) -> AsrSliceMetrics:
    words = _total([u.words for u in utts])
    return AsrSliceMetrics(
        n_utterances=len(utts),
        audio_s=sum(u.audio_s for u in utts),
        wer=words.rate,
        wer_scoring=_total([u.words_scoring for u in utts]).rate,
        cer=_total([u.chars for u in utts]).rate,
        errors=words,
    )


def by_tag(utts: Sequence[AsrUtterance]) -> dict[str, AsrSliceMetrics]:
    tags = sorted({t for u in utts for t in u.tags})
    return {t: aggregate([u for u in utts if t in u.tags]) for t in tags}


def split_loops(
    utts: Sequence[AsrUtterance],
) -> tuple[list[AsrUtterance], list[AsrUtterance]]:
    """(looping, rest): a clip 'loops' when it inserts more words than the reference has."""
    looping = [u for u in utts if u.words.insertions > u.words.ref_words]
    return looping, [u for u in utts if u.words.insertions <= u.words.ref_words]
