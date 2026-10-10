"""Corpus-level WER / CER on already-normalized text."""

from collections.abc import Sequence

import jiwer

from codemix.domain.asr_eval import ErrorCounts


def _check(refs: Sequence[str], hyps: Sequence[str]) -> None:
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")


def error_counts(refs: Sequence[str], hyps: Sequence[str]) -> ErrorCounts:
    _check(refs, hyps)
    out = jiwer.process_words(list(refs), list(hyps))
    return ErrorCounts(
        hits=out.hits,
        substitutions=out.substitutions,
        deletions=out.deletions,
        insertions=out.insertions,
    )


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    return error_counts(refs, hyps).rate


def cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    _check(refs, hyps)
    return float(jiwer.cer(list(refs), list(hyps)))
