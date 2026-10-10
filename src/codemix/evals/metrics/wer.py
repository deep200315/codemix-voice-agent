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


def utterance_counts(ref: str, hyp: str, *, chars: bool = False) -> ErrorCounts:
    """Counts for one pair; an empty reference makes every hypothesis unit an insertion."""
    if not ref.strip():
        units = list(hyp.replace(" ", "")) if chars else hyp.split()
        return ErrorCounts(hits=0, substitutions=0, deletions=0, insertions=len(units))
    out = (jiwer.process_characters if chars else jiwer.process_words)(ref, hyp)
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
