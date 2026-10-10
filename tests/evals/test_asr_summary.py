from datetime import UTC, datetime

from codemix.domain.asr_eval import AsrUtterance, ErrorCounts
from codemix.evals.metrics.asr_slices import split_loops
from codemix.evals.stage.asr_summary import summarize_report, to_markdown


def utt(i: int, hits: int, ins: int) -> AsrUtterance:
    w = ErrorCounts(hits=hits, substitutions=4 - hits, deletions=0, insertions=ins)
    return AsrUtterance(
        id=f"u{i}",
        tags=("mucs",),
        audio_s=4.0,
        ref_norm="a b c d",
        hyp_norm="x",
        hyp_raw="x",
        confidence=0.5,
        words=w,
        words_scoring=w,
        chars=w,
        decode_s=1.0,
        finished_at=datetime.now(UTC),
    )


def test_split_loops() -> None:
    looping, rest = split_loops([utt(1, 4, 0), utt(2, 2, 9)])
    assert [u.id for u in looping] == ["u2"] and [u.id for u in rest] == ["u1"]


def test_summary_and_markdown(run_eval) -> None:  # type: ignore[no-untyped-def]
    s = summarize_report(run_eval())
    assert s.overall.n_utterances == 3 and s.looping_clips == 0
    assert s.wer_without_loops == s.overall.wer
    md = to_markdown(s)
    assert "| WER |" in md and "code_mixed" in md and "25.0%" in md
