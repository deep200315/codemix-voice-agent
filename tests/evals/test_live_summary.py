from datetime import UTC, datetime, timedelta

import pytest

from codemix.domain.asr_eval import AsrRunMeta, AsrUtterance, ErrorCounts
from codemix.evals.live.asr_summary import summarize

T0 = datetime(2026, 10, 10, 22, 0, tzinfo=UTC)


def utt(i: int, errors: int, minutes: float) -> AsrUtterance:
    words = ErrorCounts(hits=4 - errors, substitutions=errors, deletions=0, insertions=0)
    return AsrUtterance(
        id=f"u{i}",
        tags=("mucs", "code_mixed" if i % 2 else "monolingual"),
        audio_s=5.0,
        ref_norm="a b c d",
        hyp_norm="a b c d",
        hyp_raw="a b c d",
        confidence=0.5,
        words=words,
        words_scoring=words,
        chars=words,
        decode_s=2.0,
        finished_at=T0 + timedelta(minutes=minutes),
    )


def test_summary_counts_eta_and_metrics() -> None:
    meta = AsrRunMeta(config_name="b", model="m", manifest="x", total=10, started_at=T0)
    utts = [utt(1, 1, 1.0), utt(2, 0, 2.0)]  # 2 done after 2 minutes
    s = summarize(meta, utts, now=T0 + timedelta(minutes=2))
    assert (s.done, s.total) == (2, 10)
    assert s.rate_per_min == pytest.approx(1.0)
    assert s.eta_s == pytest.approx(8 * 60)
    assert s.rtf == pytest.approx(4.0 / 10.0)
    assert s.overall is not None and s.overall.wer == pytest.approx(1 / 8)
    assert set(s.slices) == {"mucs", "code_mixed", "monolingual"}
    assert [u.id for u in s.recent] == ["u2", "u1"]  # newest first
    assert s.history[-1].done == 2


def test_summary_before_first_result() -> None:
    meta = AsrRunMeta(config_name="b", model="m", manifest="x", total=10, started_at=T0)
    s = summarize(meta, [], now=T0)
    assert s.done == 0 and s.overall is None and s.eta_s is None
