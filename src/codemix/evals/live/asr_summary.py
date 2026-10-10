"""Builds the dashboard's live summary from a progress log."""

from collections.abc import Sequence
from datetime import datetime, timedelta

from codemix.domain.asr_eval import AsrRunMeta, AsrUtterance, ErrorCounts
from codemix.domain.asr_live import AsrLiveSummary, HistoryPoint
from codemix.evals.metrics.asr_slices import aggregate, by_tag

RATE_WINDOW = timedelta(minutes=10)
MIN_WINDOW_RESULTS = 5


def _rate_per_min(meta: AsrRunMeta, utts: Sequence[AsrUtterance], now: datetime) -> float | None:
    """Throughput over the last 10 minutes (falls back to the whole run when sparse)."""
    if not utts:
        return None
    window = [u for u in utts if u.finished_at >= now - RATE_WINDOW]
    if len(window) >= MIN_WINDOW_RESULTS:
        span = (now - min(u.finished_at for u in window)).total_seconds()
        return len(window) / (span / 60) if span > 0 else None
    span = (now - meta.started_at).total_seconds()
    return len(utts) / (span / 60) if span > 0 else None


def _history(utts: Sequence[AsrUtterance], points: int) -> tuple[HistoryPoint, ...]:
    step = max(1, len(utts) // points)
    words = scoring = ErrorCounts.zero()
    out = []
    for i, u in enumerate(utts, start=1):
        words, scoring = words + u.words, scoring + u.words_scoring
        if i % step == 0 or i == len(utts):
            out.append(HistoryPoint(done=i, wer=words.rate, wer_scoring=scoring.rate))
    return tuple(out)


def summarize(
    meta: AsrRunMeta,
    utts: Sequence[AsrUtterance],
    *,
    now: datetime,
    recent: int = 12,
    worst: int = 6,
    history_points: int = 120,
) -> AsrLiveSummary:
    rate = _rate_per_min(meta, utts, now)
    remaining = max(0, meta.total - len(utts))
    audio_s = sum(u.audio_s for u in utts)
    return AsrLiveSummary(
        meta=meta,
        updated_at=now,
        last_result_at=utts[-1].finished_at if utts else None,
        done=len(utts),
        total=meta.total,
        elapsed_s=(now - meta.started_at).total_seconds(),
        rate_per_min=rate,
        eta_s=remaining / rate * 60 if rate else None,
        rtf=sum(u.decode_s for u in utts) / audio_s if audio_s else None,
        overall=aggregate(utts) if utts else None,
        slices=by_tag(utts),
        history=_history(utts, history_points),
        recent=tuple(reversed(utts[-recent:])),
        worst=tuple(sorted(utts, key=lambda u: -u.words.insertions)[:worst]),
    )
