"""Calls for GET /v1/calls: the turn log's records grouped by session and folded into summaries."""

from collections import Counter
from collections.abc import Iterable, Sequence

from codemix.apps.server.schemas import CallSummary, FlagCounts
from codemix.domain.traffic import TrafficRecord


def group_calls(records: Iterable[TrafficRecord]) -> dict[str, list[TrafficRecord]]:
    """Turns per session in log order; sessions in order of their first turn."""
    calls: dict[str, list[TrafficRecord]] = {}
    for rec in records:
        calls.setdefault(rec.session_id, []).append(rec)
    return calls


def summarize(turns: Sequence[TrafficRecord]) -> CallSummary:
    """One call's row: counts over its turns, the config and language it ended up in."""
    first, last = turns[0], turns[-1]
    routes = Counter(r.route for r in turns if r.route is not None)
    flags = FlagCounts(
        low_confidence=sum(r.flags.low_confidence for r in turns),
        guard_triggered=sum(r.flags.guard_triggered for r in turns),
        handoff=sum(r.flags.handoff for r in turns),
    )
    return CallSummary(
        session_id=first.session_id,
        config_name=last.config_name,
        started_at=first.ts,
        last_at=last.ts,
        turns=len(turns),
        lang=next((r.lang for r in reversed(turns) if r.lang is not None), None),
        total_ms=sum(r.latency_ms for r in turns),
        routes=dict(routes),
        flags=flags,
        first_caller_text=next((r.transcript.text for r in turns if r.transcript), ""),
    )


def list_calls(
    records: Iterable[TrafficRecord], *, limit: int, config: str | None = None
) -> list[CallSummary]:
    """Newest call first, optionally only those on `config`."""
    calls = [summarize(turns) for turns in group_calls(records).values()]
    if config is not None:
        calls = [c for c in calls if c.config_name == config]
    calls.sort(key=lambda c: c.last_at, reverse=True)
    return calls[:limit]
