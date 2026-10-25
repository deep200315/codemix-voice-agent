"""Pick the turns a human should look at and push them to a review queue (plan.md §8.5).

Low-confidence turns, guard triggers, human handoffs and failed agent-eval cases become
`ReviewItem`s. Corrected items are exported by `ops.relabel` as the next fine-tuning round's
data; see ops/FEEDBACK.md for the whole loop.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Iterator

from codemix.config.settings import get_settings
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.evals import CaseResult, SuiteReport
from codemix.domain.review import ReviewItem, ReviewReason
from codemix.domain.traffic import TrafficRecord
from codemix.ops.review_queue import JsonlReviewQueue, ReviewQueue


def default_queue() -> JsonlReviewQueue:
    return JsonlReviewQueue(get_settings().data_dir / "review" / "queue.jsonl")


def flag_reasons(record: TrafficRecord) -> tuple[ReviewReason, ...]:
    f = record.flags
    reasons: list[ReviewReason] = []
    if f.low_confidence:
        reasons.append("low_confidence")
    if f.guard_triggered:
        reasons.append("guard_triggered")
    if f.handoff:
        reasons.append("handoff")
    return tuple(reasons)


def _with_history(
    records: Iterable[TrafficRecord],
) -> Iterator[tuple[TrafficRecord, tuple[Turn, ...]]]:
    """Each record with the earlier turns of its session (records in log order)."""
    sessions: dict[str, list[Turn]] = defaultdict(list)
    for r in records:
        turns = sessions[r.session_id]
        yield r, tuple(turns)
        if r.transcript is not None:
            turns.append(Turn(speaker=Speaker.USER, text=r.transcript.text, lang=r.lang))
        reply = r.reply
        turns.append(
            Turn(
                speaker=Speaker.AGENT,
                text=reply.text,
                emotion=reply.emotion,
                action=reply.action,
                lang=r.lang,
            )
        )


def turn_item(
    record: TrafficRecord, reasons: tuple[ReviewReason, ...], history: tuple[Turn, ...] = ()
) -> ReviewItem:
    key = record.trace_id or f"{record.session_id}|{record.ts.isoformat()}"
    t = record.transcript
    return ReviewItem(
        id="turn-" + hashlib.sha256(key.encode()).hexdigest()[:16],
        reasons=reasons,
        config_name=record.config_name,
        session_id=record.session_id,
        ts=record.ts,
        history=history,
        caller_text=t.text if t else "",
        asr_confidence=t.confidence if t else None,
        reply=record.reply,
        audio_ref=record.audio_ref,
    )


def case_item(case: CaseResult, config_name: str) -> ReviewItem:
    return ReviewItem(
        id=f"case-{config_name}-{case.case_id}",
        reasons=("failed_eval",),
        config_name=config_name,
        case_id=case.case_id,
        failures=case.failures,
    )


def select_for_review(
    records: Iterable[TrafficRecord], *, suites: Iterable[SuiteReport] = ()
) -> list[ReviewItem]:
    """Flagged turns of a traffic window (with their call history) plus failed eval cases."""
    items = [
        turn_item(r, reasons, history)
        for r, history in _with_history(records)
        if (reasons := flag_reasons(r))
    ]
    items += [case_item(c, s.config_name) for s in suites for c in s.results if not c.success]
    return items


def push_for_review(
    records: Iterable[TrafficRecord],
    reason: ReviewReason,
    *,
    queue: ReviewQueue | None = None,
) -> int:
    """Queue these turns for `reason` (e.g. "drift"); history comes from the turns given."""
    items = [turn_item(r, (reason,), history) for r, history in _with_history(records)]
    return (queue or default_queue()).push(items)
