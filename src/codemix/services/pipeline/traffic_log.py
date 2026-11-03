"""Append-only JSONL log of served turns, and the PipelineResult -> TrafficRecord mapping.

A `TrafficObserver` on the pipeline appends `record_from_result(...)` after every turn; the
drift job, the review queue and shadow replay read it back. Audio is stored by reference only.

Route and guard come from the trace when the router / guard record them (the last ROUTE
span's `route`, so the fallback cap's handoff wins over the router's clarify; GUARD span
attribute `triggered`, `violations` or `n_violations`); without a router the route is
inferred: no speech -> CLARIFY, an LLM span -> SMALL, a canned handoff -> HUMAN.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from pydantic import ValidationError

from codemix.domain.enums import Action, Lang, Route, StageName
from codemix.domain.trace import Trace
from codemix.domain.traffic import TrafficRecord, TurnFlags
from codemix.services.pipeline.pipeline import PipelineResult

DEFAULT_TAU = 0.5  # RouterConfig.asr_confidence_tau's default
GUARD_KEYS = ("triggered", "violations", "n_violations")


class TrafficLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def append(self, record: TrafficRecord) -> None:
        line = record.model_dump_json() + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def read(self) -> list[TrafficRecord]:
        if not self.path.exists():
            return []
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        records = []
        for i, line in enumerate(lines):
            try:
                records.append(TrafficRecord.model_validate_json(line))
            except ValidationError:
                if i == len(lines) - 1:  # torn write while the server is still appending
                    break
                raise
        return records


def config_version(trace: Trace) -> str:
    """Short hash of the per-stage model versions; changes whenever any model or adapter does."""
    versions = sorted({f"{s.stage}={s.model_version}" for s in trace.spans if s.model_version})
    return hashlib.sha256("|".join(versions).encode()).hexdigest()[:12] if versions else ""


def _stage_ms(trace: Trace) -> dict[StageName, float]:
    out: dict[StageName, float] = {}
    for s in trace.spans:  # a stage can run twice (cascade retry): add them up
        out[s.stage] = out.get(s.stage, 0.0) + s.ms
    return out


def _route(result: PipelineResult) -> Route | None:
    spans = [s for s in result.trace.spans if s.stage is StageName.ROUTE]
    raw = spans[-1].attributes.get("route") if spans else None
    if isinstance(raw, str):
        try:
            return Route(raw)
        except ValueError:
            pass
    if result.transcript is None:
        return Route.CLARIFY
    if result.trace.span(StageName.LLM) is not None:
        return Route.SMALL
    return Route.HUMAN if result.reply.action is Action.ESCALATE_HUMAN else None


def _call_language(trace: Trace) -> Lang | None:
    """The language the LID stage settled on for this turn (it also covers typed turns)."""
    span = trace.span(StageName.LID)
    raw = span.attributes.get("lang") if span else None
    try:
        return Lang(raw) if isinstance(raw, str) else None
    except ValueError:
        return None


def _guard_triggered(trace: Trace) -> bool:
    span = trace.span(StageName.GUARD)
    return span is not None and any(bool(span.attributes.get(k)) for k in GUARD_KEYS)


def record_from_result(
    result: PipelineResult,
    session_id: str,
    config_name: str,
    *,
    lang: Lang | None = None,
    audio_ref: str | None = None,
    reply_audio_ref: str | None = None,
    ts: datetime | None = None,
    low_confidence_tau: float = DEFAULT_TAU,
) -> TrafficRecord:
    transcript = result.transcript
    tags = transcript.lang_tags if transcript else ()
    route = _route(result)
    flags = TurnFlags(
        low_confidence=transcript is not None and transcript.confidence < low_confidence_tau,
        guard_triggered=_guard_triggered(result.trace),
        handoff=result.reply.action is Action.ESCALATE_HUMAN or route is Route.HUMAN,
    )
    return TrafficRecord(
        session_id=session_id,
        ts=ts or datetime.now(UTC),
        config_name=config_name,
        config_version=config_version(result.trace),
        trace_id=result.trace.trace_id,
        lang=lang or _call_language(result.trace) or (tags[0] if tags else None),
        transcript=transcript,
        reply=result.reply,
        stage_ms=_stage_ms(result.trace),
        cold=any(s.cold for s in result.trace.spans),
        route=route,
        flags=flags,
        audio_ref=audio_ref,
        reply_audio_ref=reply_audio_ref,
        trace=result.trace,
    )


class TrafficObserver:
    """Pipeline observer that logs every finished turn (plan.md §8.5, step 1)."""

    def __init__(self, log: TrafficLog, config_name: str) -> None:
        self.log = log
        self.config_name = config_name

    def on_result(self, result: PipelineResult, *, session_id: str) -> None:
        self.log.append(record_from_result(result, session_id, self.config_name))
