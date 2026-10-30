"""Per-stage latency tracer with cold/warm flags (Task 9, Review Focus #5).

A `Tracer` lives as long as the components it times (one per `Pipeline`). The first span of
each stage it ever records is flagged `cold=True`: that call pays for lazy model loads, JIT
and cache warm-up, so reports must keep it apart from the warm calls instead of averaging
it away.
"""

import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from threading import Lock

from codemix.domain.enums import StageName
from codemix.domain.trace import AttrValue, StageSpan, Trace


class SpanHandle:
    """Mutable attributes for the span being timed, and the clock it started on."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.attributes: dict[str, AttrValue] = {}

    def set(self, key: str, value: AttrValue) -> None:
        self.attributes[key] = value

    def elapsed_ms(self) -> float:
        """Milliseconds since the span started, for marks inside a stage (the first audio)."""
        return 1000 * (time.perf_counter() - self.started)


class Tracer:
    def __init__(self, versions: Mapping[StageName, str] | None = None) -> None:
        self.versions = dict(versions or {})
        self._warm: set[StageName] = set()
        self._lock = Lock()

    def claim_cold(self, stage: StageName) -> bool:
        """True exactly once per stage for this tracer."""
        with self._lock:
            cold = stage not in self._warm
            self._warm.add(stage)
            return cold

    def trace(self, trace_id: str | None = None) -> "TraceRecorder":
        return TraceRecorder(self, trace_id or uuid.uuid4().hex)


class TraceRecorder:
    """Collects the spans of one pipeline call."""

    def __init__(self, tracer: Tracer, trace_id: str) -> None:
        self.tracer = tracer
        self.trace_id = trace_id
        self._spans: list[StageSpan] = []

    @contextmanager
    def stage(self, name: StageName) -> Iterator[SpanHandle]:
        """Time the enclosed block as one span; it is recorded even if the block raises."""
        cold = self.tracer.claim_cold(name)
        handle = SpanHandle()
        try:
            yield handle
        finally:
            self._spans.append(
                StageSpan(
                    stage=name,
                    ms=handle.elapsed_ms(),
                    cold=cold,
                    model_version=self.tracer.versions.get(name),
                    attributes=handle.attributes,
                )
            )

    def build(self) -> Trace:
        return Trace(trace_id=self.trace_id, spans=tuple(self._spans))
