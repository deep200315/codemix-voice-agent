"""`PipelineObserver` that ships every finished turn to tracing and metrics.

Telemetry must never break a call: any failure here is logged and swallowed.
"""

import logging
from collections import OrderedDict
from collections.abc import Callable
from threading import Lock

from opentelemetry.trace import Tracer

from codemix.domain.trace import AttrValue
from codemix.ops.telemetry.attributes import span_cost
from codemix.ops.telemetry.metrics import TelemetryMetrics
from codemix.ops.telemetry.tracing import export_trace
from codemix.services.pipeline.pipeline import PipelineResult
from codemix.text.pii import redact_pii

AudioRef = Callable[[PipelineResult, str], str | None]  # (result, session_id) -> URI
CostFn = Callable[[PipelineResult], float]

logger = logging.getLogger(__name__)


def _trace_cost(result: PipelineResult) -> float:
    return span_cost(result.trace)


def call_attributes(
    result: PipelineResult, session_id: str, audio_ref: AudioRef | None = None
) -> dict[str, AttrValue]:
    """Root-span attributes: PII-redacted input/output, reply fields, audio by reference."""
    reply = result.reply
    attrs: dict[str, AttrValue] = {
        "session.id": session_id,
        "output.value": redact_pii(reply.to_json()),
        "reply.emotion": str(reply.emotion),
        "reply.action": str(reply.action),
        "reply.citations": ",".join(reply.citations),
        "audio.sample_rate": result.sample_rate,
        "audio.duration_s": result.audio.shape[-1] / result.sample_rate,
    }
    if result.transcript is not None:
        attrs["input.value"] = redact_pii(result.transcript.text)
        attrs["transcript.confidence"] = result.transcript.confidence
    ref = audio_ref(result, session_id) if audio_ref is not None else None
    if ref:
        attrs["audio.ref"] = ref
    return attrs


class TelemetryObserver:
    def __init__(
        self,
        tracer: Tracer | None,
        metrics: TelemetryMetrics | None,
        *,
        cost: CostFn = _trace_cost,
        audio_ref: AudioRef | None = None,
        max_sessions: int = 10_000,
    ) -> None:
        self.tracer = tracer
        self.metrics = metrics
        self.cost = cost
        self.audio_ref = audio_ref
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, None] = OrderedDict()  # recent ids, to count calls
        self._lock = Lock()

    def _is_new_call(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._sessions:
                self._sessions.move_to_end(session_id)
                return False
            self._sessions[session_id] = None
            if len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return True

    def on_result(self, result: PipelineResult, *, session_id: str) -> None:
        if self.tracer is not None:
            try:
                attrs = call_attributes(result, session_id, self.audio_ref)
                export_trace(result.trace, tracer=self.tracer, attributes=attrs)
            except Exception:
                logger.exception("trace export failed for session %s", session_id)
        if self.metrics is not None:
            try:
                new_call = self._is_new_call(session_id)
                self.metrics.record_result(result, cost_inr=self.cost(result), new_call=new_call)
            except Exception:
                logger.exception("metrics update failed for session %s", session_id)
