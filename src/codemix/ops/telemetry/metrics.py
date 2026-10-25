"""Prometheus metrics for the agent (plan.md §8.1), on a registry of their own."""

import socketserver
from threading import Thread
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, make_wsgi_app

from codemix.domain.enums import Action
from codemix.ops.telemetry.attributes import (
    guard_triggered,
    lang_of,
    route_of,
    schema_failures,
)
from codemix.services.pipeline.pipeline import PipelineResult

# plan.md §2.4. Stages without a budget (lid, route, guard) are measured but not alerted on.
STAGE_BUDGET_MS: dict[str, float] = {"vad": 300, "asr": 250, "rag": 30, "llm": 600, "tts": 300}
# Every budget is a bucket edge, so "p95 over budget" is read off a bucket boundary.
LATENCY_BUCKETS_MS = (5, 10, 20, 30, 50, 100, 150, 250, 300, 400, 600, 800, 1000, 1500, 3000)
CONFIDENCE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)


class TelemetryMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = r = registry or CollectorRegistry()
        self.stage_latency = Histogram(
            "stage_latency_ms",
            "Stage latency (ms)",
            ["stage"],
            buckets=LATENCY_BUCKETS_MS,
            registry=r,
        )
        self.stage_budget = Gauge(
            "stage_latency_budget_ms", "Latency budget per stage (ms)", ["stage"], registry=r
        )
        self.route = Counter("route_total", "Turns by route", ["route"], registry=r)
        self.schema_fail = Counter("schema_fail_total", "Schema-invalid LLM replies", registry=r)
        self.guard_trigger = Counter("guard_trigger_total", "Turns the guard flagged", registry=r)
        self.escalation = Counter("escalation_total", "Turns handed to a human", registry=r)
        self.asr_confidence = Histogram(
            "asr_confidence", "ASR confidence", buckets=CONFIDENCE_BUCKETS, registry=r
        )
        self.language_mix = Counter(
            "language_mix_total", "Caller turns by language mix", ["lang"], registry=r
        )
        self.call_cost = Counter("call_cost_inr_total", "Spend (INR)", registry=r)
        self.calls = Counter("calls_total", "Calls (sessions) started", registry=r)
        self.turns = Counter("turns_total", "Pipeline turns", registry=r)
        for stage, ms in STAGE_BUDGET_MS.items():
            self.stage_budget.labels(stage=stage).set(ms)

    def record_result(
        self, result: PipelineResult, *, cost_inr: float = 0.0, new_call: bool = False
    ) -> None:
        """Count one finished turn. `new_call` marks the first turn of a session."""
        self.turns.inc()
        if new_call:
            self.calls.inc()
        for span in result.trace.spans:
            self.stage_latency.labels(stage=str(span.stage)).observe(span.ms)
        self.route.labels(route=str(route_of(result))).inc()
        self.schema_fail.inc(schema_failures(result.trace))
        if guard_triggered(result.trace):
            self.guard_trigger.inc()
        if result.reply.action is Action.ESCALATE_HUMAN:
            self.escalation.inc()
        if result.transcript is not None:
            self.asr_confidence.observe(result.transcript.confidence)
            self.language_mix.labels(lang=lang_of(result)).inc()
        if cost_inr:
            self.call_cost.inc(cost_inr)


class _Server(socketserver.ThreadingMixIn, WSGIServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # HTTPServer.server_bind does a reverse-DNS getfqdn(), which can take ~20 s.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), int(port)
        self.setup_environ()


class _QuietHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def start_metrics_server(
    port: int, *, metrics: TelemetryMetrics, addr: str = "127.0.0.1"
) -> WSGIServer:
    """Serve `/metrics` from a daemon thread; call `.shutdown()` on the result to stop."""
    app = make_wsgi_app(metrics.registry)
    server = make_server(addr, port, app, server_class=_Server, handler_class=_QuietHandler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server
