import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from codemix.config.loader import load_pipeline_config
from codemix.config.settings import AppSettings
from codemix.domain.enums import Action, Emotion, Lang, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.trace import AttrValue, StageSpan, Trace
from codemix.domain.transcript import Transcript
from codemix.ops.telemetry.metrics import TelemetryMetrics
from codemix.ops.telemetry.tracing import setup_tracing
from codemix.services.pipeline.pipeline import Pipeline, PipelineResult

_FULL: list[tuple[StageName, float, dict[str, AttrValue]]] = [
    (StageName.VAD, 280.0, {"n_segments": 1}),
    (StageName.LID, 4.0, {"lang": "te-en"}),
    (StageName.ASR, 210.0, {"confidence": 0.82, "audio_ms": 3100}),
    (StageName.RAG, 18.0, {"n_chunks": 2, "chunk_ids": "policy-1,policy-7"}),
    (StageName.ROUTE, 1.5, {"route": "large", "reason": "dispute"}),
    (StageName.LLM, 640.0, {"emotion": "empathetic", "action": "continue", "schema_valid": False}),
    (StageName.GUARD, 2.0, {"violations": 1}),
    (StageName.TTS, 290.0, {"emotion": "empathetic", "audio_s": 2.4}),
]


@pytest.fixture
def span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(span_exporter: InMemorySpanExporter) -> Tracer:
    return setup_tracing(AppSettings(), exporter=span_exporter).get_tracer("test")


@pytest.fixture
def metrics() -> TelemetryMetrics:
    return TelemetryMetrics()


@pytest.fixture
def stub_pipeline(repo_root: Path) -> Pipeline:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    return Pipeline.from_config(cfg, repo_root / "scenarios")


@pytest.fixture
def full_trace() -> Trace:
    """All eight stages, as the pipeline emits them once Task 13's spans land."""
    spans = tuple(
        StageSpan(stage=s, ms=ms, cold=s is StageName.ASR, model_version=f"v-{s}", attributes=a)
        for s, ms, a in _FULL
    )
    return Trace(trace_id="t-full", spans=spans)


@pytest.fixture
def make_result(full_trace: Trace) -> Callable[..., PipelineResult]:
    def make(
        trace: Trace | None = None,
        *,
        action: Action = Action.CONTINUE,
        transcript: Transcript | None = None,
    ) -> PipelineResult:
        said = transcript or Transcript(
            text="naa number 9876543210 ki call cheyandi",
            confidence=0.82,
            audio_ms=3100,
            lang_tags=(Lang.TE_EN,),
        )
        reply = AgentReply(text="Sare andi.", emotion=Emotion.EMPATHETIC, action=action)
        audio = np.zeros(1600, dtype=np.float32)
        return PipelineResult(audio, 16_000, said, reply, trace or full_trace)

    return make


def children(spans: tuple[ReadableSpan, ...]) -> tuple[ReadableSpan, list[ReadableSpan]]:
    """The single `call_turn` root and its child spans in start-time order."""
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1
    root = roots[0]
    assert root.context is not None
    kids = [s for s in spans if s.parent is not None and s.parent.span_id == root.context.span_id]
    return root, sorted(kids, key=lambda s: s.start_time or 0)


@pytest.fixture
def split_spans() -> Callable[[tuple[ReadableSpan, ...]], tuple[ReadableSpan, list[ReadableSpan]]]:
    return children


_SKIP = {"by", "on", "without", "ignoring", "group_left", "group_right", "and", "or", "unless"}


def promql_metrics(expr: str) -> set[str]:
    """Metric names a PromQL expression selects (labels, ranges and functions removed)."""
    expr = re.sub(r"\{[^}]*\}", "", expr)
    expr = re.sub(r"\[[^\]]*\]", "", expr)
    expr = re.sub(r"\b(?:by|on|without|ignoring|group_left|group_right)\s*\([^)]*\)", "", expr)
    expr = re.sub(r"\$\w+", "", expr)
    names = re.findall(r"\b([a-zA-Z_:][a-zA-Z0-9_:]*)\b(?!\s*\()", expr)
    return {n for n in names if n not in _SKIP}


@pytest.fixture
def promql_names() -> Callable[[str], set[str]]:
    return promql_metrics


@pytest.fixture
def exposed_names(
    metrics: TelemetryMetrics, make_result: Callable[..., PipelineResult]
) -> set[str]:
    """Every sample name the agent's registry exposes once it has seen a turn."""
    metrics.record_result(make_result(action=Action.ESCALATE_HUMAN), cost_inr=0.1, new_call=True)
    return {s.name for m in metrics.registry.collect() for s in m.samples}
