"""Latency eval: run N utterances through a pipeline, report p50/p95 cold vs warm (Task 9).

Cold spans come only from the first call of each stage in this process, so a single run
yields one cold sample per stage. That is the honest number for "first caller after a
deploy"; warm stats cover the remaining calls.
"""

from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from codemix.domain.enums import StageName
from codemix.domain.latency_eval import LatencyReport, LatencyStats, StageLatency
from codemix.domain.trace import Trace
from codemix.evals.metrics.latency import split_stage_ms, split_total_ms, stages_seen, stats
from codemix.services.pipeline.pipeline import Pipeline

# plan.md §2.4 (GPU target). VAD's budget is the endpointing silence wait.
LATENCY_BUDGET_MS: dict[str, float] = {
    StageName.VAD: 300.0,
    StageName.ASR: 250.0,
    StageName.RAG: 30.0,
    StageName.LLM: 600.0,
    StageName.TTS: 300.0,
    # Routing overhead (Task 13): pure Python, no model calls.
    StageName.LID: 5.0,
    StageName.ROUTE: 5.0,
    StageName.GUARD: 5.0,
    "total": 1480.0,
}


def run_traces(
    pipeline: Pipeline, utterances: Sequence[np.ndarray], *, n: int, sr: int
) -> list[Trace]:
    """Run `n` calls, cycling through `utterances`; each call is its own session."""
    if not utterances:
        raise ValueError("no utterances to run")
    return [
        pipeline.run(utterances[i % len(utterances)], sr, session_id=f"latency-{i}").trace
        for i in range(n)
    ]


def summarize_traces(
    traces: Sequence[Trace], *, config_name: str, n_utterances: int
) -> LatencyReport:
    rows = []
    for stage in stages_seen(traces):
        cold, warm = split_stage_ms(traces, stage)
        version = next((s.model_version for t in traces for s in t.spans if s.stage is stage), None)
        rows.append(
            StageLatency(
                stage=stage,
                cold=stats(cold),
                warm=stats(warm),
                budget_ms=LATENCY_BUDGET_MS.get(stage),
                model_version=version,
            )
        )
    cold_total, warm_total = split_total_ms(traces)
    return LatencyReport(
        config_name=config_name,
        created_at=datetime.now(UTC),
        n_runs=len(traces),
        n_utterances=n_utterances,
        stages=tuple(rows),
        total=StageLatency(
            stage="total",
            cold=stats(cold_total),
            warm=stats(warm_total),
            budget_ms=LATENCY_BUDGET_MS["total"],
        ),
    )


def evaluate_latency(
    pipeline: Pipeline,
    utterances: Sequence[np.ndarray],
    *,
    n: int,
    sr: int = 16_000,
    config_name: str = "",
) -> LatencyReport:
    traces = run_traces(pipeline, utterances, n=n, sr=sr)
    return summarize_traces(traces, config_name=config_name, n_utterances=len(utterances))


def _cell(s: LatencyStats | None) -> str:
    return f"{s.p50_ms:.2f} / {s.p95_ms:.2f} (n={s.n})" if s else "–"


def _row(r: StageLatency) -> str:
    budget = f"{r.budget_ms:.0f}" if r.budget_ms is not None else "–"
    version = f"`{r.model_version}`" if r.model_version else ""
    return f"| {r.stage} | {_cell(r.cold)} | {_cell(r.warm)} | {budget} | {version} |"


def to_markdown(report: LatencyReport) -> str:
    rows = [*report.stages, *([report.total] if report.total else [])]
    return "\n".join(
        [
            f"### Latency · `{report.config_name}`",
            "",
            f"{report.n_runs} runs over {report.n_utterances} utterances, "
            f"{report.created_at:%Y-%m-%d}. Cells are p50 / p95 ms.",
            "",
            "| Stage | Cold p50 / p95 | Warm p50 / p95 | Budget ms | Model |",
            "|---|---|---|---|---|",
            *(_row(r) for r in rows),
            "",
            "- Cold = first call of each stage in this process (model load, warm-up).",
            "",
        ]
    )
