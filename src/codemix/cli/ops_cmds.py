"""`codemix metrics-serve | shadow`: live telemetry and shadow replay of logged traffic."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.config.loader import load_pipeline_config, load_scenario
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from codemix.ops.telemetry.metrics import TelemetryMetrics


def metrics_serve(
    port: int = typer.Option(9464, help="Prometheus scrape port (0 = any free port)"),
    host: str = typer.Option("127.0.0.1", help="Bind address (0.0.0.0 for Docker on Linux)"),
    simulate: bool = typer.Option(False, help="Run synthetic turns through the pipeline"),
    config: Path = Path("configs/stub.yaml"),
    turns: int = typer.Option(0, min=0, help="With --simulate: stop after N turns (0 = never)"),
    interval: float = typer.Option(1.0, min=0.0, help="With --simulate: seconds between turns"),
) -> None:
    """Expose agent metrics on /metrics for Prometheus; --simulate also traces each turn."""
    import threading

    from codemix.ops.telemetry.metrics import TelemetryMetrics, start_metrics_server

    metrics = TelemetryMetrics()
    server = start_metrics_server(port, metrics=metrics, addr=host)
    typer.echo(f"metrics: http://{host}:{server.server_port}/metrics  (Ctrl+C to stop)")
    try:
        if simulate:
            _simulate_turns(config, metrics, turns=turns, interval=interval)
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def _simulate_turns(
    config: Path, metrics: "TelemetryMetrics", *, turns: int, interval: float
) -> None:
    import itertools
    import time

    import numpy as np

    from codemix.audio.io import TARGET_SR
    from codemix.ops.telemetry.observer import TelemetryObserver
    from codemix.ops.telemetry.tracing import setup_tracing
    from codemix.services.pipeline.pipeline import Pipeline

    settings = get_settings()
    provider = setup_tracing(settings)
    pipeline = Pipeline.from_config(load_pipeline_config(config), settings.scenarios_dir)
    pipeline.observers = (TelemetryObserver(provider.get_tracer("codemix"), metrics),)
    typer.echo(f"traces: {settings.otel_endpoint or settings.trace_jsonl}", err=True)
    rng = np.random.default_rng(0)
    try:
        for i in range(turns) if turns else itertools.count():
            seconds = 0.0 if i % 7 == 6 else rng.uniform(1.0, 5.0)  # some silent turns
            audio = (0.01 * rng.standard_normal(int(seconds * TARGET_SR))).astype(np.float32)
            pipeline.run(audio, TARGET_SR, session_id=f"demo-{i // 4}")
            time.sleep(interval)
    finally:
        provider.shutdown()


def shadow_cmd(
    traffic: Annotated[Path, typer.Option(help="Traffic log JSONL to replay")],
    candidate: Annotated[Path, typer.Option(help="Candidate pipeline config YAML")],
    name: str | None = typer.Option(None, help="Result file name; default shadow_<config>"),
) -> None:
    """Replay logged turns through a candidate's dialogue stack (never TTS) and compare."""
    from codemix.components.factory import build_llm, build_retriever
    from codemix.evals.report import write_markdown, write_result
    from codemix.ops.shadow import DialogueAgent, run_shadow, to_markdown
    from codemix.ops.shadow_quality import summarize, summary_markdown
    from codemix.services.dialogue.manager import DialogueManager
    from codemix.services.dialogue.retrieval_query import DEFAULT_K
    from codemix.services.pipeline.traffic_log import TrafficLog
    from codemix.services.routing.wiring import routed_responder
    from codemix.synth.gates.policy import PolicyGate

    cfg = load_pipeline_config(candidate)
    settings = get_settings()
    scenario = load_scenario(cfg.scenario, settings.scenarios_dir)
    k = getattr(cfg.retriever, "k", DEFAULT_K)
    small, retriever = build_llm(cfg.llm.small), build_retriever(cfg.retriever)
    large = build_llm(cfg.llm.large) if cfg.llm.large else None
    responder = routed_responder(cfg.routing, small, large, retriever, scenario, k=k)
    manager = DialogueManager(
        scenario,
        small,
        retriever,
        k=k,
        responder=responder,
        max_fallbacks=cfg.routing.max_consecutive_fallbacks,
    )
    report = run_shadow(TrafficLog(traffic).read(), DialogueAgent(manager), candidate_name=cfg.name)
    # The full report quotes caller turns, so it goes to the gitignored raw/ folder; the
    # side-by-side summary holds aggregates only and sits beside the other results.
    run_name = name or f"shadow_{cfg.name}"
    out = write_result(report, run_name, settings.results_dir, raw=True)
    out.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    summary = summarize(report, PolicyGate(scenario).violation)
    write_result(summary, run_name, settings.results_dir)
    write_markdown(md := summary_markdown(summary), run_name, settings.results_dir)
    typer.echo(md)
    typer.echo(f"-> {out} (per-turn report)", err=True)
