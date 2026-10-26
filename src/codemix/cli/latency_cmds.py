"""`codemix eval-latency`: per-stage pipeline latency, cold vs warm."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.config.loader import load_pipeline_config
from codemix.config.settings import get_settings


def eval_latency(
    config: Path = Path("configs/stub.yaml"),
    n: int = typer.Option(50, min=1, help="Pipeline calls to time"),
    manifest: Annotated[
        Path | None, typer.Option(help="ASR manifest; default synthetic clips")
    ] = None,
    limit: int = typer.Option(10, min=1, help="Utterances to take from the manifest"),
    name: str | None = typer.Option(None, help="Result file name; default latency_<config>"),
    traffic_log: Annotated[
        Path | None, typer.Option(help="Also append every turn to this traffic log (drift, shadow)")
    ] = None,
) -> None:
    """Time N pipeline calls and report per-stage p50/p95, cold vs warm."""
    import numpy as np

    from codemix.audio.io import TARGET_SR, load_audio
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.asr import read_manifest
    from codemix.evals.stage.latency import evaluate_latency, to_markdown
    from codemix.services.pipeline.pipeline import Pipeline
    from codemix.services.pipeline.traffic_log import TrafficLog, TrafficObserver

    settings = get_settings()
    cfg = load_pipeline_config(config)
    if manifest is not None:
        rows = read_manifest(manifest)[:limit]
        utterances = [load_audio(r.audio_path, r.start_s, r.end_s) for r in rows]
    else:
        rng = np.random.default_rng(0)
        utterances = [
            (0.01 * rng.standard_normal(int(s * TARGET_SR))).astype(np.float32)
            for s in (1.5, 3.0, 5.0)
        ]
    pipeline = Pipeline.from_config(cfg, settings.scenarios_dir)
    if traffic_log is not None:
        pipeline.observers = (TrafficObserver(TrafficLog(traffic_log), cfg.name),)
    report = evaluate_latency(pipeline, utterances, n=n, sr=TARGET_SR, config_name=cfg.name)
    run_name = name or f"latency_{cfg.name}"
    day = report.created_at.date()
    out = write_result(report, run_name, settings.results_dir, day=day)
    write_markdown(to_markdown(report), run_name, settings.results_dir, day=day)
    typer.echo(to_markdown(report))
    typer.echo(f"-> {out}", err=True)
