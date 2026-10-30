"""`codemix serve | demo | mos | mos-report | dashboard`: servers, UIs and the MOS study."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.config.loader import ConfigError
from codemix.config.settings import get_settings

_HOST_OPT = typer.Option("127.0.0.1", help="Bind address (keep local; use an SSH tunnel)")
_SCENARIOS_OPT = typer.Option(None, help="Default: CODEMIX_SCENARIOS_DIR")
_CONFIG_HELP = (
    "Pipeline YAML; repeat to serve several (the first is the default). "
    "Given once, the valid YAMLs beside it are selectable too"
)
_LOG_DIR_HELP = "Turn log + audio clips (what /v1/calls reads); default CODEMIX_TRAFFIC_DIR"


def serve(
    config: Annotated[list[Path] | None, typer.Option(help=_CONFIG_HELP)] = None,
    host: str = _HOST_OPT,
    port: int = 8000,
    scenarios_dir: Path | None = _SCENARIOS_OPT,
    max_utterance_s: float = typer.Option(30.0, min=1.0, help="Longer utterances are rejected"),
    log_dir: Annotated[Path | None, typer.Option(help=_LOG_DIR_HELP)] = None,
) -> None:
    """Serve the console API (/v1, API.md), the voice WebSocket (/v1/ws) and the web console."""
    import uvicorn

    from codemix.apps.server.app import create_app

    settings = get_settings()
    where = log_dir or settings.traffic_dir
    try:
        api = create_app(
            config or [settings.config_path],
            scenarios_dir or settings.scenarios_dir,
            max_utterance_s=max_utterance_s,
            log_dir=where,
            results_dir=settings.results_dir,
        )
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(
        f"console http://{host}:{port}/  ws://{host}:{port}/v1/ws  (apps/server/API.md)", err=True
    )
    typer.echo(f"logging turns to {where}", err=True)
    uvicorn.run(api, host=host, port=port)


def demo(
    baseline: Path = Path("configs/baseline.yaml"),
    improved: Annotated[
        Path, typer.Option(help="e.g. configs/local_mlx.yaml for offline Mac mode")
    ] = Path("configs/improved.yaml"),
    scenarios_dir: Path | None = _SCENARIOS_OPT,
    host: str = _HOST_OPT,
    port: int = 7860,
    log_dir: Annotated[
        Path | None, typer.Option(help="Turn log + audio; default <data_dir>/traffic/demo")
    ] = None,
    log: bool = typer.Option(True, help="Log every turn in full (--no-log to turn it off)"),
) -> None:
    """Gradio demo: mic in, baseline/improved toggle, per-stage cold/warm latency."""
    from codemix.apps.demo.app import build_demo

    settings = get_settings()
    configs = {"baseline": baseline, "improved": improved}
    where = (log_dir or settings.data_dir / "traffic" / "demo") if log else None
    try:
        ui = build_demo(configs, scenarios_dir or settings.scenarios_dir, log_dir=where)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"logging every turn to {where}/turns.jsonl" if where else "not logging", err=True)
    ui.launch(server_name=host, server_port=port)


def mos(
    manifest: Annotated[
        list[Path], typer.Option(help="A render-tts manifest.jsonl; repeat once per system")
    ],
    ratings: Annotated[
        Path | None, typer.Option(help="Ratings JSONL; default <data_dir>/mos/ratings.jsonl")
    ] = None,
    seed: str = typer.Option("", help="Study seed; changes every rater's clip order"),
    host: str = _HOST_OPT,
    port: int = 7861,
) -> None:
    """Blind MOS + emotion-agreement listening test (Gradio)."""
    from codemix.apps.mos.app import build_mos_app

    out = ratings or get_settings().data_dir / "mos" / "ratings.jsonl"
    ui = build_mos_app(manifest, out, seed=seed)
    typer.echo(f"ratings -> {out}  (then: codemix mos-report {out})", err=True)
    ui.launch(server_name=host, server_port=port)


def mos_report(ratings: Path, name: str = typer.Option("mos", help="Result file name")) -> None:
    """MOS ± 95% CI and emotion agreement per system -> results/<date>/<name>.{json,md}."""
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.mos import aggregate_ratings, to_markdown

    if not ratings.is_file():
        typer.echo(f"{ratings}: no such ratings file", err=True)
        raise typer.Exit(1)
    report = aggregate_ratings(ratings)
    results_dir, day = get_settings().results_dir, report.created_at.date()
    out = write_result(report, name, results_dir, day=day)
    write_markdown(to_markdown(report), name, results_dir, day=day)
    typer.echo(to_markdown(report))
    typer.echo(f"-> {out}", err=True)


def dashboard(
    progress_log: Path,
    host: str = typer.Option("127.0.0.1", help="Bind address (keep local; use an SSH tunnel)"),
    port: int = 8765,
) -> None:
    """Serve a live dashboard for an eval's progress log."""
    from codemix.apps.dashboard.server import make_server
    from codemix.evals.stage.progress import ProgressLog

    server = make_server(ProgressLog(progress_log), host=host, port=port)
    typer.echo(f"dashboard: http://{host}:{server.server_address[1]}  (Ctrl+C to stop)")
    server.serve_forever()
