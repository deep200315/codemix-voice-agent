"""`codemix render-tts | tts-serve`: render MOS clips, or serve a config's TTS stage."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.config.loader import load_pipeline_config


def render_tts(
    config: Path = Path("configs/improved.yaml"),
    lines: Path = Path("scenarios/collections/eval/tts_lines.yaml"),
    out_dir: Annotated[
        Path | None, typer.Option(help="Default: data/tts_samples/<config name>")
    ] = None,
    limit: int | None = typer.Option(None, help="Only the first N lines (smoke runs)"),
) -> None:
    """Render MOS-study clips + manifest.jsonl with the config's TTS stage."""
    from codemix.components.factory import build_tts
    from codemix.evals.stage.tts_samples import load_tts_lines, render_samples

    cfg = load_pipeline_config(config)
    todo = load_tts_lines(lines)[:limit]
    out = out_dir or Path("data/tts_samples") / cfg.name
    manifest = render_samples(
        build_tts(cfg.tts),
        todo,
        out,
        system=cfg.name,
        on_progress=lambda n, line: typer.echo(f"  {n}/{len(todo)} {line.id}", err=True),
    )
    typer.echo(f"{len(todo)} clips -> {manifest}")


def tts_serve(
    config: Path = Path("configs/improved.yaml"),
    host: str = typer.Option("127.0.0.1", help="Bind address (keep local; use an SSH tunnel)"),
    port: int = 8790,
) -> None:
    """Serve the config's TTS stage on POST /v1/speak (for a `kind: remote` TTS elsewhere)."""
    from codemix.apps.tts_server import make_server
    from codemix.components.factory import build_tts

    cfg = load_pipeline_config(config)
    tts = build_tts(cfg.tts)
    server = make_server(tts, host, port)
    typer.echo(f"TTS `{cfg.tts.kind}` from {config} on http://{host}:{port}/v1/speak", err=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
