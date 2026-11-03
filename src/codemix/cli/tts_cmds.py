"""`codemix render-tts | tts-serve | eval-tts`: render MOS clips, serve a voice, benchmark one."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.config.loader import load_pipeline_config

if TYPE_CHECKING:
    from codemix.domain.tts_bench import TtsBenchRow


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


_VOICE_LANG = {"hi": "hi-en", "te": "te-en", "ta": "ta-en"}


def eval_tts(
    config: Path = Path("configs/tts_deepgram_te.yaml"),
    lines: Path = Path("scenarios/collections/eval/tts_lines.yaml"),
    lang: Annotated[
        str | None, typer.Option(help="Only lines in this language (hi-en, te-en, ta-en)")
    ] = None,
    ids: Annotated[
        str | None, typer.Option(help="Only line ids matching this regex, e.g. 'te-en-0[1237]'")
    ] = None,
    voice: Annotated[
        str | None,
        typer.Option(
            help="Deepgram only: this Flux model for the line language instead of the config's, "
            "e.g. flux-pavan-te (its suffix picks the language unless --lang is given)"
        ),
    ] = None,
    limit: int | None = typer.Option(None, help="Only the first N lines (smoke runs)"),
    whisper: str = typer.Option(
        "models/whisper-large-v3-turbo", help="MLX Whisper for the round trip (path or HF id)"
    ),
    score: bool = typer.Option(True, help="Whisper round trip; --no-score only renders"),
    warmup: bool = typer.Option(True, help="Speak one unrecorded line before timing"),
    resume: bool = typer.Option(False, help="Keep the run folder's rendered lines"),
    out_dir: Annotated[
        Path | None, typer.Option(help="Clips + manifest; default data/tts_eval/<name>")
    ] = None,
    name: str | None = typer.Option(None, help="Result name; default tts_bench_<config>[_voice]"),
) -> None:
    """Benchmark a config's voice: time to first audio, RTF, Whisper round-trip CER, pitch."""
    import re

    from codemix.components.factory import build_tts
    from codemix.config.settings import get_settings
    from codemix.config.stages import DeepgramTTSConfig
    from codemix.domain.enums import Lang
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.tts_bench import build_report, run_tts_bench, to_markdown
    from codemix.evals.stage.tts_samples import load_tts_lines

    cfg = load_pipeline_config(config)
    tts_cfg = cfg.tts
    if voice is not None:
        if not isinstance(tts_cfg, DeepgramTTSConfig):
            raise typer.BadParameter(f"--voice is for kind: deepgram; tts is {tts_cfg.kind!r}")
        lang = lang or _VOICE_LANG.get(voice.rpartition("-")[2])
        if lang is None:
            raise typer.BadParameter(f"which language does {voice} speak here? pass --lang")
        voices = {**tts_cfg.voices, Lang(lang): voice}
        tts_cfg = DeepgramTTSConfig.model_validate({**tts_cfg.model_dump(), "voices": voices})
    todo = load_tts_lines(lines)
    if lang is not None:
        todo = [line for line in todo if line.lang == Lang(lang)]
    if ids is not None:
        todo = [line for line in todo if re.search(ids, line.id)]
    todo = todo[:limit]
    if not todo:
        raise typer.BadParameter("no lines left after --lang / --ids / --limit")
    run_name = name or "_".join(
        ["tts_bench", cfg.name, *([voice.replace("-", "_")] if voice else [])]
    )
    run_dir = out_dir or Path("data/tts_eval") / run_name
    transcribe = None
    if score:
        from codemix.evals.stage.whisper_roundtrip import mlx_whisper_transcriber

        transcribe = mlx_whisper_transcriber(whisper)

    def on_row(n: int, row: "TtsBenchRow") -> None:
        cer = "-" if row.cer_best is None else f"{row.cer_best:.1%}"
        typer.echo(
            f"  {n}/{len(todo)} {row.id}: ttfa {row.ttfa_ms:.0f} ms, rtf {row.rtf}, "
            f"cer {cer}, f0 {row.f0_median_hz}",
            err=True,
        )

    rows = run_tts_bench(
        build_tts(tts_cfg),
        todo,
        run_dir,
        transcribe=transcribe,
        resume=resume,
        warmup=warmup,
        system=run_name,
        on_row=on_row,
    )
    report = build_report(
        rows,
        config_name=cfg.name,
        tts_kind=tts_cfg.kind,
        tts_config=tts_cfg.model_dump(mode="json"),
        lines_path=str(lines),
        run_dir=str(run_dir),
        whisper_model=whisper if score else None,
        warmup=warmup,
        voice=voice,
    )
    settings = get_settings()
    day = report.created_at.date()
    out = write_result(report, run_name, settings.results_dir, day=day)
    write_markdown(to_markdown(report), run_name, settings.results_dir, day=day)
    typer.echo(to_markdown(report))
    typer.echo(f"-> {out}", err=True)
