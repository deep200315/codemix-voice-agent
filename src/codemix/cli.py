"""`codemix` command-line entry point. Later tasks add eval / drift / promote commands."""

from pathlib import Path

import typer

from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario
from codemix.config.settings import get_settings

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("validate-config")
def validate_config(path: Path) -> None:
    """Validate a pipeline config YAML and print it as JSON."""
    try:
        cfg = load_pipeline_config(path)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(cfg.model_dump_json(indent=2))


@app.command("validate-scenario")
def validate_scenario(name: str, scenarios_dir: Path = Path("scenarios")) -> None:
    """Validate a scenario pack's config.yaml."""
    try:
        scenario = load_scenario(name, scenarios_dir)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"ok: {scenario.name} ({', '.join(scenario.languages)})")


@app.command("prep-mucs")
def prep_mucs(split_dir: Path, out: Path = Path("data/manifests/mucs_hi-en_test.jsonl")) -> None:
    """Build a JSONL manifest from an extracted MUCS split folder."""
    from codemix.data.mucs import build_mucs_manifest
    from codemix.evals.stage.asr import read_manifest

    path = build_mucs_manifest(split_dir, out)
    rows = read_manifest(path)
    mixed = sum("code_mixed" in r.tags for r in rows)
    typer.echo(f"{len(rows)} rows ({mixed} code-mixed) -> {path}")


@app.command("eval-asr")
def eval_asr(
    manifest: Path,
    config: Path = Path("configs/baseline.yaml"),
    limit: int | None = typer.Option(None, help="Only the first N rows (smoke runs)"),
    name: str | None = typer.Option(None, help="Result file name; default asr_<config>_<manifest>"),
) -> None:
    """Run the ASR stage eval and write results/<date>/<name>.json."""
    from codemix.components.factory import build_asr
    from codemix.evals.report import write_result
    from codemix.evals.stage.asr import evaluate_asr

    cfg = load_pipeline_config(config)
    asr = build_asr(cfg.asr)
    model = getattr(cfg.asr, "model", cfg.asr.kind)

    def progress(i: int, n: int) -> None:
        if i % 50 == 0 or i == n:
            typer.echo(f"  {i}/{n}", err=True)

    report = evaluate_asr(
        asr, manifest, config_name=cfg.name, model=model, limit=limit, on_progress=progress
    )
    out = write_result(
        report, name or f"asr_{cfg.name}_{manifest.stem}", get_settings().results_dir
    )
    typer.echo(report.overall.model_dump_json(indent=2))
    for tag, m in report.slices.items():
        typer.echo(
            f"{tag:>12}: WER {m.wer:.3f}  scoring-WER {m.wer_scoring:.3f}  n={m.n_utterances}"
        )
    typer.echo(f"RTF {report.rtf:.3f}  ->  {out}")


if __name__ == "__main__":
    app()
