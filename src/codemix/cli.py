"""`codemix` command-line entry point. Later tasks add eval / drift / promote commands."""

from pathlib import Path

import typer

from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario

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


if __name__ == "__main__":
    app()
