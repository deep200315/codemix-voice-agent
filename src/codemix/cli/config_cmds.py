"""`codemix validate-config | validate-scenario`: check pipeline and scenario YAML."""

from pathlib import Path

import typer

from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario


def validate_config(path: Path) -> None:
    """Validate a pipeline config YAML and print it as JSON."""
    try:
        cfg = load_pipeline_config(path)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(cfg.model_dump_json(indent=2))


def validate_scenario(name: str, scenarios_dir: Path = Path("scenarios")) -> None:
    """Validate a scenario pack's config.yaml."""
    try:
        scenario = load_scenario(name, scenarios_dir)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"ok: {scenario.name} ({', '.join(scenario.languages)})")
