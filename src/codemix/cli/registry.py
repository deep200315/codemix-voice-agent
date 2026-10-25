"""`codemix register | registry-list` (Task 16): the model registry.

`fail` is the exit-2 (bad input) path shared with `promote` (promote_cmds.py).
"""

from pathlib import Path
from typing import Annotated

import typer

from codemix.cli.options import REGISTRY_OPT
from codemix.config.settings import get_settings


def fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def register_cmd(
    artifact: Path,
    name: str = typer.Option(..., help="Registry name, e.g. llm-collections or asr-hi-en"),
    metrics: Annotated[
        list[Path] | None, typer.Option(help="Results JSON files/folders to record")
    ] = None,
    data_manifest: Annotated[
        Path | None, typer.Option(help="Training data manifest (its sha256 is kept)")
    ] = None,
    notes: str = typer.Option("", help="Free text, e.g. the training config"),
    link: bool = typer.Option(False, help="Symlink the artifact instead of copying it"),
    mlflow: bool = typer.Option(True, help="Mirror the registration to MLflow, if installed"),
    registry_dir: Path | None = REGISTRY_OPT,
) -> None:
    """Register an adapter / checkpoint as the next candidate version of NAME."""
    from codemix.ops.registry import RegistryError, register
    from codemix.ops.result_metrics import MetricsFileError, load_metrics

    try:
        values = load_metrics(metrics) if metrics else {}
        mv = register(
            artifact,
            name=name,
            metrics=values,
            data_manifest=data_manifest,
            notes=notes,
            link=link,
            registry_dir=registry_dir,
            mirror=mlflow,
        )
    except (RegistryError, MetricsFileError) as e:
        raise fail(str(e)) from e
    typer.echo(f"{mv.name} v{mv.version} ({mv.stage}, {len(mv.metrics)} metrics) -> {mv.ref}")


def registry_list_cmd(
    name: str | None = typer.Argument(None, help="Only this model"),
    as_json: bool = typer.Option(False, "--json", help="Print the entries as JSON lines"),
    registry_dir: Path | None = REGISTRY_OPT,
) -> None:
    """List registered model versions and their stages."""
    from codemix.ops.registry import list_versions

    versions = list_versions(name, registry_dir=registry_dir)
    if as_json:
        for v in versions:
            typer.echo(v.model_dump_json())
        return
    if not versions:
        typer.echo(f"no models registered in {registry_dir or get_settings().registry_dir}")
        return
    typer.echo("| model | version | stage | created | data sha256 | metrics | artifact |")
    typer.echo("|---|---|---|---|---|---|---|")
    for v in versions:
        sha = (v.data_manifest_sha256 or "")[:12]
        created = v.created_at.strftime("%Y-%m-%d %H:%M")
        typer.echo(
            f"| {v.name} | v{v.version} | {v.stage} | {created} | {sha} | {len(v.metrics)} "
            f"| {v.artifact_path} |"
        )
