"""`codemix promote` (Task 16): the promotion gate over registry metrics or results files.

`promote` exits 0 when the gate passes, 1 when it rejects and 2 on bad input, so CI can use
it as a gate on results files alone. Registry stages change only with `--apply`.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.cli.options import REGISTRY_OPT
from codemix.cli.registry import fail
from codemix.config.settings import get_settings
from codemix.domain.registry import ModelStage

if TYPE_CHECKING:
    from codemix.domain.registry import ModelVersion

_SOURCE_HELP = (
    "models:/<name>/<stage|version> (its registered metrics) or results JSON files/folders"
)


def _load(values: list[str], registry_dir: Path) -> "tuple[dict[str, float], ModelVersion | None]":
    from codemix.config.model_refs import ModelRefError, is_model_ref, lookup_model_ref
    from codemix.ops.result_metrics import MetricsFileError, load_metrics

    try:
        if any(is_model_ref(v) for v in values):
            if len(values) != 1:
                raise fail(f"a models:/ ref must be the only source, got {values}")
            mv = lookup_model_ref(values[0], registry_dir=registry_dir)
            return dict(mv.metrics), mv
        return load_metrics(values), None
    except (ModelRefError, MetricsFileError) as e:
        raise fail(str(e)) from e


def _production_metrics(name: str, registry_dir: Path) -> dict[str, float]:
    from codemix.config.model_refs import read_index

    prod = read_index(registry_dir).in_stage(name, ModelStage.PRODUCTION)
    if prod is None:
        typer.echo(f"no production version of {name!r} yet: nothing to compare to", err=True)
        return {}
    typer.echo(f"baseline: {name} v{prod.version} (production)", err=True)
    return dict(prod.metrics)


def promote_cmd(
    candidate: Annotated[list[str], typer.Option(help=_SOURCE_HELP)],
    baseline: Annotated[
        list[str] | None,
        typer.Option(help=f"{_SOURCE_HELP}. Default: the candidate's production version"),
    ] = None,
    tolerances: Annotated[
        Path | None, typer.Option(help="YAML `rules:` list; default built-in")
    ] = None,
    apply: bool = typer.Option(False, "--apply", help="Advance the candidate's stage if it passes"),
    to: Annotated[
        ModelStage | None, typer.Option(help="With --apply: target stage (default: next)")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Also write the decision as JSON")] = None,
    all_rows: bool = typer.Option(False, "--all", help="Show unchanged metrics too"),
    registry_dir: Path | None = REGISTRY_OPT,
) -> None:
    """Gate a candidate against a baseline; with --apply, promote it in the registry."""
    from codemix.config.loader import ConfigError, load_yaml
    from codemix.ops.promotion import promote, to_markdown
    from codemix.ops.registry import RegistryError
    from codemix.ops.registry import promote as advance
    from codemix.ops.tolerances import Tolerances

    root = registry_dir or get_settings().registry_dir
    cand, cand_mv = _load(candidate, root)
    if apply and cand_mv is None:
        raise fail("--apply needs --candidate to be a models:/ ref")
    if baseline:
        base, _ = _load(baseline, root)
    elif cand_mv is not None:
        base = _production_metrics(cand_mv.name, root)
    else:
        raise fail("--baseline is required when --candidate is not a models:/ ref")
    try:
        tol = load_yaml(tolerances, Tolerances) if tolerances else Tolerances()
    except ConfigError as e:
        raise fail(str(e)) from e

    decision = promote(cand, base, tol)
    typer.echo(to_markdown(decision, all_rows=all_rows))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(decision.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if not decision.promote:
        raise typer.Exit(1)
    if cand_mv is None or not apply:
        typer.echo("dry run: registry unchanged (pass --apply to promote)", err=True)
        return
    try:
        moved = advance(cand_mv.name, cand_mv.version, to=to, registry_dir=root)
    except RegistryError as e:
        raise fail(str(e)) from e
    typer.echo(f"{moved.name} v{moved.version}: {cand_mv.stage} -> {moved.stage}")
