"""`codemix train-router | eval-routing`: the learned turn router and the routing frontier."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.config.settings import get_settings


def train_router_cmd(
    labels: Path,
    out: Annotated[Path, typer.Option(help="Where to save the router")] = Path(
        "models/router.json"
    ),
    delta: float = typer.Option(0.0, help="LARGE label when it wins by more than this"),
    c: float = typer.Option(1.0, help="Inverse L2 regularization strength"),
    threshold: float = typer.Option(0.5, help="P(LARGE) at or above which to route LARGE"),
) -> None:
    """Train the learned turn router on judge-scored small/large pairs (needs the router extra)."""
    from codemix.training.router_train import train_router_file

    try:
        summary = train_router_file(labels, out, delta=delta, c=c, threshold=threshold)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(summary.model_dump_json(indent=2))


def eval_routing(
    labels: Path,
    model: Annotated[
        Path | None, typer.Option(help="Trained router; default: train on a held-out split")
    ] = None,
    delta: float = typer.Option(0.0, help="LARGE label when it wins by more than this"),
    max_large_ratio: float = typer.Option(0.3, min=0.0, max=1.0),
    tau: float = typer.Option(0.5, min=0.0, max=1.0, help="ASR confidence below which to clarify"),
    large_cost: float = typer.Option(5.0, min=1.0, help="Cost of a large call; small = 1"),
    test_frac: float = typer.Option(0.3, min=0.0, max=1.0),
    seed: int = 0,
) -> None:
    """Quality-vs-cost frontier of always-small / always-large / rules / learned routers."""
    from codemix.config.routing import RouterConfig
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.routing import evaluate_routing, holdout_split, to_markdown
    from codemix.evals.stage.routing_chart import to_svg
    from codemix.services.routing.learned import LearnedRouter
    from codemix.training.router_train import read_labels, train_router

    rows = read_labels(labels)
    learned: LearnedRouter | None = None
    if model is not None:
        learned, split = LearnedRouter.load(model), f"all rows, router {model.name}"
    else:
        train, rows = holdout_split(rows, test_frac=test_frac, seed=seed)
        split = f"holdout {test_frac:.0%} of calls"
        try:
            learned = train_router(train, delta=delta)
        except (ImportError, ValueError) as e:
            typer.echo(f"learned router skipped: {e}", err=True)
    cfg = RouterConfig(kind="rules", max_large_ratio=max_large_ratio, asr_confidence_tau=tau)
    report = evaluate_routing(
        rows,
        cfg,
        labels=str(labels),
        learned=learned,
        delta=delta,
        large_cost=large_cost,
        split=split,
    )
    name, results_dir = f"routing_{labels.stem}", get_settings().results_dir
    day = report.created_at.date()
    write_result(report, name, results_dir, day=day)
    md = write_markdown(to_markdown(report), name, results_dir, day=day)
    md.with_suffix(".svg").write_text(to_svg(report), encoding="utf-8")
    typer.echo(md.read_text(encoding="utf-8"))
    typer.echo(f"-> {md.with_suffix('.svg')}", err=True)
