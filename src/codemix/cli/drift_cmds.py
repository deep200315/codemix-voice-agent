"""`codemix build-reference | drift`: drift reference windows and the drift check."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.cli.options import MODEL_OPT, embedder_kind
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from codemix.ops.drift.features import EmbedFn

_DRIFT_EMBEDDER_OPT = typer.Option(None, help="hashing or bge_m3 turn embeddings; omit: no MMD")


def _drift_embed(embedder: str | None, model: str) -> "tuple[EmbedFn | None, str | None]":
    if embedder is None:
        return None, None
    from codemix.components.rag.embedder import embedder_name, make_embedder

    emb = make_embedder(embedder_kind(embedder), model)
    return emb.embed, embedder_name(emb)


def build_reference_cmd(
    inputs: list[Path],
    out: Annotated[Path, typer.Option()] = Path("data/drift/reference.json"),
    embedder: str | None = _DRIFT_EMBEDDER_OPT,
    model: str = MODEL_OPT,
) -> None:
    """Drift reference from eval rows (synth / ASR JSONL) or a signed-off traffic log."""
    from codemix.ops.drift.features import build_reference
    from codemix.ops.drift.sources import read_sources

    embed, emb_name = _drift_embed(embedder, model)
    sources = [s for p in inputs for s in read_sources(p)]
    label = ", ".join(str(p) for p in inputs)
    ref = build_reference(sources, embed=embed, embedder=emb_name, source=label)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ref.model_dump_json() + "\n", encoding="utf-8")
    typer.echo(
        f"{ref.n_turns} turns, {len(ref.features)} features, "
        f"{len(ref.embeddings)} embeddings -> {out}"
    )


def drift_cmd(
    reference: Annotated[Path, typer.Option(help="Reference JSON from build-reference")],
    window: Annotated[Path, typer.Option(help="Traffic log JSONL to check")],
    embedder: str | None = _DRIFT_EMBEDDER_OPT,
    model: str = MODEL_OPT,
    name: str = typer.Option("drift", help="Result file name"),
    review_queue: Annotated[
        Path | None, typer.Option(help="Also queue flagged turns (JSONL)")
    ] = None,
    fail_on_alert: bool = typer.Option(False, help="Exit 2 when an alert fires (cron / CI)"),
) -> None:
    """PSI per turn feature and MMD on turn embeddings, window vs reference."""
    from codemix.domain.drift import ReferenceWindow
    from codemix.domain.traffic import TrafficRecord
    from codemix.evals.report import write_markdown, write_result
    from codemix.ops.drift.detector import DriftDetector
    from codemix.ops.drift.report import to_markdown
    from codemix.ops.drift.sources import read_sources
    from codemix.ops.feedback import select_for_review
    from codemix.ops.review_queue import JsonlReviewQueue

    ref = ReferenceWindow.model_validate_json(reference.read_text(encoding="utf-8"))
    embed, emb_name = _drift_embed(embedder, model)
    if embed is not None and ref.embedder not in (None, emb_name):
        typer.echo(f"embedder {emb_name} does not match the reference's {ref.embedder}", err=True)
        raise typer.Exit(1)
    rows = read_sources(window)
    detector = DriftDetector(ref, embed=embed)
    report = detector.report(rows, reference_name=str(reference), window_name=str(window))
    results_dir = get_settings().results_dir
    write_result(report, name, results_dir)
    write_markdown(md := to_markdown(report), name, results_dir)
    typer.echo(md)
    if review_queue is not None:
        traffic = [r for r in rows if isinstance(r, TrafficRecord)]
        n = JsonlReviewQueue(review_queue).push(select_for_review(traffic))
        typer.echo(f"{n} new turns queued for review -> {review_queue}", err=True)
    if fail_on_alert and report.alerting:
        raise typer.Exit(2)
