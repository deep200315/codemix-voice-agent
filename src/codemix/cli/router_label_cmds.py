"""`codemix router-pairs | router-jobs | router-ingest`: offline router labels (Task 13, §6.2).

Both models answer the held-out turns on the same prompt and context -> blind A/B jobs for
the judges -> their scores, un-blinded, become the `RouterLabel` JSONL `train-router` reads.
"""

import glob
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from codemix.cli.options import SYNTH_TEST, synth_rows
from codemix.config.loader import load_pipeline_config
from codemix.config.settings import get_settings

ROUTER_DIR = Path("data/router")


def _describe(llm_cfg: Any) -> str:
    model = str(getattr(llm_cfg, "model", llm_cfg.kind))
    adapter = getattr(llm_cfg, "adapter", None)
    return f"{model} + {adapter}" if adapter else model


def _free_memory() -> None:
    """Collect dropped models; under MLX also hand their freed GPU buffers back."""
    import gc
    import sys

    gc.collect()
    mx = sys.modules.get("mlx.core")
    clear = getattr(mx, "clear_cache", None) or getattr(
        getattr(mx, "metal", None), "clear_cache", None
    )
    if callable(clear):
        clear()


def router_pairs(
    small_config: Annotated[
        Path, typer.Option(help="Pipeline config whose llm.small is the SMALL model")
    ] = Path("configs/local_mlx_sft.yaml"),
    large_config: Annotated[
        Path, typer.Option(help="Pipeline config whose llm.small is the LARGE model")
    ] = Path("configs/local_mlx_large.yaml"),
    rows: Annotated[Path, typer.Option(help="Held-out synth rows")] = SYNTH_TEST,
    out: Annotated[Path, typer.Option(help="Pairs JSONL; the progress log goes next to it")] = (
        ROUTER_DIR / "pairs.jsonl"
    ),
    limit: int | None = typer.Option(None, help="Only the first N rows (smoke runs)"),
    resume: bool = typer.Option(False, help="Continue a run from its progress log"),
    sequential: bool = typer.Option(
        True, help="All small replies, free that model, then all large ones (one model in memory)"
    ),
) -> None:
    """Answer held-out turns with the small and the large model on one prompt and context."""
    from codemix.components.factory import build_llm, build_retriever
    from codemix.components.llm.scenario_prompt import load_scenario_prompt
    from codemix.services.dialogue.retrieval_query import DEFAULT_K
    from codemix.training.model_jsonl import write_models
    from codemix.training.router_pairs import build_pairs
    from codemix.training.router_progress import PairProgressLog

    small_cfg, large_cfg = load_pipeline_config(small_config), load_pipeline_config(large_config)
    if (small_cfg.scenario, small_cfg.retriever) != (large_cfg.scenario, large_cfg.retriever):
        raise typer.BadParameter("the two configs must share the scenario and the retriever")
    prompt = load_scenario_prompt(small_cfg.scenario, get_settings().scenarios_dir)
    progress = PairProgressLog(out.with_suffix(".progress.jsonl"))
    typer.echo(f"progress log: {progress.path}", err=True)

    def on_progress(i: int, n: int) -> None:
        if i % 25 == 0 or i == n:
            typer.echo(f"  {i}/{n} replies", err=True)

    small_llm, large_llm = small_cfg.llm.small, large_cfg.llm.small
    try:
        pairs = build_pairs(
            synth_rows(rows)[:limit],
            lambda: build_llm(small_llm),
            lambda: build_llm(large_llm),
            build_retriever(small_cfg.retriever),
            prompt,
            k=int(getattr(small_cfg.retriever, "k", DEFAULT_K)),
            progress=progress,
            resume=resume,
            sequential=sequential,
            small_name=_describe(small_llm),
            large_name=_describe(large_llm),
            rows_path=str(rows),
            unload=_free_memory,
            on_progress=on_progress,
        )
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    write_models(pairs, out)
    n = len(pairs) or 1
    summary = {
        "pairs": len(pairs),
        "out": str(out),
        "small_schema_ok": sum(p.small_schema_ok for p in pairs) / n,
        "large_schema_ok": sum(p.large_schema_ok for p in pairs) / n,
        "small_mean_ms": sum(p.small_ms for p in pairs) / n,
        "large_mean_ms": sum(p.large_ms for p in pairs) / n,
    }
    typer.echo(json.dumps(summary, indent=2))


def router_jobs(
    pairs: Path,
    out: Annotated[
        Path, typer.Option(help="Folder for jobs_XX.jsonl, RUBRIC.md and key.json")
    ] = ROUTER_DIR / "jobs",
    files: int = typer.Option(4, min=1, help="Spread the jobs over this many files (judges)"),
    seed: int = typer.Option(0, help="Seed for the job order and the A/B order"),
    key: Annotated[
        Path | None, typer.Option(help="Where to write the private A/B key; default <out>/key.json")
    ] = None,
    force: bool = typer.Option(False, help="Replace an existing key that differs"),
) -> None:
    """Export blind A/B judge jobs, the judges' rubric and the private A/B key."""
    from codemix.domain.router_pairs import RouterPair
    from codemix.training.model_jsonl import read_models
    from codemix.training.router_judging import KEY_FILE, export_jobs

    try:
        paths = export_jobs(
            read_models(pairs, RouterPair), out, n_files=files, seed=seed, key_path=key, force=force
        )
    except (OSError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    for path in paths:
        typer.echo(str(path))
    typer.echo(f"rubric: {out / 'RUBRIC.md'}", err=True)
    typer.echo(f"key (keep it from the judges): {key or out / KEY_FILE}", err=True)


def _expand(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise typer.BadParameter(f"no score files match {pattern!r}")
        paths += [Path(m) for m in matches]
    return paths


def router_ingest(
    pairs: Path,
    scores: Annotated[
        list[str], typer.Option(help="Judge score JSONL files or quoted globs (repeatable)")
    ],
    key: Annotated[Path, typer.Option(help="key.json written by router-jobs")] = (
        ROUTER_DIR / "jobs" / "key.json"
    ),
    out: Annotated[Path, typer.Option(help="RouterLabel JSONL for train-router")] = (
        ROUTER_DIR / "router_labels.jsonl"
    ),
    allow_missing: bool = typer.Option(False, help="Skip jobs nobody scored instead of failing"),
) -> None:
    """Un-blind the judges' A/B scores into router labels (train-router, eval-routing)."""
    from codemix.domain.router_pairs import RouterPair
    from codemix.training.model_jsonl import read_models
    from codemix.training.router_judging import ingest_scores, read_key
    from codemix.training.router_train import write_labels

    try:
        blind = read_key(key)
        labels = ingest_scores(
            read_models(pairs, RouterPair), blind, _expand(scores), allow_missing=allow_missing
        )
    except (OSError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    write_labels(labels, out)
    n = len(labels) or 1
    summary = {
        "labels": len(labels),
        "missing": len(blind) - len(labels),
        "out": str(out),
        "large_wins": sum(r.large_score > r.small_score for r in labels),
        "small_wins": sum(r.small_score > r.large_score for r in labels),
        "ties": sum(r.small_score == r.large_score for r in labels),
        "small_mean": sum(r.small_score for r in labels) / n,
        "large_mean": sum(r.large_score for r in labels) / n,
    }
    typer.echo(json.dumps(summary, indent=2))
