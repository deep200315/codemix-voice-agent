"""`codemix prep-mucs | eval-asr | asr-summary`: ASR manifests, stage eval and its summary."""

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from codemix.config.loader import load_pipeline_config
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from codemix.domain.asr_eval import AsrReport


def prep_mucs(split_dir: Path, out: Path = Path("data/manifests/mucs_hi-en_test.jsonl")) -> None:
    """Build a JSONL manifest from an extracted MUCS split folder."""
    from codemix.data.mucs import build_mucs_manifest
    from codemix.evals.stage.asr import read_manifest

    path = build_mucs_manifest(split_dir, out)
    rows = read_manifest(path)
    mixed = sum("code_mixed" in r.tags for r in rows)
    typer.echo(f"{len(rows)} rows ({mixed} code-mixed) -> {path}")


def eval_asr(
    manifest: Path,
    config: Path = Path("configs/baseline.yaml"),
    limit: int | None = typer.Option(None, help="Only the first N rows (smoke runs)"),
    name: str | None = typer.Option(None, help="Result file name; default asr_<config>_<manifest>"),
    resume: bool = typer.Option(False, help="Continue a run from its progress log"),
) -> None:
    """Run the ASR stage eval, streaming results to results/live/<name>.jsonl."""
    from codemix.components.factory import build_asr
    from codemix.evals.report import write_result
    from codemix.evals.stage.asr import evaluate_asr
    from codemix.evals.stage.progress import ProgressLog

    cfg = load_pipeline_config(config)
    model = getattr(cfg.asr, "model", cfg.asr.kind)
    run_name = name or f"asr_{cfg.name}_{manifest.stem}"
    results_dir = get_settings().results_dir
    progress = ProgressLog(results_dir / "live" / f"{run_name}.jsonl")
    typer.echo(f"progress log: {progress.path}  (codemix dashboard {progress.path})", err=True)

    def on_progress(i: int, n: int) -> None:
        if i % 50 == 0 or i == n:
            typer.echo(f"  {i}/{n}", err=True)

    report = evaluate_asr(
        build_asr(cfg.asr),
        manifest,
        config_name=cfg.name,
        model=model,
        limit=limit,
        progress=progress,
        resume=resume,
        on_progress=on_progress,
    )
    write_result(report, run_name, results_dir, raw=True)
    _write_asr_summary(report, run_name, results_dir)


def _write_asr_summary(report: "AsrReport", name: str, results_dir: Path) -> None:
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.asr_summary import summarize_report, to_markdown

    summary = summarize_report(report)
    write_result(summary, name, results_dir, day=report.created_at.date())
    md = write_markdown(to_markdown(summary), name, results_dir, day=report.created_at.date())
    typer.echo(md.read_text(encoding="utf-8"))


def asr_summary(report_path: Path) -> None:
    """Re-derive the committable summary + markdown from a raw ASR report."""
    from codemix.domain.asr_eval import AsrReport

    report = AsrReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    _write_asr_summary(report, report_path.stem, get_settings().results_dir)
