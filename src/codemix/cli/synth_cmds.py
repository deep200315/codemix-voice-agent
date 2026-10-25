"""`codemix synth-gate | synth-export | synth-ingest`: gate, split and round-trip synth data."""

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from codemix.config.loader import ConfigError, load_scenario
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from codemix.config.scenario import ScenarioConfig
    from codemix.domain.synth import SynthRow, UnparsedRow


def synth_gate(
    rows_path: Path,
    scenario: str = typer.Option("collections", help="Scenario pack name"),
    out_dir: Path = Path("data/synth"),
    scenarios_dir: Path = Path("scenarios"),
    test_frac: float = 0.15,
    seed: int = 0,
) -> None:
    """Quality-gate a synthetic JSONL file and split the kept rows by template."""
    from codemix.synth.jsonl import read_jsonl

    try:
        cfg = load_scenario(scenario, scenarios_dir)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    _gate_and_split(read_jsonl(rows_path, scenario=scenario), cfg, out_dir, test_frac, seed)


def _gate_and_split(
    rows: "Iterable[SynthRow | UnparsedRow]",
    cfg: "ScenarioConfig",
    out_dir: Path,
    test_frac: float,
    seed: int,
) -> None:
    from codemix.synth.gate import gate
    from codemix.synth.jsonl import write_jsonl
    from codemix.synth.split import split_by_template

    result = gate(rows, cfg)
    train, test = split_by_template(result.kept, test_frac=test_frac, seed=seed)
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")
    rejected = out_dir / "rejected.jsonl"
    rejected.write_text("".join(r.model_dump_json() + "\n" for r in result.rejected), "utf-8")
    stats = result.stats.model_dump_json(indent=2)
    (out_dir / "gate_stats.json").write_text(stats + "\n", encoding="utf-8")
    typer.echo(stats)
    typer.echo(f"train {len(train)} / test {len(test)} rows -> {out_dir}")

    from codemix.evals.report import write_markdown
    from codemix.evals.report import write_result as write_report
    from codemix.synth.stats import dataset_stats, file_sha256, to_markdown

    manifest = dataset_stats(train, test, rejected=len(result.rejected)).model_copy(
        update={
            "files": {
                p.name: file_sha256(p) for p in (out_dir / "train.jsonl", out_dir / "test.jsonl")
            }
        }
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", "utf-8")
    results_dir = get_settings().results_dir
    write_report(manifest, f"synth_{cfg.name}", results_dir)
    md = write_markdown(to_markdown(manifest), f"synth_{cfg.name}", results_dir)
    typer.echo(md.read_text(encoding="utf-8"))


def synth_export(
    scenario: str = typer.Option("collections", help="Scenario pack name"),
    out_dir: Path = Path("data/synth/jobs"),
    batches: int = typer.Option(8, min=1),
    scenarios_dir: Path = Path("scenarios"),
    seed: int = 0,
) -> None:
    """Export one prompt per template, split into batches for external writers."""
    from codemix.config.synth import load_synth_spec
    from codemix.synth.batch import export_batches

    cfg = load_scenario(scenario, scenarios_dir)
    paths = export_batches(
        cfg, load_synth_spec(scenario, scenarios_dir), out_dir, n_batches=batches, seed=seed
    )
    typer.echo(f"{len(paths)} batches -> {out_dir}")


def synth_ingest(
    outputs: list[Path],
    scenario: str = typer.Option("collections", help="Scenario pack name"),
    out_dir: Path = Path("data/synth"),
    scenarios_dir: Path = Path("scenarios"),
    check: bool = typer.Option(False, help="Only report parse/gate failures; write nothing"),
    test_frac: float = 0.15,
    seed: int = 0,
) -> None:
    """Parse externally written dialogues ({template_id, dialogue} JSONL), gate and split."""
    from codemix.config.synth import load_synth_spec
    from codemix.synth.batch import ingest_outputs
    from codemix.synth.gate import gate

    cfg = load_scenario(scenario, scenarios_dir)
    rows = ingest_outputs(outputs, cfg, load_synth_spec(scenario, scenarios_dir))
    if not check:
        _gate_and_split(rows, cfg, out_dir, test_frac, seed)
        return
    result = gate(rows, cfg)
    typer.echo(result.stats.model_dump_json(indent=2))
    for r in result.rejected:
        typer.echo(f"REJECTED {r.rejection.reason}: {r.rejection.detail}  [{r.row.template_id}]")
