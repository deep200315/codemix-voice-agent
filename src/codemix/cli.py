"""`codemix` command-line entry point. Later tasks add eval / drift / promote commands."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from codemix.config.scenario import ScenarioConfig
    from codemix.config.stages import EmbedderKind
    from codemix.domain.asr_eval import AsrReport
    from codemix.domain.synth import SynthRow, UnparsedRow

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


@app.command("asr-summary")
def asr_summary(report_path: Path) -> None:
    """Re-derive the committable summary + markdown from a raw ASR report."""
    from codemix.domain.asr_eval import AsrReport

    report = AsrReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    _write_asr_summary(report, report_path.stem, get_settings().results_dir)


@app.command("render-tts")
def render_tts(
    config: Path = Path("configs/improved.yaml"),
    lines: Path = Path("scenarios/collections/eval/tts_lines.yaml"),
    out_dir: Annotated[
        Path | None, typer.Option(help="Default: data/tts_samples/<config name>")
    ] = None,
    limit: int | None = typer.Option(None, help="Only the first N lines (smoke runs)"),
) -> None:
    """Render MOS-study clips + manifest.jsonl with the config's TTS stage."""
    from codemix.components.factory import build_tts
    from codemix.evals.stage.tts_samples import load_tts_lines, render_samples

    cfg = load_pipeline_config(config)
    todo = load_tts_lines(lines)[:limit]
    out = out_dir or Path("data/tts_samples") / cfg.name
    manifest = render_samples(
        build_tts(cfg.tts),
        todo,
        out,
        system=cfg.name,
        on_progress=lambda n, line: typer.echo(f"  {n}/{len(todo)} {line.id}", err=True),
    )
    typer.echo(f"{len(todo)} clips -> {manifest}")


@app.command("eval-latency")
def eval_latency(
    config: Path = Path("configs/stub.yaml"),
    n: int = typer.Option(50, min=1, help="Pipeline calls to time"),
    manifest: Annotated[
        Path | None, typer.Option(help="ASR manifest; default synthetic clips")
    ] = None,
    limit: int = typer.Option(10, min=1, help="Utterances to take from the manifest"),
    name: str | None = typer.Option(None, help="Result file name; default latency_<config>"),
) -> None:
    """Time N pipeline calls and report per-stage p50/p95, cold vs warm."""
    import numpy as np

    from codemix.audio.io import TARGET_SR, load_audio
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.asr import read_manifest
    from codemix.evals.stage.latency import evaluate_latency, to_markdown
    from codemix.services.pipeline.pipeline import Pipeline

    settings = get_settings()
    cfg = load_pipeline_config(config)
    if manifest is not None:
        rows = read_manifest(manifest)[:limit]
        utterances = [load_audio(r.audio_path, r.start_s, r.end_s) for r in rows]
    else:
        rng = np.random.default_rng(0)
        utterances = [
            (0.01 * rng.standard_normal(int(s * TARGET_SR))).astype(np.float32)
            for s in (1.5, 3.0, 5.0)
        ]
    pipeline = Pipeline.from_config(cfg, settings.scenarios_dir)
    report = evaluate_latency(pipeline, utterances, n=n, sr=TARGET_SR, config_name=cfg.name)
    run_name = name or f"latency_{cfg.name}"
    day = report.created_at.date()
    out = write_result(report, run_name, settings.results_dir, day=day)
    write_markdown(to_markdown(report), run_name, settings.results_dir, day=day)
    typer.echo(to_markdown(report))
    typer.echo(f"-> {out}", err=True)


def _embedder_kind(value: str) -> "EmbedderKind":
    from typing import get_args

    from codemix.config.stages import EmbedderKind

    kinds = get_args(EmbedderKind)
    if value not in kinds:
        raise typer.BadParameter(f"{value!r} is not one of {', '.join(kinds)}")
    return value  # type: ignore[return-value]


_EMBEDDER_OPT = typer.Option("bge_m3", help="bge_m3 (needs the [rag] extra) or hashing (CI)")
_MODEL_OPT = typer.Option("BAAI/bge-m3", help="Embedding model for bge_m3")
_INDEX_OPT = typer.Option(None, help="Default: <data_dir>/indexes/<scenario>/<embedder>")
_QUERIES_OPT = typer.Option(None, help="Default: <scenario>/eval/rag_queries.jsonl")


@app.command("build-index")
def build_index_cmd(
    scenario: str,
    embedder: str = _EMBEDDER_OPT,
    model: str = _MODEL_OPT,
    scenarios_dir: Path = Path("scenarios"),
    out_dir: Path | None = _INDEX_OPT,
) -> None:
    """Chunk and embed a scenario's KB into a retrieval index."""
    from codemix.components.rag.embedder import make_embedder
    from codemix.components.rag.index_builder import build_index, default_index_dir, load_index

    kind = _embedder_kind(embedder)
    out = out_dir or default_index_dir(scenario, kind, get_settings().data_dir)
    path = build_index(
        scenario, make_embedder(kind, model), scenarios_dir=scenarios_dir, out_dir=out
    )
    m = load_index(path).manifest
    typer.echo(f"{m.n_chunks} chunks, {m.embedder} (dim {m.dim}) -> {path}")


@app.command("eval-rag")
def eval_rag(
    scenario: str,
    embedder: str = _EMBEDDER_OPT,
    model: str = _MODEL_OPT,
    k: int = typer.Option(4, min=1),
    queries: Path | None = _QUERIES_OPT,
    scenarios_dir: Path = Path("scenarios"),
    index_dir: Path | None = _INDEX_OPT,
    rebuild: bool = typer.Option(False, help="Rebuild the index even if it is fresh"),
) -> None:
    """Retrieval eval (Recall@k, MRR by query mix); (re)builds a missing or stale index."""
    from codemix.components.rag.embedder import make_embedder
    from codemix.components.rag.faiss_retriever import FaissRetriever
    from codemix.components.rag.index_builder import build_index, default_index_dir, is_fresh
    from codemix.config.stages import FaissRetrieverConfig
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.rag import evaluate_retrieval, to_markdown

    kind = _embedder_kind(embedder)
    settings = get_settings()
    emb = make_embedder(kind, model)
    index = index_dir or default_index_dir(scenario, kind, settings.data_dir)
    if rebuild or not is_fresh(index, emb):
        typer.echo(f"building index -> {index}", err=True)
        build_index(scenario, emb, scenarios_dir=scenarios_dir, out_dir=index)
    cfg = FaissRetrieverConfig(embedder=model, embedder_kind=kind, index_dir=index, k=k)
    retriever = FaissRetriever(cfg, embedder=emb)
    queries = queries or scenarios_dir / scenario / "eval" / "rag_queries.jsonl"
    report = evaluate_retrieval(
        retriever, queries, k, scenario=scenario, retriever_name=retriever.name
    )
    name = f"rag_{scenario}_{kind}"
    write_result(report, name, settings.results_dir, day=report.created_at.date())
    md = write_markdown(
        to_markdown(report), name, settings.results_dir, day=report.created_at.date()
    )
    typer.echo(md.read_text(encoding="utf-8"))


@app.command("dashboard")
def dashboard(
    progress_log: Path,
    host: str = typer.Option("127.0.0.1", help="Bind address (keep local; use an SSH tunnel)"),
    port: int = 8765,
) -> None:
    """Serve a live dashboard for an eval's progress log."""
    from codemix.apps.dashboard.server import make_server
    from codemix.evals.stage.progress import ProgressLog

    server = make_server(ProgressLog(progress_log), host=host, port=port)
    typer.echo(f"dashboard: http://{host}:{server.server_address[1]}  (Ctrl+C to stop)")
    server.serve_forever()


@app.command("synth-gate")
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


@app.command("synth-export")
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


@app.command("synth-ingest")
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


@app.command("chat")
def chat(
    config: Path = Path("configs/local_mlx.yaml"),
    say: Annotated[
        list[str] | None, typer.Option(help="Caller turns to send in order; omit for interactive")
    ] = None,
) -> None:
    """Text-mode conversation with the configured LLM + retriever (no audio)."""
    import time

    from codemix.components.factory import build_llm, build_retriever
    from codemix.services.dialogue.manager import DialogueManager

    cfg = load_pipeline_config(config)
    scenario = load_scenario(cfg.scenario, get_settings().scenarios_dir)
    manager = DialogueManager(scenario, build_llm(cfg.llm.small), build_retriever(cfg.retriever))
    turns = iter(say) if say else iter(lambda: input("caller> "), "")
    for text in turns:
        t0 = time.perf_counter()
        step = manager.run_turn("cli", text)
        r = step.reply
        if say:
            typer.echo(f"caller> {text}")
        typer.echo(f"agent>  {r.text}")
        typer.echo(
            f"        [{r.emotion} | {r.action} | cites {list(r.citations)} | "
            f"intent {step.signals.intent} | {time.perf_counter() - t0:.1f}s]"
        )


_HOST_OPT = typer.Option("127.0.0.1", help="Bind address (keep local; use an SSH tunnel)")
_SCENARIOS_OPT = typer.Option(None, help="Default: CODEMIX_SCENARIOS_DIR")


@app.command("serve")
def serve(
    config: Annotated[
        Path | None, typer.Option(help="Default config; others beside it are selectable")
    ] = None,
    host: str = _HOST_OPT,
    port: int = 8000,
    scenarios_dir: Path | None = _SCENARIOS_OPT,
    max_utterance_s: float = typer.Option(30.0, min=1.0, help="Longer utterances are rejected"),
) -> None:
    """Serve the voice WebSocket (/v1/ws), /healthz and /v1/configs with uvicorn."""
    import uvicorn

    from codemix.apps.server.app import create_app

    settings = get_settings()
    try:
        api = create_app(
            config or settings.config_path,
            scenarios_dir or settings.scenarios_dir,
            max_utterance_s=max_utterance_s,
        )
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(f"ws://{host}:{port}/v1/ws  (see src/codemix/apps/server/PROTOCOL.md)", err=True)
    uvicorn.run(api, host=host, port=port)


@app.command("demo")
def demo(
    baseline: Path = Path("configs/baseline.yaml"),
    improved: Annotated[
        Path, typer.Option(help="e.g. configs/local_mlx.yaml for offline Mac mode")
    ] = Path("configs/improved.yaml"),
    scenarios_dir: Path | None = _SCENARIOS_OPT,
    host: str = _HOST_OPT,
    port: int = 7860,
) -> None:
    """Gradio demo: mic in, baseline/improved toggle, per-stage cold/warm latency."""
    from codemix.apps.demo.app import build_demo

    configs = {"baseline": baseline, "improved": improved}
    try:
        ui = build_demo(configs, scenarios_dir or get_settings().scenarios_dir)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    ui.launch(server_name=host, server_port=port)


@app.command("mos")
def mos(
    manifest: Annotated[
        list[Path], typer.Option(help="A render-tts manifest.jsonl; repeat once per system")
    ],
    ratings: Annotated[
        Path | None, typer.Option(help="Ratings JSONL; default <data_dir>/mos/ratings.jsonl")
    ] = None,
    seed: str = typer.Option("", help="Study seed; changes every rater's clip order"),
    host: str = _HOST_OPT,
    port: int = 7861,
) -> None:
    """Blind MOS + emotion-agreement listening test (Gradio)."""
    from codemix.apps.mos.app import build_mos_app

    out = ratings or get_settings().data_dir / "mos" / "ratings.jsonl"
    ui = build_mos_app(manifest, out, seed=seed)
    typer.echo(f"ratings -> {out}  (then: codemix mos-report {out})", err=True)
    ui.launch(server_name=host, server_port=port)


@app.command("mos-report")
def mos_report(ratings: Path, name: str = typer.Option("mos", help="Result file name")) -> None:
    """MOS ± 95% CI and emotion agreement per system -> results/<date>/<name>.{json,md}."""
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.mos import aggregate_ratings, to_markdown

    if not ratings.is_file():
        typer.echo(f"{ratings}: no such ratings file", err=True)
        raise typer.Exit(1)
    report = aggregate_ratings(ratings)
    results_dir, day = get_settings().results_dir, report.created_at.date()
    out = write_result(report, name, results_dir, day=day)
    write_markdown(to_markdown(report), name, results_dir, day=day)
    typer.echo(to_markdown(report))
    typer.echo(f"-> {out}", err=True)


if __name__ == "__main__":
    app()
