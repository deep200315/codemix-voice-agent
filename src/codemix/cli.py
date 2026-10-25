"""`codemix` command-line entry point. Later tasks add eval / drift / promote commands."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.apps import registry_cli
from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from codemix.config.scenario import ScenarioConfig
    from codemix.config.stages import EmbedderKind
    from codemix.domain.asr_eval import AsrReport
    from codemix.domain.synth import SynthRow, UnparsedRow
    from codemix.ops.drift.features import EmbedFn
    from codemix.ops.telemetry.metrics import TelemetryMetrics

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


@app.command("train-router")
def train_router_cmd(
    labels: Path,
    out: Annotated[Path, typer.Option(help="Where to save the router")] = Path("models/router.pkl"),
    delta: float = typer.Option(0.0, help="LARGE label when it wins by more than this"),
    c: float = typer.Option(1.0, help="Inverse L2 regularization strength"),
    threshold: float = typer.Option(0.5, help="P(LARGE) at or above which to route LARGE"),
) -> None:
    """Train the learned turn router on judge-scored small/large pairs (needs [router])."""
    from codemix.training.router_train import train_router_file

    try:
        summary = train_router_file(labels, out, delta=delta, c=c, threshold=threshold)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    typer.echo(summary.model_dump_json(indent=2))


@app.command("eval-routing")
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


@app.command("metrics-serve")
def metrics_serve(
    port: int = typer.Option(9464, help="Prometheus scrape port (0 = any free port)"),
    host: str = typer.Option("127.0.0.1", help="Bind address (0.0.0.0 for Docker on Linux)"),
    simulate: bool = typer.Option(False, help="Run synthetic turns through the pipeline"),
    config: Path = Path("configs/stub.yaml"),
    turns: int = typer.Option(0, min=0, help="With --simulate: stop after N turns (0 = never)"),
    interval: float = typer.Option(1.0, min=0.0, help="With --simulate: seconds between turns"),
) -> None:
    """Expose agent metrics on /metrics for Prometheus; --simulate also traces each turn."""
    import threading

    from codemix.ops.telemetry.metrics import TelemetryMetrics, start_metrics_server

    metrics = TelemetryMetrics()
    server = start_metrics_server(port, metrics=metrics, addr=host)
    typer.echo(f"metrics: http://{host}:{server.server_port}/metrics  (Ctrl+C to stop)")
    try:
        if simulate:
            _simulate_turns(config, metrics, turns=turns, interval=interval)
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def _simulate_turns(
    config: Path, metrics: "TelemetryMetrics", *, turns: int, interval: float
) -> None:
    import itertools
    import time

    import numpy as np

    from codemix.audio.io import TARGET_SR
    from codemix.ops.telemetry.observer import TelemetryObserver
    from codemix.ops.telemetry.tracing import setup_tracing
    from codemix.services.pipeline.pipeline import Pipeline

    settings = get_settings()
    provider = setup_tracing(settings)
    pipeline = Pipeline.from_config(load_pipeline_config(config), settings.scenarios_dir)
    pipeline.observers = (TelemetryObserver(provider.get_tracer("codemix"), metrics),)
    typer.echo(f"traces: {settings.otel_endpoint or settings.trace_jsonl}", err=True)
    rng = np.random.default_rng(0)
    try:
        for i in range(turns) if turns else itertools.count():
            seconds = 0.0 if i % 7 == 6 else rng.uniform(1.0, 5.0)  # some silent turns
            audio = (0.01 * rng.standard_normal(int(seconds * TARGET_SR))).astype(np.float32)
            pipeline.run(audio, TARGET_SR, session_id=f"demo-{i // 4}")
            time.sleep(interval)
    finally:
        provider.shutdown()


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


_DRIFT_EMBEDDER_OPT = typer.Option(None, help="hashing or bge_m3 turn embeddings; omit: no MMD")


def _drift_embed(embedder: str | None, model: str) -> "tuple[EmbedFn | None, str | None]":
    if embedder is None:
        return None, None
    from codemix.components.rag.embedder import embedder_name, make_embedder

    emb = make_embedder(_embedder_kind(embedder), model)
    return emb.embed, embedder_name(emb)


@app.command("build-reference")
def build_reference_cmd(
    inputs: list[Path],
    out: Annotated[Path, typer.Option()] = Path("data/drift/reference.json"),
    embedder: str | None = _DRIFT_EMBEDDER_OPT,
    model: str = _MODEL_OPT,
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


@app.command("drift")
def drift_cmd(
    reference: Annotated[Path, typer.Option(help="Reference JSON from build-reference")],
    window: Annotated[Path, typer.Option(help="Traffic log JSONL to check")],
    embedder: str | None = _DRIFT_EMBEDDER_OPT,
    model: str = _MODEL_OPT,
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


@app.command("shadow")
def shadow_cmd(
    traffic: Annotated[Path, typer.Option(help="Traffic log JSONL to replay")],
    candidate: Annotated[Path, typer.Option(help="Candidate pipeline config YAML")],
    name: str | None = typer.Option(None, help="Result file name; default shadow_<config>"),
) -> None:
    """Replay logged turns through a candidate's dialogue stack (never TTS) and compare."""
    from codemix.components.factory import build_llm, build_retriever
    from codemix.evals.report import write_result
    from codemix.ops.shadow import DialogueAgent, run_shadow, to_markdown
    from codemix.services.dialogue.manager import DialogueManager
    from codemix.services.pipeline.traffic_log import TrafficLog

    cfg = load_pipeline_config(candidate)
    settings = get_settings()
    scenario = load_scenario(cfg.scenario, settings.scenarios_dir)
    k = getattr(cfg.retriever, "k", 4)
    manager = DialogueManager(
        scenario, build_llm(cfg.llm.small), build_retriever(cfg.retriever), k=k
    )
    report = run_shadow(TrafficLog(traffic).read(), DialogueAgent(manager), candidate_name=cfg.name)
    # Both files quote caller turns, so they go to the gitignored raw/ folder.
    out = write_result(report, name or f"shadow_{cfg.name}", settings.results_dir, raw=True)
    out.with_suffix(".md").write_text(md := to_markdown(report), encoding="utf-8")
    typer.echo(md)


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


# Model registry + promotion gate (Task 16); the commands live in apps/registry_cli.py.
app.command("register")(registry_cli.register_cmd)
app.command("promote")(registry_cli.promote_cmd)
app.command("registry-list")(registry_cli.registry_list_cmd)


# --- Task 11: dialogue LLM fine-tune data, training and eval -------------------------------

_SYNTH_TRAIN = Path("data/synth/train.jsonl")
_SYNTH_TEST = Path("data/synth/test.jsonl")
_SFT_DIR = Path("data/sft")


def _synth_rows(path: Path) -> "list[SynthRow]":
    from codemix.domain.synth import SynthRow
    from codemix.synth.jsonl import read_jsonl

    candidates = read_jsonl(path)
    rows = [r for r in candidates if isinstance(r, SynthRow)]
    if len(rows) != len(candidates):
        typer.echo(f"{path}: skipped {len(candidates) - len(rows)} unparseable lines", err=True)
    return rows


@app.command("prep-sft")
def prep_sft(
    train: Annotated[Path, typer.Option(help="Gated synth train split")] = _SYNTH_TRAIN,
    test: Annotated[Path, typer.Option(help="Held-out template split")] = _SYNTH_TEST,
    out: Annotated[Path, typer.Option(help="Writes {train,valid,test}.jsonl here")] = _SFT_DIR,
    embedder: str = _EMBEDDER_OPT,
    model: str = _MODEL_OPT,
    scenario: str = typer.Option("collections", help="Scenario pack name"),
    scenarios_dir: Path = Path("scenarios"),
    index_dir: Path | None = _INDEX_OPT,
    k: int = typer.Option(6, min=1, help="Chunks retrieved per turn (must match inference: 6)"),
    valid_frac: float = typer.Option(0.1, help="Share of train templates held out as valid"),
    seed: int = 0,
    tokenizer: str | None = typer.Option(
        None, help="HF tokenizer for exact token counts (else a byte-based estimate)"
    ),
) -> None:
    """Build mlx-lm chat SFT data with the exact inference prompt + retrieved context."""
    import hashlib

    from codemix.components.llm.scenario_prompt import load_scenario_prompt
    from codemix.components.rag.embedder import embedder_name, make_embedder
    from codemix.components.rag.faiss_retriever import FaissRetriever
    from codemix.components.rag.index_builder import (
        build_index,
        default_index_dir,
        is_fresh,
        load_index,
    )
    from codemix.config.stages import FaissRetrieverConfig
    from codemix.domain.sft import SftSource
    from codemix.synth.stats import file_sha256
    from codemix.training.sft_data import build_sft_examples
    from codemix.training.sft_export import write_mlx_chat_jsonl
    from codemix.training.token_count import (
        APPROX_COUNTER,
        TokenCounter,
        approx_tokens,
        load_tokenizer_counter,
    )

    kind = _embedder_kind(embedder)
    emb = make_embedder(kind, model)
    index = index_dir or default_index_dir(scenario, kind, get_settings().data_dir)
    if not is_fresh(index, emb):
        typer.echo(f"building index -> {index}", err=True)
        build_index(scenario, emb, scenarios_dir=scenarios_dir, out_dir=index)
    cfg = FaissRetrieverConfig(embedder=model, embedder_kind=kind, index_dir=index, k=k)
    retriever = FaissRetriever(cfg, embedder=emb)
    prompt = load_scenario_prompt(scenario, scenarios_dir)
    kb = load_index(index).chunks
    prompt_key = prompt.system_prompt + "\0" + prompt.scenario.model_dump_json()
    source = SftSource(
        scenario=scenario,
        retriever=retriever.name,
        embedder=embedder_name(emb),
        index_dir=str(index),
        k=k,
        prompt_sha256=hashlib.sha256(prompt_key.encode()).hexdigest(),
        files={str(p): file_sha256(p) for p in (train, test)},
    )
    examples = {
        name: build_sft_examples(_synth_rows(path), prompt, retriever, kb=kb, k=k)
        for name, path in (("train", train), ("test", test))
    }
    counter: TokenCounter = approx_tokens
    counter_name = APPROX_COUNTER
    if tokenizer:
        counter, counter_name = load_tokenizer_counter(tokenizer), f"chat_template:{tokenizer}"
    manifest = write_mlx_chat_jsonl(
        examples["train"],
        examples["test"],
        out,
        source=source,
        valid_frac=valid_frac,
        seed=seed,
        token_counter=counter,
        token_counter_name=counter_name,
    )
    for name, st in manifest.splits.items():
        gold = manifest.gold_context[name]
        typer.echo(
            f"{name:5} {st.rows:5} rows {st.templates:4} templates  max {st.max_tokens} tokens "
            f"(mean {st.mean_tokens:.0f})  gold chunk added {gold.rows_gold_added}/"
            f"{gold.rows_citing} citing rows ({gold.gold_added_rate:.1%})"
        )
    typer.echo(
        f"shared templates {manifest.shared_templates}; longest example {manifest.max_tokens} "
        f"tokens ({counter_name}) -> {out}"
    )


@app.command("train-llm")
def train_llm(
    config: Path = Path("configs/train/llm_lora_mlx.yaml"),
    data: Annotated[Path, typer.Option(help="Output of `codemix prep-sft`")] = _SFT_DIR,
    dry_run: bool = typer.Option(False, help="Write mlx-lm's YAML and print the command only"),
) -> None:
    """QLoRA fine-tune of the dialogue LLM with mlx-lm (Apple Silicon)."""
    from codemix.config.loader import load_yaml
    from codemix.evals.report import write_result
    from codemix.training.llm_lora_mlx import (
        LoraTrainConfig,
        run_training,
        train_command,
        write_mlx_lora_yaml,
    )
    from codemix.training.sft_export import MANIFEST, read_manifest

    try:
        cfg = load_yaml(config, LoraTrainConfig)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    if not (data / "train.jsonl").is_file():
        typer.echo(f"{data}: no train.jsonl; run `codemix prep-sft` first", err=True)
        raise typer.Exit(1)
    if (data / MANIFEST).is_file():
        manifest = read_manifest(data)
        if manifest.max_tokens > cfg.max_seq_length:
            typer.echo(
                f"WARNING: longest example is {manifest.max_tokens} tokens "
                f"({manifest.token_counter}) > max_seq_length {cfg.max_seq_length}; "
                "mlx-lm truncates from the end, cutting off the reply being trained on",
                err=True,
            )
    path = write_mlx_lora_yaml(cfg, data)
    typer.echo(path.read_text(encoding="utf-8"))
    typer.echo(" ".join(train_command(cfg, data)))
    if dry_run:
        return
    typer.echo(f"training; log -> {cfg.adapter_path / 'train.log'} (tail -f to follow)", err=True)
    log = run_training(cfg, data)
    (cfg.adapter_path / "training_log.json").write_text(log.model_dump_json(indent=2), "utf-8")
    out = write_result(log, f"train_{cfg.name}", get_settings().results_dir)
    best = log.best_val
    typer.echo(
        f"exit {log.returncode}; final train loss {log.final_train_loss}; best val "
        f"{best.loss if best else None} @ {best.iteration if best else None}; test loss "
        f"{log.test_loss}; truncated batches {log.truncation_warnings} -> {out}"
    )
    if log.returncode != 0:
        raise typer.Exit(log.returncode or 1)


@app.command("eval-dialogue")
def eval_dialogue(
    config: Path = Path("configs/local_mlx.yaml"),
    rows: Annotated[Path, typer.Option(help="Held-out synth rows")] = _SYNTH_TEST,
    adapter: Annotated[
        Path | None, typer.Option(help="Local LoRA adapter dir; overrides llm.small.adapter")
    ] = None,
    limit: int | None = typer.Option(None, help="Only the first N rows (smoke runs)"),
    k: int | None = typer.Option(None, help="Chunks per turn; default the config's retriever k"),
    name: str | None = typer.Option(
        None, help="Result name; default dialogue_<config>[_<adapter>]"
    ),
    resume: bool = typer.Option(False, help="Continue a run from its progress log"),
) -> None:
    """Dialogue-LLM eval: schema, emotion/action, language match, policy, citations."""
    from codemix.components.factory import build_llm, build_retriever
    from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.dialogue import evaluate_dialogue
    from codemix.evals.stage.dialogue_progress import DialogueProgressLog
    from codemix.evals.stage.dialogue_report import summary, to_markdown

    settings = get_settings()
    cfg = load_pipeline_config(config)
    llm_cfg = cfg.llm.small
    if adapter is not None:
        if "adapter" not in type(llm_cfg).model_fields:
            raise typer.BadParameter(f"llm kind {llm_cfg.kind!r} takes no adapter")
        llm_cfg = llm_cfg.model_copy(update={"adapter": str(adapter)})
    adapter_ref: str | None = getattr(llm_cfg, "adapter", None)
    llm = build_llm(llm_cfg)
    prompt = getattr(llm, "prompt", None)
    if not isinstance(prompt, ScenarioPrompt):
        prompt = load_scenario_prompt(cfg.scenario, settings.scenarios_dir)
    run_name = name or f"dialogue_{cfg.name}" + (
        f"_{Path(adapter_ref).name}" if adapter_ref else ""
    )
    progress = DialogueProgressLog(settings.results_dir / "live" / f"{run_name}.jsonl")
    typer.echo(f"progress log: {progress.path}", err=True)

    def on_progress(i: int, n: int) -> None:
        if i % 25 == 0 or i == n:
            typer.echo(f"  {i}/{n}", err=True)

    report = evaluate_dialogue(
        llm,
        _synth_rows(rows),
        prompt,
        build_retriever(cfg.retriever),
        k=k if k is not None else int(getattr(cfg.retriever, "k", 4)),
        limit=limit,
        progress=progress,
        resume=resume,
        config_name=cfg.name,
        model=str(getattr(llm_cfg, "model", llm_cfg.kind)),
        adapter=adapter_ref,
        rows_path=str(rows),
        on_progress=on_progress,
    )
    day = report.created_at.date()
    write_result(report, run_name, settings.results_dir, day=day, raw=True)
    write_result(summary(report), run_name, settings.results_dir, day=day)
    md = write_markdown(to_markdown(report), run_name, settings.results_dir, day=day)
    typer.echo(md.read_text(encoding="utf-8"))


@app.command("eval-agent")
def eval_agent(
    suite: Annotated[list[Path], typer.Option(help="Suite YAML; repeat for several")],
    config: Path = Path("configs/stub.yaml"),
    mode: str = typer.Option("text", help="text | audio (TTS -> phone line -> ASR)"),
    simulator_model: str | None = typer.Option(None, help="Caller-simulator model name"),
    judge_model: str | None = typer.Option(None, help="Judge model name; omit for rules only"),
    llm_base_url: str | None = typer.Option(
        None, help="OpenAI-compatible server; default mlx_lm.server on :8080 (exo: :52415/v1)"
    ),
    api_key_env: str | None = typer.Option(None, help="Env var with the server's API key"),
    judge_labels: Annotated[
        Path | None, typer.Option(help="Hand labels: calibrate the judge, gate on κ")
    ] = None,
    judge_compliance: bool = typer.Option(False, help="Also ask the judge about compliance"),
    export_labels: Annotated[
        Path | None, typer.Option(help="Write the conversations out for hand labelling")
    ] = None,
    parallel: int = typer.Option(1, min=1, help="Concurrent cases (thread-safe agents only)"),
    limit: int | None = typer.Option(None, help="Only the first N cases of each suite"),
    snr_db: float = typer.Option(15.0, help="Audio mode: background-noise SNR"),
    seed: int = 0,
    name: str | None = typer.Option(None, help="Result name; default agent_<suite>_<config>"),
) -> None:
    """Multi-turn agent eval with simulated callers (golden + red-team suites)."""
    from codemix.evals.agent.run_eval import DEFAULT_LLM_BASE_URL, AgentEvalOptions, run_agent_eval

    if mode not in ("text", "audio"):
        raise typer.BadParameter(f"{mode!r} is not text or audio", param_hint="--mode")
    opts = AgentEvalOptions(
        suites=tuple(suite),
        config=config,
        mode="audio" if mode == "audio" else "text",
        simulator_model=simulator_model,
        judge_model=judge_model,
        llm_base_url=llm_base_url or DEFAULT_LLM_BASE_URL,
        api_key_env=api_key_env,
        judge_labels=judge_labels,
        judge_compliance=judge_compliance,
        export_labels=export_labels,
        parallel=parallel,
        limit=limit,
        snr_db=snr_db,
        seed=seed,
        name=name,
    )
    try:
        reports = run_agent_eval(opts, get_settings(), echo=lambda m: typer.echo(m, err=True))
    except (ConfigError, ValueError, RuntimeError) as e:  # incl. the judge calibration gate
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    for md in reports:
        typer.echo(md.read_text(encoding="utf-8"))
        typer.echo(f"-> {md}", err=True)


if __name__ == "__main__":
    app()
