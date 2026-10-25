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
    k: int = typer.Option(4, min=1, help="Chunks retrieved per turn (as at inference)"),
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


if __name__ == "__main__":
    app()
