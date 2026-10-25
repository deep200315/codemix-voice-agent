"""`codemix build-index | eval-rag`: the scenario KB retrieval index and its eval."""

from pathlib import Path

import typer

from codemix.cli.options import EMBEDDER_OPT, INDEX_OPT, MODEL_OPT, embedder_kind
from codemix.config.settings import get_settings

_QUERIES_OPT = typer.Option(None, help="Default: <scenario>/eval/rag_queries.jsonl")


def build_index_cmd(
    scenario: str,
    embedder: str = EMBEDDER_OPT,
    model: str = MODEL_OPT,
    scenarios_dir: Path = Path("scenarios"),
    out_dir: Path | None = INDEX_OPT,
) -> None:
    """Chunk and embed a scenario's KB into a retrieval index."""
    from codemix.components.rag.embedder import make_embedder
    from codemix.components.rag.index_builder import build_index, default_index_dir, load_index

    kind = embedder_kind(embedder)
    out = out_dir or default_index_dir(scenario, kind, get_settings().data_dir)
    path = build_index(
        scenario, make_embedder(kind, model), scenarios_dir=scenarios_dir, out_dir=out
    )
    m = load_index(path).manifest
    typer.echo(f"{m.n_chunks} chunks, {m.embedder} (dim {m.dim}) -> {path}")


def eval_rag(
    scenario: str,
    embedder: str = EMBEDDER_OPT,
    model: str = MODEL_OPT,
    k: int = typer.Option(4, min=1),
    queries: Path | None = _QUERIES_OPT,
    scenarios_dir: Path = Path("scenarios"),
    index_dir: Path | None = INDEX_OPT,
    rebuild: bool = typer.Option(False, help="Rebuild the index even if it is fresh"),
) -> None:
    """Retrieval eval (Recall@k, MRR by query mix); (re)builds a missing or stale index."""
    from codemix.components.rag.embedder import make_embedder
    from codemix.components.rag.faiss_retriever import FaissRetriever
    from codemix.components.rag.index_builder import build_index, default_index_dir, is_fresh
    from codemix.config.stages import FaissRetrieverConfig
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.rag import evaluate_retrieval, to_markdown

    kind = embedder_kind(embedder)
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
