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


_FORM_OPT = typer.Option(
    [],
    "--query-form",
    help="as_heard | romanized | fused; repeat to compare (default: the retriever config's)",
)
_FUSION_OPT = typer.Option([], help="rrf | max, for --query-form fused; repeat to compare")
_K_OPT = typer.Option([4], min=1, help="Repeat to compare (e.g. --k 4 --k 6)")


def _choices(values: list[str], literal: object, default: str) -> list[str]:
    from typing import get_args

    allowed = get_args(literal)
    for v in values:
        if v not in allowed:
            raise typer.BadParameter(f"{v!r} is not one of {', '.join(allowed)}")
    return list(dict.fromkeys(values)) or [default]


def eval_rag(
    scenario: str,
    embedder: str = EMBEDDER_OPT,
    model: str = MODEL_OPT,
    k: list[int] = _K_OPT,
    query_form: list[str] = _FORM_OPT,
    fusion: list[str] = _FUSION_OPT,
    queries: Path | None = _QUERIES_OPT,
    scenarios_dir: Path = Path("scenarios"),
    index_dir: Path | None = INDEX_OPT,
    rebuild: bool = typer.Option(False, help="Rebuild the index even if it is fresh"),
) -> None:
    """Retrieval eval (Recall@k, MRR by query mix); (re)builds a missing or stale index.

    Queries are searched as written, the way the pipeline passes the caller turn as heard;
    `--query-form` picks what the retriever embeds from them. More than one form, fusion or
    k writes one comparison, rag_<scenario>_<embedder>_query_forms.
    """
    from codemix.components.rag.embedder import make_embedder
    from codemix.components.rag.faiss_retriever import FaissRetriever
    from codemix.components.rag.index_builder import build_index, default_index_dir, is_fresh
    from codemix.config.stages import FaissRetrieverConfig, Fusion, QueryForm
    from codemix.domain.rag_eval import QueryFormsReport, RetrievalReport
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.rag import evaluate_retrieval, query_forms_markdown, to_markdown

    kind = embedder_kind(embedder)
    settings = get_settings()
    emb = make_embedder(kind, model)
    index = index_dir or default_index_dir(scenario, kind, settings.data_dir)
    if rebuild or not is_fresh(index, emb):
        typer.echo(f"building index -> {index}", err=True)
        build_index(scenario, emb, scenarios_dir=scenarios_dir, out_dir=index)
    base = FaissRetrieverConfig(embedder=model, embedder_kind=kind, index_dir=index)
    forms = _choices(query_form, QueryForm, base.query_form)
    fusions = _choices(fusion, Fusion, base.fusion)
    queries = queries or scenarios_dir / scenario / "eval" / "rag_queries.jsonl"
    runs = []
    for top_k in dict.fromkeys(k):
        for form in forms:
            for fuse in fusions if form == "fused" else [None]:
                update = {"k": top_k, "query_form": form, "fusion": fuse or base.fusion}
                retriever = FaissRetriever(base.model_copy(update=update), embedder=emb)
                runs.append(
                    evaluate_retrieval(
                        retriever,
                        queries,
                        top_k,
                        scenario=scenario,
                        retriever_name=retriever.name,
                        query_form=form,
                        fusion=fuse,
                    )
                )
    day = runs[0].created_at.date()
    report: RetrievalReport | QueryFormsReport = runs[0]
    name, text = f"rag_{scenario}_{kind}", to_markdown(runs[0])
    if len(runs) > 1:
        report = QueryFormsReport(
            scenario=scenario,
            retriever=runs[0].retriever,
            queries=str(queries),
            created_at=runs[0].created_at,
            runs=tuple(runs),
        )
        name, text = f"rag_{scenario}_{kind}_query_forms", query_forms_markdown(report)
    write_result(report, name, settings.results_dir, day=day)
    md = write_markdown(text, name, settings.results_dir, day=day)
    typer.echo(md.read_text(encoding="utf-8"))
