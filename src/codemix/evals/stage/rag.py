"""Retrieval stage eval: Recall@k / hit rate / MRR overall and per query mix (Task 6)."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from codemix.domain.rag_eval import (
    QueryFormsReport,
    QueryResult,
    RagQuery,
    RetrievalMetrics,
    RetrievalReport,
)
from codemix.evals.metrics.retrieval import first_hit_rank, hit_at_k, mean, recall_at_k
from codemix.interfaces.retriever import Retriever


def read_queries(path: str | Path) -> list[RagQuery]:
    path = Path(path)
    queries: list[RagQuery] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            queries.append(RagQuery.model_validate_json(line))
        except ValidationError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    ids = [q.id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate query ids")
    return queries


def aggregate(results: Sequence[QueryResult], k: int) -> RetrievalMetrics:
    return RetrievalMetrics(
        n_queries=len(results),
        recall_at_k=mean([recall_at_k(r.retrieved, r.gold, k) for r in results]),
        hit_rate_at_k=mean([hit_at_k(r.retrieved, r.gold, k) for r in results]),
        mrr=mean([1.0 / r.rank if r.rank else 0.0 for r in results]),
    )


def evaluate_retrieval(
    retriever: Retriever,
    queries_path: str | Path,
    k: int = 4,
    *,
    scenario: str = "",
    retriever_name: str | None = None,
    query_form: str = "as_heard",
    fusion: str | None = None,
) -> RetrievalReport:
    """Each query is passed as written, as the pipeline passes the caller turn as heard; the
    retriever's own `query_form` decides what it embeds (`query_form` / `fusion` only label
    the report)."""
    results = []
    for q in read_queries(queries_path):
        chunks = retriever.search(q.query, k)[:k]
        retrieved = tuple(c.id for c in chunks)
        results.append(
            QueryResult(
                id=q.id,
                mix=q.mix,
                gold=q.gold,
                retrieved=retrieved,
                scores=tuple(c.score if c.score is not None else 0.0 for c in chunks),
                rank=first_hit_rank(retrieved, q.gold),
            )
        )
    mixes = sorted({r.mix for r in results})
    return RetrievalReport(
        scenario=scenario,
        retriever=retriever_name or str(getattr(retriever, "name", type(retriever).__name__)),
        queries=str(queries_path),
        k=k,
        query_form=query_form,
        fusion=fusion,
        created_at=datetime.now(UTC),
        overall=aggregate(results, k),
        slices={m: aggregate([r for r in results if r.mix == m], k) for m in mixes},
        results=tuple(results),
    )


def to_markdown(report: RetrievalReport) -> str:
    k = report.k
    rows = [("all", report.overall), *sorted(report.slices.items())]
    lines = [
        f"## Retrieval: {report.scenario} ({report.retriever}, query {run_label(report)})",
        "",
        f"| slice | queries | Recall@{k} | Hit@{k} | MRR@{k} |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {name} | {m.n_queries} | {m.recall_at_k:.3f} | {m.hit_rate_at_k:.3f} "
            f"| {m.mrr:.3f} |"
            for name, m in rows
        ),
    ]
    return "\n".join(lines) + "\n"


def run_label(report: RetrievalReport) -> str:
    """'as_heard', 'romanized', 'fused (rrf)'."""
    return f"{report.query_form} ({report.fusion})" if report.fusion else report.query_form


def query_forms_markdown(report: QueryFormsReport) -> str:
    """Per k, one table: a row per query mix, Recall@k / MRR@k per query form."""
    lines = [f"## Retrieval by query form: {report.scenario} ({report.retriever})"]
    for k in sorted({r.k for r in report.runs}):
        runs = [r for r in report.runs if r.k == k]
        slices = ["all", *sorted({s for r in runs for s in r.slices})]
        lines += [
            "",
            f"### k={k}: Recall@{k} / MRR@{k}",
            "",
            "| slice | queries | " + " | ".join(run_label(r) for r in runs) + " |",
            "|---|---:|" + "---:|" * len(runs),
        ]
        for name in slices:
            metrics = [r.overall if name == "all" else r.slices.get(name) for r in runs]
            n = next(m.n_queries for m in metrics if m is not None)
            cells = [f"{m.recall_at_k:.3f} / {m.mrr:.3f}" if m else "-" for m in metrics]
            lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
