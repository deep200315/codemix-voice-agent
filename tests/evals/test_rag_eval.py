import json
from pathlib import Path

import pytest

from codemix.domain.rag_eval import RetrievalReport
from codemix.domain.retrieval import Chunk
from codemix.evals.stage.rag import evaluate_retrieval, read_queries, to_markdown

# Hand-computed with k=2:
#   q1 hinglish  gold a    retrieved [a, b] -> recall 1,   rank 1
#   q2 hinglish  gold c    retrieved [a, b] -> recall 0,   no rank (c is 3rd, beyond k)
#   q3 english   gold b,z  retrieved [a, b] -> recall 0.5, rank 2
QUERIES = [
    {"id": "q1", "query": "first", "gold": ["a"], "mix": "hinglish"},
    {"id": "q2", "query": "second", "gold": ["c"], "mix": "hinglish"},
    {"id": "q3", "query": "third", "gold": ["b", "z"], "mix": "english"},
]


class FixedRetriever:
    name = "fixed"

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        ids = ["a", "b", "c"]
        return [Chunk(id=i, text=i, score=1.0 - n / 10) for n, i in enumerate(ids)][:k]


@pytest.fixture
def queries(tmp_path: Path) -> Path:
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(q) for q in QUERIES) + "\n\n", encoding="utf-8")
    return path


def test_evaluate_retrieval_hand_computed(queries: Path) -> None:
    report = evaluate_retrieval(FixedRetriever(), queries, k=2, scenario="demo")
    assert report.retriever == "fixed" and report.k == 2
    assert report.overall.n_queries == 3
    assert report.overall.recall_at_k == pytest.approx(0.5)
    assert report.overall.hit_rate_at_k == pytest.approx(2 / 3)
    assert report.overall.mrr == pytest.approx((1 + 0 + 0.5) / 3)
    assert report.slices["hinglish"].recall_at_k == pytest.approx(0.5)
    assert report.slices["english"].mrr == pytest.approx(0.5)
    assert [r.rank for r in report.results] == [1, None, 2]
    assert report.results[0].retrieved == ("a", "b") and report.results[0].scores == (1.0, 0.9)
    assert RetrievalReport.model_validate_json(report.model_dump_json()) == report


def test_markdown_has_a_row_per_slice(queries: Path) -> None:
    md = to_markdown(evaluate_retrieval(FixedRetriever(), queries, k=2))
    assert "Recall@2" in md
    assert "| all | 3 | 0.500 |" in md and "| english | 1 |" in md and "| hinglish | 2 |" in md


def test_read_queries_reports_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "q", "query": "x", "gold": [], "mix": "hinglish"}\n')
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        read_queries(path)
    path.write_text("\n".join(json.dumps(QUERIES[0]) for _ in range(2)))
    with pytest.raises(ValueError, match="duplicate"):
        read_queries(path)
