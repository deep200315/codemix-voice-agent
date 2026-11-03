import pytest

from codemix.components.rag.fusion import RRF_K, fuse
from codemix.domain.retrieval import Chunk


def ranking(*pairs: tuple[str, float]) -> list[Chunk]:
    return [Chunk(id=cid, text=cid, score=score) for cid, score in pairs]


AS_HEARD = ranking(("a", 0.70), ("b", 0.60), ("c", 0.50))
ROMANIZED = ranking(("c", 0.65), ("b", 0.55), ("d", 0.40))


def test_rrf_sums_reciprocal_ranks() -> None:
    # c: 1/63 + 1/61; b: 1/62 + 1/62; a: 1/61 alone; d: 1/63 alone.
    fused = fuse([AS_HEARD, ROMANIZED], k=4, method="rrf")
    assert [c.id for c in fused] == ["c", "b", "a", "d"]
    assert 1 / (RRF_K + 3) + 1 / (RRF_K + 1) > 2 / (RRF_K + 2)  # why c edges out b


def test_max_orders_by_best_cosine() -> None:
    fused = fuse([AS_HEARD, ROMANIZED], k=4, method="max")
    assert [c.id for c in fused] == ["a", "c", "b", "d"]


@pytest.mark.parametrize("method", ["rrf", "max"])
def test_scores_stay_each_chunks_best_cosine(method: str) -> None:
    fused = {c.id: c.score for c in fuse([AS_HEARD, ROMANIZED], k=4, method=method)}  # type: ignore[arg-type]
    assert fused == {"a": 0.70, "b": 0.60, "c": 0.65, "d": 0.40}


@pytest.mark.parametrize("method", ["rrf", "max"])
def test_one_ranking_comes_back_unchanged(method: str) -> None:
    assert fuse([AS_HEARD], k=2, method=method) == AS_HEARD[:2]  # type: ignore[arg-type]


def test_k_cuts_and_ties_go_to_cosine_then_first_appearance() -> None:
    assert [c.id for c in fuse([AS_HEARD, ROMANIZED], k=1)] == ["c"]
    # Mirror rankings: every chunk has the same RRF score.
    left, right = ranking(("x", 0.5), ("y", 0.9)), ranking(("y", 0.1), ("x", 0.2))
    assert [c.id for c in fuse([left, right], k=2)] == ["y", "x"]  # y's best cosine is higher
    same = ranking(("p", 0.5), ("q", 0.5))
    assert [c.id for c in fuse([same, same[::-1]], k=2)] == ["p", "q"]


def test_empty_rankings() -> None:
    assert fuse([[], []], k=3) == []
