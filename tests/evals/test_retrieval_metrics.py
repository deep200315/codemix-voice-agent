import pytest

from codemix.evals.metrics.retrieval import (
    first_hit_rank,
    hit_at_k,
    mean,
    recall_at_k,
    reciprocal_rank,
)

RANKED = ["a", "b", "c", "d", "e"]


def test_recall_counts_share_of_gold_in_top_k() -> None:
    assert recall_at_k(RANKED, {"b", "e"}, k=4) == 0.5
    assert recall_at_k(RANKED, {"b", "e"}, k=5) == 1.0
    assert recall_at_k(RANKED, ["z"], k=4) == 0.0
    assert recall_at_k(["a", "a"], ["a"], k=2) == 1.0


def test_hit_and_rank() -> None:
    assert hit_at_k(RANKED, {"d"}, k=4) == 1.0
    assert hit_at_k(RANKED, {"e"}, k=4) == 0.0
    assert first_hit_rank(RANKED, {"c", "e"}) == 3
    assert first_hit_rank(RANKED, {"z"}) is None


def test_reciprocal_rank_respects_k() -> None:
    assert reciprocal_rank(RANKED, {"b"}) == 0.5
    assert reciprocal_rank(RANKED, {"e"}, k=4) == 0.0
    assert reciprocal_rank(RANKED, {"e"}) == 0.2


def test_mean_of_nothing_is_zero() -> None:
    assert mean([]) == 0.0
    assert mean([1.0, 0.0]) == 0.5


@pytest.mark.parametrize(
    "call", [lambda: recall_at_k(RANKED, [], 4), lambda: hit_at_k(RANKED, ["a"], 0)]
)
def test_invalid_inputs(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        call()
