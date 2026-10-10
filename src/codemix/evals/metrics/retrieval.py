"""Ranking metrics for one query's retrieved ids (pure functions)."""

from collections.abc import Collection, Sequence


def _check(gold: Collection[str], k: int | None) -> None:
    if not gold:
        raise ValueError("gold must contain at least one id")
    if k is not None and k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def recall_at_k(retrieved: Sequence[str], gold: Collection[str], k: int) -> float:
    """Share of the gold ids that appear in the top k."""
    _check(gold, k)
    wanted = set(gold)
    return len(wanted & set(retrieved[:k])) / len(wanted)


def hit_at_k(retrieved: Sequence[str], gold: Collection[str], k: int) -> float:
    """1.0 if any gold id is in the top k, else 0.0."""
    _check(gold, k)
    return float(any(r in gold for r in retrieved[:k]))


def first_hit_rank(retrieved: Sequence[str], gold: Collection[str]) -> int | None:
    """1-based rank of the first gold id, or None if none was retrieved."""
    _check(gold, None)
    return next((i for i, r in enumerate(retrieved, start=1) if r in gold), None)


def reciprocal_rank(retrieved: Sequence[str], gold: Collection[str], k: int | None = None) -> float:
    """1 / rank of the first gold id within the top k (all results if k is None), else 0."""
    _check(gold, k)
    rank = first_hit_rank(retrieved[:k] if k is not None else retrieved, gold)
    return 1.0 / rank if rank else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
