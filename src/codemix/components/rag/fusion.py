"""Merging the rankings of several forms of one query (as heard, romanized).

Both methods keep each chunk's `score` a cosine, its best over the rankings, so thresholds
on it (the router's weak-retrieval rule) mean the same whatever the query form; with RRF
the order is the fused rank, so scores need not be sorted.
"""

from collections.abc import Sequence

from codemix.config.stages import Fusion
from codemix.domain.retrieval import Chunk

RRF_K = 60  # the usual constant (Cormack et al. 2009); damps the gap between ranks 1 and 2


def fuse(rankings: Sequence[Sequence[Chunk]], k: int, method: Fusion = "rrf") -> list[Chunk]:
    """Top-`k` chunks over `rankings` (each best first), by reciprocal rank or best score.

    RRF scores a chunk sum(1 / (RRF_K + rank)) over the rankings that hold it; "max" takes
    its best cosine. Ties go to the higher cosine, then to the earlier first appearance. One
    ranking comes back as it is (cut to `k`): fusing a single form changes nothing.
    """
    if len(rankings) == 1:
        return list(rankings[0][:k])
    best: dict[str, Chunk] = {}  # by id, with the best score seen; dicts keep first appearance
    rrf: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            rrf[chunk.id] = rrf.get(chunk.id, 0.0) + 1.0 / (RRF_K + rank)
            seen = best.get(chunk.id)
            if seen is None or _score(chunk) > _score(seen):
                best[chunk.id] = chunk
    first = {cid: i for i, cid in enumerate(best)}

    def key(cid: str) -> tuple[float, float, int]:
        primary = rrf[cid] if method == "rrf" else _score(best[cid])
        return (-primary, -_score(best[cid]), first[cid])

    return [best[cid] for cid in sorted(best, key=key)[:k]]


def _score(chunk: Chunk) -> float:
    return chunk.score if chunk.score is not None else float("-inf")
