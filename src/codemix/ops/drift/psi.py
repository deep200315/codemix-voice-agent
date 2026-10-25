"""Population Stability Index over reference-quantile bins (Task 17).

PSI = sum((cur_i - ref_i) * ln(cur_i / ref_i)). Rule of thumb: < 0.1 stable, 0.1-0.2 a
moderate shift, > 0.2 a significant one. Bins are floored at `eps` before the log, so a bin
that empties out (or a category the reference never saw) gives a large, finite PSI.
"""

from collections.abc import Sequence

import numpy as np

EPS = 1e-4
DEFAULT_BINS = 10


def quantile_edges(values: Sequence[float] | np.ndarray, bins: int = DEFAULT_BINS) -> np.ndarray:
    """Inner cut points at the reference's quantiles. Ties collapse, so a discrete feature
    simply gets fewer bins."""
    qs = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    edges: np.ndarray = np.unique(np.quantile(np.asarray(values, dtype=float), qs))
    return edges


def bin_proportions(
    values: Sequence[float] | np.ndarray, edges: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Share of `values` in each of the len(edges) + 1 bins; a value on an edge goes up."""
    idx = np.searchsorted(np.asarray(edges, dtype=float), np.asarray(values, dtype=float), "right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    out: np.ndarray = counts / max(counts.sum(), 1.0)
    return out


def category_proportions(values: Sequence[str], categories: Sequence[str]) -> np.ndarray:
    """Share of each category, plus a trailing bin for values outside `categories`."""
    index = {c: i for i, c in enumerate(categories)}
    counts = np.zeros(len(categories) + 1)
    for v in values:
        counts[index.get(v, len(categories))] += 1
    out: np.ndarray = counts / max(counts.sum(), 1.0)
    return out


def psi_from_proportions(
    ref: Sequence[float] | np.ndarray, cur: Sequence[float] | np.ndarray, eps: float = EPS
) -> float:
    r = np.clip(np.asarray(ref, dtype=float), eps, None)
    c = np.clip(np.asarray(cur, dtype=float), eps, None)
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def psi(
    ref: Sequence[float] | np.ndarray,
    cur: Sequence[float] | np.ndarray,
    *,
    bins: int = DEFAULT_BINS,
    eps: float = EPS,
) -> float:
    """PSI of a scalar feature, binned at the reference's quantiles."""
    edges = quantile_edges(ref, bins)
    return psi_from_proportions(bin_proportions(ref, edges), bin_proportions(cur, edges), eps)


def categorical_psi(ref: Sequence[str], cur: Sequence[str], *, eps: float = EPS) -> float:
    cats = sorted(set(ref))
    return psi_from_proportions(
        category_proportions(ref, cats), category_proportions(cur, cats), eps
    )
