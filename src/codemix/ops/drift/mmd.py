"""Unbiased RBF-kernel MMD² with a median-heuristic bandwidth and a permutation test (Task 17).

Catches a shift in turn embeddings that no single scalar shows (new topics, a new caller
population). The bandwidth comes from the pooled sample, which permuting labels leaves
unchanged, so every permutation reuses one kernel matrix and the null is computed in a few
matrix products.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_PERMUTATIONS = 500

Points = Sequence[Sequence[float]] | np.ndarray


@dataclass(frozen=True)
class MMDResult:
    mmd2: float
    p_value: float
    bandwidth: float


def pooled_sq_dists(z: np.ndarray) -> np.ndarray:
    sq = np.sum(z * z, axis=1)
    d2: np.ndarray = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (z @ z.T), 0.0)
    return d2


def median_bandwidth(sq_dists: np.ndarray) -> float:
    """Median off-diagonal pairwise distance; 1.0 when every point coincides."""
    upper = sq_dists[np.triu_indices_from(sq_dists, k=1)]
    med = float(np.median(np.sqrt(upper))) if upper.size else 0.0
    return med if med > 0.0 else 1.0


def _mmd2(kernel: np.ndarray, is_ref: np.ndarray) -> np.ndarray:
    """MMD²_u for each row of the boolean label matrix `is_ref` (shape P x N)."""
    s = is_ref.astype(float)
    t = 1.0 - s
    m, n = s.sum(axis=1), t.sum(axis=1)
    ks, kt = s @ kernel, t @ kernel
    diag = np.diag(kernel)
    within_ref = np.einsum("pn,pn->p", ks, s) - s @ diag
    within_cur = np.einsum("pn,pn->p", kt, t) - t @ diag
    between = np.einsum("pn,pn->p", ks, t)
    out: np.ndarray = (
        within_ref / (m * (m - 1)) + within_cur / (n * (n - 1)) - 2.0 * between / (m * n)
    )
    return out


def _kernel(ref: Points, cur: Points, bandwidth: float | None) -> tuple[np.ndarray, int, float]:
    x, y = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("MMD needs at least 2 samples on each side")
    d2 = pooled_sq_dists(np.vstack([x, y]))
    sigma = bandwidth or median_bandwidth(d2)
    return np.exp(-d2 / (2.0 * sigma**2)), len(x), sigma


def mmd(ref: Points, cur: Points, *, bandwidth: float | None = None) -> float:
    """Unbiased MMD² estimate (can be slightly negative when there is no difference)."""
    kernel, m, _ = _kernel(ref, cur, bandwidth)
    labels = np.arange(len(kernel)) < m
    return float(_mmd2(kernel, labels[None, :])[0])


def mmd_test(
    ref: Points,
    cur: Points,
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
    bandwidth: float | None = None,
) -> MMDResult:
    """MMD² plus a permutation p-value, (1 + #{null >= observed}) / (1 + n_permutations)."""
    kernel, m, sigma = _kernel(ref, cur, bandwidth)
    labels = np.arange(len(kernel)) < m
    observed = float(_mmd2(kernel, labels[None, :])[0])
    rng = np.random.default_rng(seed)
    perms = rng.permuted(np.tile(labels, (n_permutations, 1)), axis=1)
    null = _mmd2(kernel, perms)
    p_value = (1 + int(np.sum(null >= observed))) / (1 + n_permutations)
    return MMDResult(mmd2=observed, p_value=p_value, bandwidth=sigma)
