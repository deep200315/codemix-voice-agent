import numpy as np
import pytest

from codemix.ops.drift.mmd import median_bandwidth, mmd, mmd_test, pooled_sq_dists


def _gauss(seed: int, n: int = 150, dim: int = 8, shift: float = 0.0) -> np.ndarray:
    return np.random.default_rng(seed).normal(shift, 1.0, size=(n, dim))


def test_unbiased_mmd_is_near_zero_for_same_distribution() -> None:
    same = mmd(_gauss(0), _gauss(1))
    shifted = mmd(_gauss(0), _gauss(2, shift=1.0))
    assert abs(same) < 0.01
    assert shifted > 10 * abs(same)


def test_unbiased_estimate_can_go_negative() -> None:
    values = [mmd(_gauss(s, n=30), _gauss(s + 100, n=30)) for s in range(20)]
    assert min(values) < 0.0  # the biased V-statistic never is


def test_median_heuristic() -> None:
    pts = np.array([[0.0], [1.0], [3.0]])  # pairwise distances 1, 2, 3
    assert median_bandwidth(pooled_sq_dists(pts)) == pytest.approx(2.0)
    assert median_bandwidth(pooled_sq_dists(np.zeros((4, 2)))) == 1.0


def test_permutation_test_separates_shift_from_noise() -> None:
    shifted = mmd_test(_gauss(0), _gauss(1, shift=0.5), seed=0)
    same = mmd_test(_gauss(0), _gauss(1), seed=0)
    assert shifted.p_value < 0.01
    assert same.p_value > 0.05
    assert shifted.bandwidth > 0


def test_permutation_test_is_seeded() -> None:
    a = mmd_test(_gauss(0, n=40), _gauss(1, n=40), seed=7)
    b = mmd_test(_gauss(0, n=40), _gauss(1, n=40), seed=7)
    assert a == b


def test_needs_two_samples_per_side() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        mmd(_gauss(0, n=1), _gauss(1))
