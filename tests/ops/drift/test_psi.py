import math

import numpy as np
import pytest

from codemix.ops.drift.psi import (
    bin_proportions,
    categorical_psi,
    category_proportions,
    psi,
    psi_from_proportions,
    quantile_edges,
)


def test_identical_distributions_have_zero_psi() -> None:
    assert psi_from_proportions([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)


def test_known_value() -> None:
    expected = (0.4 - 0.8) * math.log(0.4 / 0.8) + (0.6 - 0.2) * math.log(0.6 / 0.2)
    assert psi_from_proportions([0.8, 0.2], [0.4, 0.6]) == pytest.approx(expected)


def test_empty_bin_is_smoothed_not_infinite() -> None:
    value = psi_from_proportions([1.0, 0.0], [0.5, 0.5])
    assert math.isfinite(value) and value > 1.0


def test_quantile_edges_come_from_the_reference() -> None:
    ref = np.arange(100, dtype=float)
    edges = quantile_edges(ref, bins=4)
    assert len(edges) == 3
    assert bin_proportions(ref, edges).tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_discrete_feature_collapses_tied_edges() -> None:
    ref = np.array([1.0] * 90 + [2.0] * 10)
    edges = quantile_edges(ref, bins=10)
    assert len(edges) == len(set(edges.tolist())) < 9
    assert bin_proportions(ref, edges).sum() == pytest.approx(1.0)


def test_scalar_psi_detects_a_mean_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, 2000)
    assert psi(ref, rng.normal(0.0, 1.0, 1000)) < 0.1
    assert psi(ref, rng.normal(1.0, 1.0, 1000)) > 0.2


def test_unseen_category_lands_in_the_other_bin() -> None:
    props = category_proportions(["a", "b", "zzz", "a"], ["a", "b"])
    assert props.tolist() == [0.5, 0.25, 0.25]
    assert categorical_psi(["a"] * 50 + ["b"] * 50, ["a"] * 50 + ["c"] * 50) > 0.2
