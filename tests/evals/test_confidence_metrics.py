import pytest

from codemix.evals.metrics.confidence import mean_ci95, t_critical_95


def test_t_critical_values() -> None:
    assert t_critical_95(1) == 12.706
    assert t_critical_95(4) == 2.776
    assert t_critical_95(35) == t_critical_95(30)  # conservative between table rows
    assert t_critical_95(10_000) == 1.960
    with pytest.raises(ValueError):
        t_critical_95(0)


def test_mean_ci95_hand_computed() -> None:
    # mean 3, sample sd sqrt(2.5), n 5 -> 2.776 * 1.5811 / 2.2361 = 1.9629
    ci = mean_ci95([1, 2, 3, 4, 5])
    assert ci.n == 5 and ci.mean == 3.0
    assert ci.ci95 == pytest.approx(1.9629, abs=1e-4)


def test_mean_ci95_single_value_and_constant() -> None:
    assert mean_ci95([4]).ci95 is None
    assert mean_ci95([4, 4, 4]).ci95 == 0.0
    with pytest.raises(ValueError):
        mean_ci95([])
