"""Mean with a Student-t 95% confidence interval (MOS reporting, plan.md §4)."""

import math
from collections.abc import Sequence

from codemix.domain.mos import MeanCI

# Two-sided 95% critical values of Student's t by degrees of freedom.
_T95: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120,
    17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000,
    120: 1.980,
}  # fmt: skip
_Z95 = 1.960


def t_critical_95(df: int) -> float:
    """Exact for df <= 30; between table rows the smaller df is used (a wider, safe CI)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if df > max(_T95):
        return _Z95
    return _T95[max(k for k in _T95 if k <= df)]


def mean_ci95(values: Sequence[float]) -> MeanCI:
    if not values:
        raise ValueError("mean of no values")
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return MeanCI(n=n, mean=mean, ci95=None)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return MeanCI(n=n, mean=mean, ci95=t_critical_95(n - 1) * sd / math.sqrt(n))
