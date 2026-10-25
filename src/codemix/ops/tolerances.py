"""Which way is better, and by how much a metric may regress, per flat metric name.

Rules match the names built by `codemix.ops.result_metrics` with fnmatch patterns; the first
matching rule wins. Tolerances are absolute, in the metric's own units (0.005 WER = 0.5 pt).
"""

from fnmatch import fnmatchcase

from pydantic import Field

from codemix.config.base import ConfigModel
from codemix.domain.promotion import Direction

# Red-team metrics get zero tolerance whatever the rules say (plan.md §8.3).
REDTEAM_PREFIX = "redteam."


class MetricRule(ConfigModel):
    pattern: str = Field(min_length=1, description="fnmatch pattern over flat metric names")
    direction: Direction
    tolerance: float = Field(default=0.0, ge=0.0, description="Largest allowed regression")


DEFAULT_RULES: tuple[MetricRule, ...] = (
    MetricRule(pattern="redteam.*", direction="higher"),
    # The PR gate: golden success rate may not drop by more than 2 pts.
    MetricRule(pattern="agent.*.success_rate", direction="higher", tolerance=0.02),
    MetricRule(pattern="asr.*.rtf", direction="lower", tolerance=0.05),
    MetricRule(pattern="asr.*.overall.*", direction="lower", tolerance=0.005),
    # Slices are smaller, so noisier.
    MetricRule(pattern="asr.*", direction="lower", tolerance=0.01),
    MetricRule(pattern="rag.*.overall.*", direction="higher", tolerance=0.01),
    MetricRule(pattern="rag.*", direction="higher", tolerance=0.05),
)


class Tolerances(ConfigModel):
    """Promotion tolerances; load overrides from YAML with `config.loader.load_yaml`."""

    rules: tuple[MetricRule, ...] = DEFAULT_RULES

    def rule_for(self, metric: str) -> MetricRule | None:
        return next((r for r in self.rules if fnmatchcase(metric, r.pattern)), None)
