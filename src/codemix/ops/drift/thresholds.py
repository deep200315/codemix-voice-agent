"""Drift alert thresholds (plan.md §8.5); load from YAML with `load_yaml` if they need tuning."""

from pydantic import Field, model_validator

from codemix.config.base import ConfigModel


class DriftThresholds(ConfigModel):
    """PSI > psi_alert alerts and > psi_warn warns; MMD alerts when its p-value < mmd_p_value.

    Features with fewer than `min_samples` values (embeddings: `min_embeddings`) are skipped.
    """

    psi_warn: float = Field(default=0.1, gt=0.0)
    psi_alert: float = Field(default=0.2, gt=0.0)
    mmd_p_value: float = Field(default=0.01, gt=0.0, lt=1.0)
    min_samples: int = Field(default=200, ge=2)
    min_embeddings: int = Field(default=20, ge=2)
    max_embeddings: int = Field(default=256, ge=2)
    n_permutations: int = Field(default=500, ge=1)
    seed: int = 0

    @model_validator(mode="after")
    def _ordered(self) -> "DriftThresholds":
        if self.psi_warn > self.psi_alert:
            raise ValueError("psi_warn must be <= psi_alert")
        return self
