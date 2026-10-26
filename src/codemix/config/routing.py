from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from codemix.config.base import ConfigModel
from codemix.domain.enums import Lang

# small_guarded: the small model answers every turn, with the safety routes and the guard on
# (no large model needed: retries and guard regenerations go back to the small model).
RouterKind = Literal["always_small", "always_large", "rules", "learned", "small_guarded"]


class LanguageRouterConfig(ConfigModel):
    default: Lang = Lang.HI_EN
    hysteresis_turns: int = Field(default=2, ge=1)


class RouterConfig(ConfigModel):
    """Turn-router knobs (plan.md §6.2)."""

    kind: RouterKind = "always_small"
    asr_confidence_tau: float = Field(default=0.5, ge=0.0, le=1.0)
    max_large_ratio: float = Field(default=0.3, ge=0.0, le=1.0)
    latency_budget_ms: int = Field(default=1500, gt=0)
    cost_budget_per_call_inr: float = Field(default=1.0, ge=0.0)
    cascade_retries: int = Field(default=1, ge=0)
    model_path: Path | None = None
    language: LanguageRouterConfig = LanguageRouterConfig()

    @property
    def needs_large_model(self) -> bool:
        return self.kind not in ("always_small", "small_guarded")

    @model_validator(mode="after")
    def _learned_needs_model(self) -> "RouterConfig":
        if self.kind == "learned" and self.model_path is None:
            raise ValueError("routing.kind='learned' requires routing.model_path")
        return self
