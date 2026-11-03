from typing import Any, get_args

from pydantic import BaseModel, Field, model_validator

from codemix.config.base import ConfigModel
from codemix.config.routing import RouterConfig
from codemix.config.stages import (
    ASRConfig,
    LLMConfig,
    LLMRoutesConfig,
    RetrieverConfig,
    TTSConfig,
    VADConfig,
)

_ROUTES = ("small", "large")
# LLM kinds whose config names a scenario pack to prompt with (not the stub).
_SCENARIO_KINDS = frozenset(
    m.model_fields["kind"].default
    for m in get_args(get_args(LLMConfig)[0])
    if "scenario" in m.model_fields
)


def _scoped(stage: Any, scenario: str) -> Any:
    """An LLM stage config (dict or model) pointed at `scenario` unless it names its own."""
    if isinstance(stage, dict):
        if "scenario" in stage or stage.get("kind") not in _SCENARIO_KINDS:
            return stage
        return {**stage, "scenario": scenario}
    named = isinstance(stage, BaseModel) and "scenario" in type(stage).model_fields
    if named and "scenario" not in stage.model_fields_set:
        return stage.model_copy(update={"scenario": scenario})
    return stage


class PipelineConfig(ConfigModel):
    """Top-level config: `configs/*.yaml`. Baseline vs improved is just a different file.

    The LLM stages prompt with the pipeline's `scenario` unless they set their own, so
    `scenario: delivery` is the only line a config needs to change domain.
    """

    name: str
    description: str = Field(default="", description="One sentence for the console's system picker")
    scenario: str
    vad: VADConfig
    asr: ASRConfig
    llm: LLMRoutesConfig
    retriever: RetrieverConfig
    tts: TTSConfig
    routing: RouterConfig = RouterConfig()
    canary_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _llm_follows_scenario(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("scenario"), str):
            return data
        llm, scenario = data.get("llm"), data["scenario"]
        if isinstance(llm, dict):
            routes = {r: _scoped(llm[r], scenario) for r in _ROUTES if llm.get(r) is not None}
            return {**data, "llm": {**llm, **routes}}
        if isinstance(llm, LLMRoutesConfig):
            update = {r: _scoped(getattr(llm, r), scenario) for r in _ROUTES}
            return {**data, "llm": llm.model_copy(update=update)}
        return data

    @model_validator(mode="after")
    def _large_model_present(self) -> "PipelineConfig":
        if self.routing.needs_large_model and self.llm.large is None:
            raise ValueError(f"routing.kind={self.routing.kind!r} requires llm.large")
        return self
