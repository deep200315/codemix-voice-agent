from pydantic import Field, model_validator

from codemix.config.base import ConfigModel
from codemix.config.routing import RouterConfig
from codemix.config.stages import (
    ASRConfig,
    LLMRoutesConfig,
    RetrieverConfig,
    TTSConfig,
    VADConfig,
)


class PipelineConfig(ConfigModel):
    """Top-level config: `configs/*.yaml`. Baseline vs improved is just a different file."""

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

    @model_validator(mode="after")
    def _large_model_present(self) -> "PipelineConfig":
        if self.routing.needs_large_model and self.llm.large is None:
            raise ValueError(f"routing.kind={self.routing.kind!r} requires llm.large")
        return self
