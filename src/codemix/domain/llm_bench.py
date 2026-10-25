"""`codemix bench-llm` results: MLX LLM latency per prefill mode (prefix KV cache off / on)."""

from datetime import datetime

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.latency_eval import LatencyStats


class LlmBenchMode(DomainModel):
    """One mode over every prompt. Prefill runs until the first generated token."""

    name: str
    prefill: LatencyStats
    decode: LatencyStats
    total: LatencyStats
    prompt_tokens: float = Field(ge=0.0, description="Mean per call")
    reused_tokens: float = Field(ge=0.0, description="Mean prompt tokens served from the cache")
    generated_tokens: float = Field(ge=0.0, description="Mean per call, EOS included")
    same_tokens: int = Field(ge=0, description="Prompts where the output equals the first mode's")


class LlmBenchReport(DomainModel):
    config_name: str
    model: str
    adapter: str | None = None
    rows_path: str = ""
    n_prompts: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    temperature: float = Field(ge=0.0)
    created_at: datetime
    modes: tuple[LlmBenchMode, ...]
