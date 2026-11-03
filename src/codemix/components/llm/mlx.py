"""Quantized Qwen on the Apple GPU via mlx-lm (Mac mode, plan.md §5). Needs [llm-mlx]."""

import importlib
from typing import Any

from codemix.components.llm.chat_llm import ChatLLM, CompletionFn, default_prompt
from codemix.components.llm.mlx_runner import MlxRunner
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.config.model_refs import resolve_adapter
from codemix.config.stages import MlxLLMConfig
from codemix.domain.llm import Message


class MlxLLM(ChatLLM):
    def __init__(
        self,
        cfg: MlxLLMConfig,
        *,
        prompt: ScenarioPrompt | None = None,
        generate_fn: CompletionFn | None = None,
    ) -> None:
        self.cfg = cfg
        prompt = prompt or default_prompt(cfg.scenario)
        super().__init__(
            generate_fn or load_mlx_runner(cfg, prompt).complete,
            prompt,
            max_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
        )


def prefix_anchor(prompt: ScenarioPrompt) -> list[Message]:
    """The scenario's static system message (no history, nothing retrieved).

    Each prompt's prefill is split where it stops sharing tokens with this one.
    """
    return prompt.messages([], [])[:1]


def load_mlx_runner(cfg: MlxLLMConfig, prompt: ScenarioPrompt | None = None) -> MlxRunner:
    """Load `cfg.model` (plus its adapter) with mlx-lm, sampling as `cfg` says."""
    adapter = resolve_adapter(cfg.adapter)  # models:/ refs -> registry artifact path
    mlx_lm: Any = importlib.import_module("mlx_lm")  # optional dep; stubs vary by version
    model, tokenizer = mlx_lm.load(cfg.model, adapter_path=adapter)[:2]
    # No anchor = mlx-lm's own one-pass prefill, exactly as before the cache existed.
    anchor = prefix_anchor(prompt) if prompt is not None and cfg.prefix_cache else []
    return MlxRunner(
        mlx_lm,
        model,
        tokenizer,
        prefix_cache=cfg.prefix_cache,
        anchor=anchor,
        repetition_penalty=cfg.repetition_penalty,
        repetition_context_size=cfg.repetition_context_size,
    )
