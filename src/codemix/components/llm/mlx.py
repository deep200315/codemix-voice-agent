"""Quantized Qwen on the Apple GPU via mlx-lm (Mac mode, plan.md §5). Needs [llm-mlx]."""

import importlib
from collections.abc import Sequence
from typing import Any

from codemix.components.llm.chat_llm import ChatFn, ChatLLM, default_prompt
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.config.stages import MlxLLMConfig
from codemix.domain.llm import Message


class MlxLLM(ChatLLM):
    def __init__(
        self,
        cfg: MlxLLMConfig,
        *,
        prompt: ScenarioPrompt | None = None,
        generate_fn: ChatFn | None = None,
    ) -> None:
        self.cfg = cfg
        super().__init__(
            generate_fn or _MlxChat(cfg),
            prompt or default_prompt(cfg.scenario),
            max_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
        )


class _MlxChat:
    def __init__(self, cfg: MlxLLMConfig) -> None:
        if cfg.adapter and cfg.adapter.startswith("models:/"):
            raise NotImplementedError("registry refs (models:/...) are resolved in Task 16")
        mlx_lm: Any = importlib.import_module("mlx_lm")  # optional dep; stubs vary by version
        self._mlx_lm = mlx_lm
        self.model, self.tokenizer = mlx_lm.load(cfg.model, adapter_path=cfg.adapter)[:2]

    def __call__(self, messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        prompt = self.tokenizer.apply_chat_template(
            [m.as_dict() for m in messages], add_generation_prompt=True, tokenize=False
        )
        return str(
            self._mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                verbose=False,
                **_sampling_kwargs(temperature),
            )
        )


def _sampling_kwargs(temperature: float) -> dict[str, Any]:
    """mlx-lm >= 0.20 takes a `sampler`; older releases take `temp` directly."""
    try:
        from mlx_lm.sample_utils import make_sampler
    except ImportError:
        return {"temp": temperature}
    return {"sampler": make_sampler(temp=temperature)}
