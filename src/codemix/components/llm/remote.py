"""`LLM` over any OpenAI-compatible chat-completions server (the LARGE route, plan.md §6.2)."""

from collections.abc import Sequence
from typing import Any

from codemix.components.llm.chat_llm import ChatLLM, default_prompt
from codemix.components.llm.openai_client import DEFAULT_BASE_URL, OpenAIClient, resolve_api_key
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.components.llm.schema import reply_schema
from codemix.config.stages import RemoteLLMConfig
from codemix.domain.llm import Completion, Message


class RemoteLLM(ChatLLM):
    def __init__(
        self,
        cfg: RemoteLLMConfig,
        *,
        prompt: ScenarioPrompt | None = None,
        client: OpenAIClient | None = None,
    ) -> None:
        prompt = prompt or default_prompt(cfg.scenario)
        self.cfg = cfg
        self.client = client or OpenAIClient(
            cfg.base_url or DEFAULT_BASE_URL,
            api_key=resolve_api_key(cfg.api_key_env),
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
        )
        self._response_format = _response_format(cfg, prompt)
        super().__init__(
            self._complete, prompt, max_tokens=cfg.max_new_tokens, temperature=cfg.temperature
        )

    def _complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> Completion:
        return self.client.complete(
            messages,
            model=self.cfg.model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=self._response_format,
        )


def _response_format(cfg: RemoteLLMConfig, prompt: ScenarioPrompt) -> dict[str, Any] | None:
    if cfg.response_format == "json_object":
        return {"type": "json_object"}
    if cfg.response_format == "json_schema":
        schema = reply_schema(prompt.scenario.allowed_actions)
        return {"type": "json_schema", "json_schema": {"name": "AgentReply", "schema": schema}}
    return None
