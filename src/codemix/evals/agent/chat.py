"""`ChatFn`s for the caller simulator and judge over an OpenAI-compatible server.

Point `base_url` at a local mlx_lm.server (`http://127.0.0.1:8080/v1`), exo
(`http://<host>:52415/v1`), llama.cpp `llama-server` or a cloud API.
"""

from collections.abc import Sequence

from codemix.components.llm.chat_llm import ChatFn
from codemix.components.llm.openai_client import OpenAIClient, resolve_api_key
from codemix.domain.llm import Message


def openai_chat_fn(client: OpenAIClient, model: str) -> ChatFn:
    def chat(messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        return client.chat(messages, model=model, max_tokens=max_tokens, temperature=temperature)

    return chat


def remote_chat_fn(
    base_url: str, model: str, *, api_key_env: str | None = None, timeout_s: float = 60.0
) -> ChatFn:
    client = OpenAIClient(base_url, api_key=resolve_api_key(api_key_env), timeout_s=timeout_s)
    return openai_chat_fn(client, model)
