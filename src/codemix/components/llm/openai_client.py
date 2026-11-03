"""Minimal OpenAI-compatible chat-completions client on stdlib `urllib`.

Works against cloud APIs and local servers that speak the same protocol: exo
(`http://<host>:52415/v1`), llama.cpp `llama-server`, `mlx_lm.server`, vLLM. The HTTP
transport is injectable, so tests never touch the network.
"""

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from codemix.config.settings import AppSettings
from codemix.domain.llm import Completion, Message

DEFAULT_BASE_URL = "https://api.openai.com/v1"
_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes


# (url, body, headers, timeout_s) -> response. Raises OSError on connection failure.
Transport = Callable[[str, bytes, dict[str, str], float], HttpResponse]


class LLMClientError(RuntimeError):
    """The server refused the request, kept failing, or returned an unexpected payload."""


def urllib_transport(
    url: str, body: bytes, headers: dict[str, str], timeout_s: float
) -> HttpResponse:
    """POST with `urllib`; HTTP error statuses are returned, not raised."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return HttpResponse(resp.status, resp.read())
    except urllib.error.HTTPError as e:
        return HttpResponse(e.code, e.read())


def resolve_api_key(env_var: str | None = None, settings: AppSettings | None = None) -> str | None:
    """`$<env_var>` if set, else `AppSettings.llm_api_key` (`CODEMIX_LLM_API_KEY`)."""
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    key = (settings or AppSettings()).llm_api_key
    return key.get_secret_value() if key else None


class OpenAIClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._transport = transport or urllib_transport
        self._sleep = sleep

    def chat(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Content of the first choice. Retries connection errors, timeouts, 429 and 5xx."""
        return self.complete(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
        ).text

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> Completion:
        """Like `chat`, plus the first choice's `finish_reason` ("stop", "length", ...)."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [m.as_dict() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        data = self._post(json.dumps(payload, ensure_ascii=False).encode())
        return Completion(text=_content(data), finish_reason=_finish_reason(data))

    def _post(self, body: bytes) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        last = ""
        for attempt in range(self.max_retries + 1):
            if attempt:
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
            try:
                resp = self._transport(self.url, body, headers, self.timeout_s)
            except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets
                last = f"{type(e).__name__}: {e}"
                continue
            if resp.status == 200:
                try:
                    data = json.loads(resp.body)
                except ValueError as e:
                    raise LLMClientError(f"{self.url}: response is not JSON: {e}") from e
                if not isinstance(data, dict):
                    raise LLMClientError(f"{self.url}: unexpected response {data!r:.200}")
                return data
            last = f"HTTP {resp.status}: {resp.body[:300].decode(errors='replace')}"
            if resp.status not in _RETRY_STATUS:
                break
        raise LLMClientError(f"{self.url}: {last}")


def _content(data: dict[str, Any]) -> str:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMClientError(f"no choices[0].message.content in response: {data!r:.300}") from e
    if content is None:
        return ""
    if isinstance(content, list):  # content parts: [{"type": "text", "text": "..."}]
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def _finish_reason(data: dict[str, Any]) -> str | None:
    """The first choice's `finish_reason`; None when the server leaves it out."""
    try:
        reason = data["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return reason if isinstance(reason, str) and reason else None
