import json
import threading
import urllib.error
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from codemix.components.llm.openai_client import (
    HttpResponse,
    LLMClientError,
    OpenAIClient,
    resolve_api_key,
    urllib_transport,
)
from codemix.config.settings import AppSettings
from codemix.domain.llm import Message

MSGS = [Message(role="system", content="be brief"), Message(role="user", content="hi")]
Completion = Callable[[object], HttpResponse]


def _client(transport: Any, **kw: Any) -> OpenAIClient:
    sleeps: list[float] = []
    client = OpenAIClient(
        "http://mini.local:52415/v1/", transport=transport, sleep=sleeps.append, **kw
    )
    client.sleeps = sleeps  # type: ignore[attr-defined]
    return client


def test_posts_openai_payload(make_transport: Any, make_completion: Completion) -> None:
    t = make_transport(make_completion("hello"))
    client = _client(t, api_key="sk-test", timeout_s=7)
    fmt = {"type": "json_object"}
    out = client.chat(MSGS, model="qwen", max_tokens=64, temperature=0.2, response_format=fmt)
    assert out == "hello"
    url, payload, headers, timeout = t.requests[0]
    assert url == "http://mini.local:52415/v1/chat/completions"
    assert payload["messages"] == [m.as_dict() for m in MSGS]
    assert payload["model"] == "qwen" and payload["max_tokens"] == 64
    assert payload["temperature"] == 0.2 and payload["response_format"] == fmt
    assert payload["stream"] is False
    assert headers["Authorization"] == "Bearer sk-test"
    assert timeout == 7


def test_no_key_means_no_auth_header(make_transport: Any, make_completion: Completion) -> None:
    t = make_transport(make_completion("x"))
    _client(t).chat(MSGS, model="m", max_tokens=1, temperature=0)
    assert "Authorization" not in t.requests[0][2]
    assert "response_format" not in t.requests[0][1]


def test_retries_transient_failures_with_backoff(
    make_transport: Any, make_completion: Completion
) -> None:
    t = make_transport(TimeoutError("slow"), HttpResponse(503, b"busy"), make_completion("ok"))
    client = _client(t, max_retries=2, backoff_s=0.5)
    assert client.chat(MSGS, model="m", max_tokens=1, temperature=0) == "ok"
    assert client.sleeps == [0.5, 1.0]  # type: ignore[attr-defined]


def test_gives_up_after_max_retries(make_transport: Any) -> None:
    t = make_transport(*[urllib.error.URLError("refused")] * 3)
    with pytest.raises(LLMClientError, match="refused"):
        _client(t, max_retries=2).chat(MSGS, model="m", max_tokens=1, temperature=0)
    assert len(t.requests) == 3


def test_client_errors_are_not_retried(make_transport: Any) -> None:
    t = make_transport(HttpResponse(401, b'{"error": "bad key"}'))
    with pytest.raises(LLMClientError, match=r"HTTP 401.*bad key"):
        _client(t).chat(MSGS, model="m", max_tokens=1, temperature=0)
    assert len(t.requests) == 1


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"choices": []}', b'{"error": "x"}'])
def test_malformed_responses_raise(make_transport: Any, body: bytes) -> None:
    with pytest.raises(LLMClientError):
        _client(make_transport(HttpResponse(200, body))).chat(
            MSGS, model="m", max_tokens=1, temperature=0
        )


@pytest.mark.parametrize(
    ("content", "expected"),
    [(None, ""), ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "ab")],
)
def test_content_variants(
    make_transport: Any, make_completion: Completion, content: object, expected: str
) -> None:
    t = make_transport(make_completion(content))
    assert _client(t).chat(MSGS, model="m", max_tokens=1, temperature=0) == expected


def test_resolve_api_key_prefers_config_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_LLM_KEY", "from-env")
    settings = AppSettings(llm_api_key="from-settings")
    assert resolve_api_key("MY_LLM_KEY", settings) == "from-env"
    assert resolve_api_key("UNSET_LLM_KEY_VAR", settings) == "from-settings"
    monkeypatch.delenv("CODEMIX_LLM_API_KEY", raising=False)
    assert resolve_api_key(None, AppSettings(_env_file=None)) is None


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status = 200 if body["model"] == "ok" else 400
        reply = (
            {"choices": [{"message": {"content": "pong"}}]} if status == 200 else {"error": "no"}
        )
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def local_server() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_urllib_transport_against_loopback_server(local_server: str) -> None:
    client = OpenAIClient(local_server, timeout_s=5)
    assert client.chat(MSGS, model="ok", max_tokens=4, temperature=0) == "pong"
    resp = urllib_transport(local_server + "/chat/completions", b'{"model": "x"}', {}, 5)
    assert resp.status == 400 and b"no" in resp.body


def _choice(content: str, **extra: object) -> HttpResponse:
    choice = {"index": 0, "message": {"role": "assistant", "content": content}, **extra}
    return HttpResponse(200, json.dumps({"choices": [choice]}).encode())


@pytest.mark.parametrize(
    ("extra", "reason"),
    [({"finish_reason": "length"}, "length"), ({"finish_reason": "stop"}, "stop"), ({}, None)],
)
def test_complete_reports_the_finish_reason(
    make_transport: Any, extra: dict[str, object], reason: str | None
) -> None:
    t = make_transport(_choice("Ji, aap", **extra), _choice("Ji, aap", **extra))
    done = _client(t).complete(MSGS, model="m", max_tokens=4, temperature=0)
    assert done.text == "Ji, aap" and done.finish_reason == reason
    assert _client(t).chat(MSGS, model="m", max_tokens=4, temperature=0) == "Ji, aap"
