import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from pydantic import SecretStr

from codemix.components.deepgram import client as dg
from codemix.components.deepgram.client import (
    DeepgramClient,
    DeepgramError,
    HttpRequest,
    HttpResponse,
    MissingDeepgramKeyError,
    resolve_api_key,
    urllib_transport,
)
from codemix.config.settings import AppSettings

KEY = "dg-secret-abc123"


def _client(transport: Any, **kw: Any) -> tuple[DeepgramClient, list[float]]:
    sleeps: list[float] = []
    client = DeepgramClient(
        SecretStr(KEY), transport=transport, sleep=sleeps.append, backoff_s=0.5, **kw
    )
    return client, sleeps


def _error(status: int, code: str = "BAD", msg: str = "nope", **headers: str) -> HttpResponse:
    body = json.dumps({"err_code": code, "err_msg": msg, "request_id": "r-1"}).encode()
    return HttpResponse(status, body, {k.replace("_", "-"): v for k, v in headers.items()})


def test_post_sends_the_key_only_in_the_authorization_header(fake_deepgram: Any) -> None:
    fake = fake_deepgram(HttpResponse(200, b"{}"))
    client, _ = _client(fake, base_url="https://api.in.deepgram.com/", timeout_s=7.0)
    params = [("model", "nova-3"), ("keyterm", "due date"), ("keyterm", "EMI")]
    resp = client.post("/v1/listen", params, b"RIFF", "audio/wav")
    assert resp.status == 200
    [req] = fake.requests
    assert req.method == "POST" and req.body == b"RIFF" and req.timeout_s == 7.0
    assert req.url == (
        "https://api.in.deepgram.com/v1/listen?model=nova-3&keyterm=due%20date&keyterm=EMI"
    )
    assert req.headers == {"Authorization": f"Token {KEY}", "Content-Type": "audio/wav"}
    assert KEY not in req.url
    assert KEY not in repr(client)


def test_ws_url_swaps_the_scheme() -> None:
    client, _ = _client(None)
    assert client.ws_url("/v2/speak", [("model", "flux-sravani-te")]) == (
        "wss://api.deepgram.com/v2/speak?model=flux-sravani-te"
    )
    local, _ = _client(None, base_url="http://127.0.0.1:9000")
    assert local.ws_url("/v2/speak") == "ws://127.0.0.1:9000/v2/speak"


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_rate_limits_and_server_errors_are_retried_with_backoff(
    fake_deepgram: Any, status: int
) -> None:
    fake = fake_deepgram(_error(status), _error(status), HttpResponse(200, b"ok"))
    client, sleeps = _client(fake, max_retries=2)
    assert client.post("/v1/listen", [], b"", "audio/wav").body == b"ok"
    assert len(fake.requests) == 3
    assert sleeps == [0.5, 1.0]


def test_retry_after_is_honoured_and_capped(fake_deepgram: Any) -> None:
    fake = fake_deepgram(
        _error(429, retry_after="2"), _error(429, retry_after="600"), HttpResponse(200, b"ok")
    )
    client, sleeps = _client(fake, max_retries=2)
    client.post("/v1/listen", [], b"", "audio/wav")
    assert sleeps == [2.0, dg.MAX_RETRY_AFTER_S]


def test_the_last_failure_names_deepgrams_code_and_message(fake_deepgram: Any) -> None:
    fake = fake_deepgram(_error(503, "BUSY", "try later"), _error(503, "BUSY", "try later"))
    client, _ = _client(fake, max_retries=1)
    with pytest.raises(DeepgramError, match=r"HTTP 503 BUSY: try later \(request_id r-1\)") as e:
        client.post("/v1/listen", [], b"", "audio/wav")
    assert e.value.status == 503 and e.value.code == "BUSY"


def test_client_errors_fail_at_once(fake_deepgram: Any) -> None:
    fake = fake_deepgram(_error(400, "INVALID_QUERY_PARAMETER", "bad language_hint"))
    client, sleeps = _client(fake, max_retries=3)
    with pytest.raises(DeepgramError, match="INVALID_QUERY_PARAMETER: bad language_hint"):
        client.post("/v1/listen", [], b"", "audio/wav")
    assert len(fake.requests) == 1 and sleeps == []


def test_an_echoed_key_is_scrubbed_from_the_error(fake_deepgram: Any) -> None:
    body = f"invalid credentials: Token {KEY}".encode()
    client, _ = _client(fake_deepgram(HttpResponse(401, body)), max_retries=0)
    with pytest.raises(DeepgramError) as e:
        client.post("/v2/speak", [], b"", "application/json")
    assert KEY not in str(e.value) and "***" in str(e.value)


def test_network_failures_are_retried_then_reported(fake_deepgram: Any) -> None:
    fake = fake_deepgram(ConnectionResetError("reset"), TimeoutError("slow"))
    client, sleeps = _client(fake, max_retries=1)
    with pytest.raises(DeepgramError, match="after 2 attempts: TimeoutError: slow") as e:
        client.post("/v1/listen", [], b"", "audio/wav")
    assert e.value.status is None and sleeps == [0.5]


def test_a_non_json_error_body_is_shown_shortened() -> None:
    assert dg.error_detail(b"<html>" + b"x" * 1000) == (None, "<html>" + "x" * 294)
    assert dg.error_detail(b'{"category": "X", "message": "m"}') == ("X", "m")


def test_missing_key_names_both_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in dg.KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dg, "get_settings", lambda: AppSettings(_env_file=None))
    with pytest.raises(
        MissingDeepgramKeyError, match="CODEMIX_DEEPGRAM_API_KEY or DEEPGRAM_API_KEY"
    ):
        resolve_api_key()
    with pytest.raises(MissingDeepgramKeyError):
        resolve_api_key(SecretStr("  "))


def test_key_comes_from_the_settings(deepgram_key: str) -> None:
    assert resolve_api_key().get_secret_value() == deepgram_key
    assert resolve_api_key(SecretStr("explicit")).get_secret_value() == "explicit"


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        body = self.rfile.read(length)
        status = 200 if self.headers["Authorization"] == f"Token {KEY}" else 401
        self.send_response(status)
        self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body[::-1] if status == 200 else b'{"err_code": "INVALID_AUTH"}')

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def local_server() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_urllib_transport_returns_error_statuses_as_responses(local_server: str) -> None:
    ok = urllib_transport(
        HttpRequest("POST", local_server, {"Authorization": f"Token {KEY}"}, b"abc", 5.0)
    )
    assert (ok.status, ok.body, ok.header("Retry-After")) == (200, b"cba", "1")
    denied = urllib_transport(HttpRequest("POST", local_server, {}, b"abc", 5.0))
    assert denied.status == 401 and b"INVALID_AUTH" in denied.body
