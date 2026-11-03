"""The Deepgram HTTP client both cloud stages share: auth, timeouts, retries, readable errors.

- The key goes in the `Authorization: Token ...` header and nowhere else; error text is scrubbed
  of it anyway, in case a proxy or the server ever echoes a header back.
- 429 and 5xx responses and network failures are retried with exponential backoff (a
  `Retry-After` header wins, capped), since a rate limit or a blip should cost a turn some
  latency, not the call. Other 4xx are the request's fault and fail at once.
- The failure names Deepgram's own error code and message (`err_code` / `err_msg`), which say
  what was wrong (an unknown voice, a bad parameter) far better than a status code.
- `transport` sends one request; the default uses urllib. Tests pass a fake, so they need
  no network.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.client import HTTPException

from pydantic import SecretStr

from codemix.config.settings import get_settings

KEY_ENV_VARS = ("CODEMIX_DEEPGRAM_API_KEY", "DEEPGRAM_API_KEY")
DEFAULT_BASE_URL = "https://api.deepgram.com"
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 10.0
_DETAIL_CHARS = 300

Params = Sequence[tuple[str, str]]
"""Query parameters in order; a key may repeat (`keyterm`, `language_hint`)."""


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: Mapping[str, str]
    body: bytes
    timeout_s: float


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)  # lower-case names

    def header(self, name: str) -> str | None:
        return self.headers.get(name.lower())


Transport = Callable[[HttpRequest], HttpResponse]
"""Sends one request and returns the response whatever its status; raises OSError when the
request never got a response (connection refused, DNS, timeout)."""


class MissingDeepgramKeyError(RuntimeError):
    """No Deepgram API key in the environment or `.env`."""


class DeepgramError(RuntimeError):
    """Deepgram refused or failed a request; `status` is None for a network failure."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


def resolve_api_key(key: SecretStr | None = None) -> SecretStr:
    """`key`, else the settings' `deepgram_api_key`; a clear error naming the variables if none."""
    key = key if key is not None else get_settings().deepgram_api_key
    if key is None or not key.get_secret_value().strip():
        names = " or ".join(KEY_ENV_VARS)
        raise MissingDeepgramKeyError(
            f"no Deepgram API key: set {names} in the environment or in the repo's .env"
        )
    return key


def urllib_transport(req: HttpRequest) -> HttpResponse:
    """One request with urllib; an HTTP error status comes back as a response, not raised."""
    request = urllib.request.Request(
        req.url, data=req.body, headers=dict(req.headers), method=req.method
    )
    try:
        with urllib.request.urlopen(request, timeout=req.timeout_s) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return HttpResponse(resp.status, resp.read(), headers)
    except urllib.error.HTTPError as e:
        headers = {k.lower(): v for k, v in (e.headers or {}).items()}
        return HttpResponse(e.code, e.read(), headers)
    except HTTPException as e:  # a malformed or truncated response: retry it like a dropped one
        raise ConnectionError(f"bad HTTP response: {e}") from e


def query_string(params: Params) -> str:
    """`a=1&b=x%20y`: spaces as %20, which Deepgram documents for multi-word keyterms."""
    return urllib.parse.urlencode(list(params), quote_via=urllib.parse.quote)


def error_detail(body: bytes) -> tuple[str | None, str]:
    """(code, message) from a Deepgram error body; the raw text, shortened, if it isn't JSON."""
    text = body.decode("utf-8", "replace").strip()
    try:
        payload = json.loads(text)
    except ValueError:
        return None, text[:_DETAIL_CHARS]
    if not isinstance(payload, dict):
        return None, text[:_DETAIL_CHARS]
    code = payload.get("err_code") or payload.get("code") or payload.get("category")
    message = (
        payload.get("err_msg")
        or payload.get("description")
        or payload.get("message")
        or payload.get("reason")
        or text
    )
    request_id = payload.get("request_id")
    detail = str(message)[:_DETAIL_CHARS]
    if request_id:
        detail += f" (request_id {request_id})"
    return (str(code) if code else None), detail


class DeepgramClient:
    """Authenticated requests to one Deepgram host (`base_url`, e.g. the India region's)."""

    def __init__(
        self,
        api_key: SecretStr,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._transport = transport or urllib_transport
        self._sleep = sleep

    def __repr__(self) -> str:  # the key stays out of reprs and tracebacks
        return f"DeepgramClient(base_url={self.base_url!r})"

    def url(self, path: str, params: Params = ()) -> str:
        qs = query_string(params)
        return f"{self.base_url}{path}" + (f"?{qs}" if qs else "")

    def ws_url(self, path: str, params: Params = ()) -> str:
        """The same endpoint over WebSocket: https -> wss, http -> ws."""
        url = self.url(path, params)
        if url.startswith("https://"):
            return "wss://" + url.removeprefix("https://")
        return "ws://" + url.removeprefix("http://")

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Token {self._key.get_secret_value()}"}

    def scrub(self, text: str) -> str:
        """`text` with the key masked, for anything that ends up in an error or a log."""
        secret = self._key.get_secret_value()
        return text.replace(secret, "***") if secret else text

    def post(self, path: str, params: Params, body: bytes, content_type: str) -> HttpResponse:
        """POST with retries; the 2xx response, or DeepgramError naming what went wrong."""
        url = self.url(path, params)
        headers = {**self.auth_headers(), "Content-Type": content_type}
        req = HttpRequest("POST", url, headers, body, self.timeout_s)
        where = f"POST {self.base_url}{path}"
        for attempt in range(self.max_retries + 1):
            last = attempt == self.max_retries
            try:
                resp = self._transport(req)
            except OSError as e:
                if last:
                    reason = self.scrub(f"{type(e).__name__}: {e}")
                    raise DeepgramError(
                        f"Deepgram {where} failed after {attempt + 1} attempts: {reason}"
                    ) from None
                self._sleep(self.backoff_s * 2**attempt)
                continue
            if 200 <= resp.status < 300:
                return resp
            code, detail = error_detail(resp.body)
            if resp.status not in RETRY_STATUSES or last:
                tag = f" {code}" if code else ""
                raise DeepgramError(
                    self.scrub(f"Deepgram {where} -> HTTP {resp.status}{tag}: {detail}"),
                    status=resp.status,
                    code=code,
                )
            self._sleep(self._retry_delay(resp, attempt))
        raise AssertionError("unreachable")  # pragma: no cover

    def _retry_delay(self, resp: HttpResponse, attempt: int) -> float:
        retry_after = resp.header("retry-after")
        if retry_after is not None:
            try:
                return min(MAX_RETRY_AFTER_S, max(0.0, float(retry_after)))
            except ValueError:
                pass  # an HTTP date: fall back to backoff
        return float(self.backoff_s * 2**attempt)
