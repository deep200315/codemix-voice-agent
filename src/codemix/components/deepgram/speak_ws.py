"""Flux TTS over the streaming WebSocket (`wss://.../v2/speak`): every sentence on one connection.

Each sentence is sent as its own turn (`Speak` then `Flush`) as soon as the connection opens,
so the server queues them and synthesizes the second while the first is still being received:
no request setup per sentence, which is what lowers time to first audio against REST. Audio
arrives as raw linear16 binary frames between a turn's `SpeechStarted` and its
`SpeechMetadata`, so a sentence is complete at its `SpeechMetadata` and is yielded then (the TTS
protocol streams whole sentences). An `Error` message is fatal and raised; `Warning`s are logged.

Needs the `[cloud]` extra (`websockets`); it is imported only when a connection is opened, so
the package imports without it. Connections are not retried: a failed one fails the turn.
"""

import contextlib
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np

from codemix.audio.io import pcm16_to_float
from codemix.components.deepgram.client import DeepgramClient, DeepgramError, Params
from codemix.components.deepgram.speak import SPEAK_PATH

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection

log = logging.getLogger(__name__)


class WsConnection(Protocol):
    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...

    def close(self) -> None: ...


WsConnect = Callable[[str, Mapping[str, str], float], WsConnection]
"""(url, headers, open timeout) -> an open connection."""


class _Connection:
    """A `websockets` sync connection whose close by the server reads as ConnectionError."""

    def __init__(self, conn: "ClientConnection") -> None:
        self._conn = conn

    def send(self, message: str) -> None:
        from websockets.exceptions import ConnectionClosed

        try:
            self._conn.send(message)
        except ConnectionClosed as e:
            raise ConnectionError(f"closed by the server: {e}") from None

    def recv(self, timeout: float | None = None) -> str | bytes:
        from websockets.exceptions import ConnectionClosed

        try:
            return self._conn.recv(timeout=timeout)
        except ConnectionClosed as e:
            raise ConnectionError(f"closed by the server: {e}") from None

    def close(self) -> None:
        self._conn.close()


def websockets_connect(url: str, headers: Mapping[str, str], timeout: float) -> WsConnection:
    """Open a connection with the `websockets` sync client ([cloud] extra)."""
    try:
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect
    except ImportError as e:
        raise RuntimeError(
            "the Deepgram websocket transport needs the [cloud] extra: "
            "pip install -e '.[cloud]' (or set tts.transport: rest)"
        ) from e
    try:
        conn = connect(url, additional_headers=dict(headers), open_timeout=timeout, max_size=None)
    except InvalidStatus as e:  # the handshake was refused: Deepgram says why in the body
        status = e.response.status_code
        detail = e.response.body.decode("utf-8", "replace")[:300] if e.response.body else ""
        raise DeepgramError(
            f"Deepgram {SPEAK_PATH} websocket refused: HTTP {status} {detail}", status=status
        ) from None
    return _Connection(conn)


class WebSocketSpeak:
    """`SpeakTransport` over one Flux TTS WebSocket per reply, a turn per sentence."""

    def __init__(self, client: DeepgramClient, connect: WsConnect = websockets_connect) -> None:
        self._client = client
        self._connect = connect

    def __call__(
        self, sentences: Sequence[str], params: Params, sample_rate: int
    ) -> Iterator[np.ndarray]:
        if not sentences:
            return
        timeout = self._client.timeout_s
        url = self._client.ws_url(SPEAK_PATH, params)
        try:
            conn = self._connect(url, self._client.auth_headers(), timeout)
        except OSError as e:
            reason = self._client.scrub(f"{type(e).__name__}: {e}")
            raise DeepgramError(f"Deepgram {SPEAK_PATH} websocket failed: {reason}") from None
        try:
            try:
                for sentence in sentences:
                    conn.send(json.dumps({"type": "Speak", "text": sentence}, ensure_ascii=False))
                    conn.send(json.dumps({"type": "Flush"}))
            except OSError as e:
                reason = self._client.scrub(str(e))
                raise DeepgramError(f"Deepgram {SPEAK_PATH} websocket: {reason}") from None
            yield from self._receive(conn, len(sentences), timeout)
            with contextlib.suppress(OSError):  # all audio is in; a server close is fine now
                conn.send(json.dumps({"type": "Close"}))
        finally:
            conn.close()

    def _receive(self, conn: WsConnection, n: int, timeout: float) -> Iterator[np.ndarray]:
        frames = bytearray()
        done = 0
        while done < n:
            try:
                message = conn.recv(timeout=timeout)
            except TimeoutError:
                raise DeepgramError(
                    f"Deepgram {SPEAK_PATH} websocket: nothing for {timeout:g} s "
                    f"(sentence {done + 1} of {n})"
                ) from None
            except OSError as e:
                reason = self._client.scrub(str(e))
                raise DeepgramError(f"Deepgram {SPEAK_PATH} websocket: {reason}") from None
            if isinstance(message, bytes):
                frames += message
                continue
            event = json.loads(message)
            kind = event.get("type")
            if kind == "SpeechMetadata":
                yield pcm16_to_float(bytes(frames[: len(frames) // 2 * 2]))
                frames.clear()
                done += 1
            elif kind == "Error":
                code = str(event.get("code") or "")
                detail = self._client.scrub(str(event.get("description") or event))
                raise DeepgramError(
                    f"Deepgram {SPEAK_PATH} websocket error {code}: {detail}", code=code or None
                )
            elif kind == "Warning":
                log.warning(
                    "Deepgram TTS warning %s: %s", event.get("code"), event.get("description")
                )
