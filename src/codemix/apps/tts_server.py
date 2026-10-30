"""`codemix tts-serve`: one TTS stage behind a tiny HTTP API (stdlib only).

    POST /v1/speak           {"text": "...", "emotion": "empathetic", "lang": "te-en"}  -> audio/wav
    POST /v1/speak?stream=1  same body -> chunked application/octet-stream: a JSON header line
                             {"sample_rate": N}, then raw PCM16 for sentence 1, 2, ..., one
                             transfer chunk per sentence, each flushed as it is synthesized
    GET  /healthz            -> {"ok": true, "sample_rate": 44100, "voice": "ParlerTTS"}

Synthesis is serialized (Parler and `say` are not thread-safe), one sentence at a time, so
two streams interleave instead of one waiting for the whole of the other. Bind to localhost
and reach it from another machine through an SSH tunnel, as with the other servers here.
"""

import io
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
from pydantic import ValidationError

from codemix.audio.io import float_to_pcm16
from codemix.components.tts.streaming import stream_speech
from codemix.domain.base import DomainModel
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

MAX_TEXT_CHARS = 2_000


class SpeakRequest(DomainModel):
    text: str
    emotion: Emotion = Emotion.NEUTRAL
    lang: Lang = Lang.HI_EN


def _serialized(chunks: Iterator[np.ndarray], lock: threading.Lock) -> Iterator[np.ndarray]:
    """Advance `chunks` (that is, synthesize) under `lock`, released while each chunk is sent."""
    while True:
        with lock:
            chunk = next(chunks, None)
        if chunk is None:
            return
        yield chunk


def make_server(tts: TTS, host: str = "127.0.0.1", port: int = 8790) -> ThreadingHTTPServer:
    lock = threading.Lock()
    voice = type(tts).__name__

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # chunked transfer encoding needs it

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _chunk(self, data: bytes) -> None:
            """One transfer-encoding chunk, written (the socket is unbuffered) in one call."""
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

        def do_GET(self) -> None:
            if self.path != "/healthz":
                return self._json(404, {"error": "not found"})
            self._json(200, {"ok": True, "sample_rate": tts.sample_rate, "voice": voice})

        def do_POST(self) -> None:
            url = urlsplit(self.path)
            if url.path != "/v1/speak":
                return self._json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            try:
                req = SpeakRequest.model_validate_json(self.rfile.read(length))
            except ValidationError as e:
                return self._json(400, {"error": str(e)})
            if len(req.text) > MAX_TEXT_CHARS:
                return self._json(400, {"error": f"text over {MAX_TEXT_CHARS} characters"})
            if parse_qs(url.query).get("stream") == ["1"]:
                return self._stream(req)
            try:
                with lock:
                    audio = tts.speak(req.text, req.emotion, req.lang)
            except Exception as e:  # reported to the caller, the server keeps running
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(200, _wav(audio, tts.sample_rate), "audio/wav")

        def _stream(self, req: SpeakRequest) -> None:
            """The header once the first sentence exists (a failing voice is still a 500),
            then one chunk per sentence. A voice that fails on a later sentence raises out of
            here: the server logs it and drops the connection, so the client, missing the
            terminating chunk, reports the stream as cut short."""
            sentences = _serialized(stream_speech(tts, req.text, req.emotion, req.lang), lock)
            try:
                first = next(sentences, None)
            except Exception as e:
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(json.dumps({"sample_rate": tts.sample_rate}).encode() + b"\n")
            if first is not None:
                for chunk in chain([first], sentences):
                    self._chunk(float_to_pcm16(chunk))
            self.wfile.write(b"0\r\n\r\n")

        def log_message(self, format: str, *args: Any) -> None:  # quiet: the client logs turns
            pass

    return ThreadingHTTPServer((host, port), Handler)


def _wav(audio: Any, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
