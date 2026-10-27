"""`codemix tts-serve`: one TTS stage behind a tiny HTTP API (stdlib only).

    POST /v1/speak  {"text": "...", "emotion": "empathetic", "lang": "te-en"}  -> audio/wav
    GET  /healthz   -> {"ok": true, "sample_rate": 44100, "voice": "parler"}

Calls are serialized (Parler and `say` are not thread-safe). Bind to localhost and reach it
from another machine through an SSH tunnel, as with the other servers here.
"""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pydantic import ValidationError

from codemix.domain.base import DomainModel
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

MAX_TEXT_CHARS = 2_000


class SpeakRequest(DomainModel):
    text: str
    emotion: Emotion = Emotion.NEUTRAL
    lang: Lang = Lang.HI_EN


def make_server(tts: TTS, host: str = "127.0.0.1", port: int = 8790) -> ThreadingHTTPServer:
    lock = threading.Lock()
    voice = type(tts).__name__

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path != "/healthz":
                return self._json(404, {"error": "not found"})
            self._json(200, {"ok": True, "sample_rate": tts.sample_rate, "voice": voice})

        def do_POST(self) -> None:
            if self.path != "/v1/speak":
                return self._json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            try:
                req = SpeakRequest.model_validate_json(self.rfile.read(length))
            except ValidationError as e:
                return self._json(400, {"error": str(e)})
            if len(req.text) > MAX_TEXT_CHARS:
                return self._json(400, {"error": f"text over {MAX_TEXT_CHARS} characters"})
            try:
                with lock:
                    audio = tts.speak(req.text, req.emotion, req.lang)
            except Exception as e:  # reported to the caller, the server keeps running
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(200, _wav(audio, tts.sample_rate), "audio/wav")

        def log_message(self, format: str, *args: Any) -> None:  # quiet: the client logs turns
            pass

    return ThreadingHTTPServer((host, port), Handler)


def _wav(audio: Any, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
