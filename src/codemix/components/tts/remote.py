"""A TTS stage served over HTTP (`codemix tts-serve`), spoken one sentence at a time.

For voices whose dependencies clash with the rest of the stack: Indic Parler-TTS pins
transformers 4.46.1, so it runs in .venv-tts behind the server and the pipeline calls it here.
`speak_stream` reads `POST /v1/speak?stream=1` chunk by chunk as the server flushes each
sentence (the wire format is in `apps/tts_server.py`), so the first sentence can play while
the rest is still being synthesized; `speak` is the concatenation.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.client import HTTPException, HTTPResponse

import numpy as np

from codemix.audio.io import pcm16_to_float, resample
from codemix.config.stages import RemoteTTSConfig
from codemix.domain.enums import Emotion, Lang

Stream = Callable[[str, bytes, float], Iterator[bytes]]
"""(url, JSON body, timeout) -> the response body, one transfer chunk (server flush) at a time."""


def _chunks(resp: HTTPResponse) -> Iterator[bytes]:
    """The body one transfer-encoding chunk at a time, each as soon as it has fully arrived.

    `read(n)` gathers bytes across chunks and so would wait for later sentences; `read1`
    stays inside the current chunk, and `chunk_left` says when that chunk is complete.
    """
    if not resp.chunked:  # a plain body is one chunk
        yield resp.read()
        return
    chunk = bytearray()
    while piece := resp.read1():
        chunk += piece
        if resp.chunk_left == 0:
            yield bytes(chunk)
            chunk.clear()


def http_stream(url: str, body: bytes, timeout: float) -> Iterator[bytes]:
    """POST `body` as JSON and yield the chunked response one server flush at a time."""
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        resp: HTTPResponse = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:  # the server puts the reason in the body
        detail = e.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"TTS server {e.code}: {detail}") from e
    with resp:
        try:
            yield from _chunks(resp)
        except HTTPException as e:  # the body ended early: the voice failed on a later sentence
            raise RuntimeError(f"TTS server closed the stream early: {e}") from e


class RemoteTTS:
    def __init__(self, cfg: RemoteTTSConfig, stream: Stream = http_stream) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self._stream = stream

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        """Mono float32 at `self.sample_rate`, one chunk per sentence as the server sends it."""
        body = json.dumps({"text": text, "emotion": emotion.value, "lang": lang.value})
        url = f"{self.cfg.base_url.rstrip('/')}/v1/speak?stream=1"
        chunks = self._stream(url, body.encode(), self.cfg.timeout_s)
        header = next(chunks, None)  # the JSON header line is a chunk of its own
        if header is None:
            raise RuntimeError("TTS server sent an empty stream")
        server_sr = int(json.loads(header)["sample_rate"])
        for pcm in chunks:
            yield resample(pcm16_to_float(pcm), server_sr, self.sample_rate)

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """Mono float32 at `self.sample_rate`: the streamed sentences, back to back."""
        parts = list(self.speak_stream(text, emotion, lang))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
