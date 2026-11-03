"""Flux TTS over REST (`POST /v2/speak`), one request per sentence.

A `SpeakTransport` turns a reply's sentences into audio, one float32 array per sentence in
order, at the rate the query asks for; the REST one here and the WebSocket one in
`speak_ws.py` are interchangeable behind `DeepgramTTS`. REST is stateless (simple retries) but
pays a request per sentence; the WebSocket queues every sentence on one connection.

Audio comes back as raw linear16 (`container=none`); a WAV container is accepted too, in case
the server wraps it anyway, and its own rate is trusted over the requested one.
"""

import json
from collections.abc import Iterator, Sequence
from typing import Protocol

import numpy as np

from codemix.audio.io import pcm16_to_float, resample
from codemix.audio.wav import decode_wav, is_wav
from codemix.components.deepgram.client import DeepgramClient, Params

SPEAK_PATH = "/v2/speak"


def speak_params(
    model: str,
    *,
    sample_rate: int,
    speed: float | None = None,
    expressivity: int = 0,
    mip_opt_out: bool = True,
) -> list[tuple[str, str]]:
    """The query both transports share. Defaults are left out: `speed` is not supported by
    every voice, and `expressivity=0` is the only production-validated value."""
    params = [("model", model), ("encoding", "linear16"), ("sample_rate", str(sample_rate))]
    if speed is not None:
        params.append(("speed", f"{speed:g}"))
    if expressivity:
        params.append(("expressivity", str(expressivity)))
    if mip_opt_out:
        params.append(("mip_opt_out", "true"))
    return params


class SpeakTransport(Protocol):
    def __call__(
        self, sentences: Sequence[str], params: Params, sample_rate: int
    ) -> Iterator[np.ndarray]:
        """Mono float32 at `sample_rate` (the rate in `params`), one array per sentence."""
        ...


def decode_audio(body: bytes, sample_rate: int) -> np.ndarray:
    """Raw linear16 at `sample_rate`, or a WAV body resampled from its own rate to it."""
    if is_wav(body):
        audio, sr = decode_wav(body)
        return resample(audio, sr, sample_rate)
    return pcm16_to_float(body[: len(body) // 2 * 2])


class RestSpeak:
    """`SpeakTransport` over `POST /v2/speak`, a request per sentence (retried by the client)."""

    def __init__(self, client: DeepgramClient) -> None:
        self._client = client

    def __call__(
        self, sentences: Sequence[str], params: Params, sample_rate: int
    ) -> Iterator[np.ndarray]:
        query = [*params, ("container", "none")]
        for sentence in sentences:
            body = json.dumps({"text": sentence}, ensure_ascii=False).encode("utf-8")
            resp = self._client.post(SPEAK_PATH, query, body, "application/json")
            yield decode_audio(resp.body, sample_rate)
