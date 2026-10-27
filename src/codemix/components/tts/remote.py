"""A TTS stage served over HTTP (`codemix tts-serve`): POST /v1/speak returns a WAV.

For voices whose dependencies clash with the rest of the stack: Indic Parler-TTS pins
transformers 4.46.1, so it runs in .venv-tts behind the server and the pipeline calls it here.
"""

import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable

import numpy as np

from codemix.audio.io import resample
from codemix.config.stages import RemoteTTSConfig
from codemix.domain.enums import Emotion, Lang

Post = Callable[[str, bytes, float], bytes]  # (url, JSON body, timeout) -> response body


def http_post(url: str, body: bytes, timeout: float) -> bytes:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data: bytes = resp.read()
            return data
    except urllib.error.HTTPError as e:  # the server puts the reason in the body
        detail = e.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"TTS server {e.code}: {detail}") from e


class RemoteTTS:
    def __init__(self, cfg: RemoteTTSConfig, post: Post = http_post) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self._post = post

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """Mono float32 at `self.sample_rate`."""
        import soundfile as sf

        body = json.dumps({"text": text, "emotion": emotion.value, "lang": lang.value})
        wav = self._post(
            f"{self.cfg.base_url.rstrip('/')}/v1/speak", body.encode(), self.cfg.timeout_s
        )
        audio, sr = sf.read(io.BytesIO(wav), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return resample(audio, int(sr), self.sample_rate)
