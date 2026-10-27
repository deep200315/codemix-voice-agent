import json
import threading
import urllib.request
from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("soundfile")

from codemix.apps.tts_server import make_server
from codemix.components.factory import build_tts
from codemix.components.stubs.tts import StubTTS
from codemix.components.tts.remote import RemoteTTS
from codemix.config.stages import RemoteTTSConfig, StubTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS


class Boom(StubTTS):
    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        raise RuntimeError("model fell over")


def _serve(tts: TTS) -> Iterator[str]:
    server = make_server(tts, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def stub_url() -> Iterator[str]:
    yield from _serve(StubTTS(StubTTSConfig(sample_rate=16_000)))


def test_remote_tts_speaks_through_the_server(stub_url: str) -> None:
    tts = build_tts(RemoteTTSConfig(base_url=stub_url, sample_rate=16_000))
    assert isinstance(tts, RemoteTTS) and isinstance(tts, TTS)
    audio = tts.speak("Meeru oka date cheppandi", Emotion.EMPATHETIC, Lang.TE_EN)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert audio.size == int(16_000 * 0.3 * 4)  # the stub: 0.3 s per word, 4 words
    with urllib.request.urlopen(f"{stub_url}/healthz") as resp:
        assert json.loads(resp.read()) == {"ok": True, "sample_rate": 16_000, "voice": "StubTTS"}


def test_bad_requests_and_voice_errors_reach_the_caller(stub_url: str) -> None:
    req = urllib.request.Request(f"{stub_url}/v1/speak", data=b'{"emotion": "sad"}')
    with pytest.raises(urllib.error.HTTPError) as bad:
        urllib.request.urlopen(req)
    assert bad.value.code == 400
    for url in _serve(Boom(StubTTSConfig())):
        remote = RemoteTTS(RemoteTTSConfig(base_url=url))
        with pytest.raises(RuntimeError, match=r"TTS server 500: .*model fell over"):
            remote.speak("hello", Emotion.NEUTRAL, Lang.HI_EN)
