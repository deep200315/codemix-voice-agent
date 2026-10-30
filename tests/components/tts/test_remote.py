import io
import json
import threading
import time
import urllib.request
from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("soundfile")

from codemix.apps.tts_server import make_server
from codemix.audio.io import pcm16_to_float
from codemix.components.factory import build_tts
from codemix.components.stubs.tts import StubTTS
from codemix.components.tts.remote import RemoteTTS, http_stream
from codemix.config.stages import RemoteTTSConfig, StubTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

THREE = "A one. B two three. C four five six."  # 2, 3 and 4 words: 0.6, 0.9 and 1.2 s of stub


class Boom(StubTTS):
    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        raise RuntimeError("model fell over")


class BoomLater(StubTTS):
    """Speaks the first sentence, then fails."""

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        if "two" in text:
            raise RuntimeError("voice gave up")
        return super().speak(text, emotion, lang)


class SlowStub(StubTTS):
    """Takes `delay_s` per sentence and notes when each was done."""

    def __init__(self, cfg: StubTTSConfig, delay_s: float) -> None:
        super().__init__(cfg)
        self.delay_s = delay_s
        self.done_at: list[float] = []

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        time.sleep(self.delay_s)
        self.done_at.append(time.perf_counter())
        return super().speak(text, emotion, lang)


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


def _speak_body(text: str) -> bytes:
    return json.dumps({"text": text, "emotion": "neutral", "lang": "hi-en"}).encode()


def test_remote_tts_speaks_through_the_server(stub_url: str) -> None:
    tts = build_tts(RemoteTTSConfig(base_url=stub_url, sample_rate=16_000))
    assert isinstance(tts, RemoteTTS) and isinstance(tts, TTS)
    audio = tts.speak("Meeru oka date cheppandi", Emotion.EMPATHETIC, Lang.TE_EN)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert audio.size == int(16_000 * 0.3 * 4)  # the stub: 0.3 s per word, 4 words
    with urllib.request.urlopen(f"{stub_url}/healthz") as resp:
        assert json.loads(resp.read()) == {"ok": True, "sample_rate": 16_000, "voice": "StubTTS"}


def test_non_streaming_speak_still_returns_a_wav(stub_url: str) -> None:
    import soundfile as sf

    req = urllib.request.Request(f"{stub_url}/v1/speak", data=_speak_body(THREE))
    with urllib.request.urlopen(req) as resp:
        assert resp.getheader("Content-Type") == "audio/wav"
        body = resp.read()
    audio, sr = sf.read(io.BytesIO(body), dtype="float32")
    assert sr == 16_000 and audio.size == int(16_000 * 0.3 * 9)


def test_stream_endpoint_sends_a_header_line_then_one_chunk_per_sentence(stub_url: str) -> None:
    req = urllib.request.Request(f"{stub_url}/v1/speak?stream=1", data=_speak_body(THREE))
    with urllib.request.urlopen(req) as resp:
        assert resp.getheader("Transfer-Encoding") == "chunked"
        assert resp.getheader("Content-Type") == "application/octet-stream"
        assert json.loads(resp.readline()) == {"sample_rate": 16_000}
        pcm = resp.read()
    assert len(pcm) == 2 * int(16_000 * 0.3 * 9) and np.all(pcm16_to_float(pcm) == 0.0)

    header, *sentences = list(http_stream(f"{stub_url}/v1/speak?stream=1", _speak_body(THREE), 10))
    assert json.loads(header) == {"sample_rate": 16_000}
    assert [len(s) for s in sentences] == [2 * int(16_000 * 0.3 * n) for n in (2, 3, 4)]


def test_speak_stream_yields_each_sentence_before_the_server_has_made_the_last() -> None:
    slow = SlowStub(StubTTSConfig(sample_rate=16_000), delay_s=0.25)
    for url in _serve(slow):
        tts = RemoteTTS(RemoteTTSConfig(base_url=url, sample_rate=16_000))
        arrived_at: list[float] = []
        chunks: list[np.ndarray] = []
        for chunk in tts.speak_stream(THREE, Emotion.NEUTRAL, Lang.HI_EN):
            arrived_at.append(time.perf_counter())
            chunks.append(chunk)
    assert [c.size for c in chunks] == [int(16_000 * 0.3 * n) for n in (2, 3, 4)]
    assert all(c.dtype == np.float32 for c in chunks)
    assert len(slow.done_at) == 3
    assert arrived_at[0] < slow.done_at[1] < arrived_at[2]  # sentence 1 arrived before 2 was made
    assert arrived_at[1] < slow.done_at[2]


def test_each_streamed_sentence_is_resampled_to_the_configured_rate(stub_url: str) -> None:
    pytest.importorskip("soxr")
    tts = RemoteTTS(RemoteTTSConfig(base_url=stub_url, sample_rate=8_000))  # server: 16 kHz
    chunks = list(tts.speak_stream(THREE, Emotion.NEUTRAL, Lang.HI_EN))
    assert [c.size for c in chunks] == [int(8_000 * 0.3 * n) for n in (2, 3, 4)]
    assert tts.speak(THREE, Emotion.NEUTRAL, Lang.HI_EN).size == sum(c.size for c in chunks)


def test_a_voice_failing_on_a_later_sentence_cuts_the_stream_short() -> None:
    for url in _serve(BoomLater(StubTTSConfig(sample_rate=16_000))):
        remote = RemoteTTS(RemoteTTSConfig(base_url=url, sample_rate=16_000))
        chunks = remote.speak_stream(THREE, Emotion.NEUTRAL, Lang.HI_EN)
        assert next(chunks).size == int(16_000 * 0.3 * 2)  # the first sentence got through
        with pytest.raises(RuntimeError, match="closed the stream early"):
            next(chunks)


def test_an_empty_stream_is_an_error() -> None:
    remote = RemoteTTS(RemoteTTSConfig(), stream=lambda url, body, timeout: iter(()))
    with pytest.raises(RuntimeError, match="empty stream"):
        list(remote.speak_stream("hello", Emotion.NEUTRAL, Lang.HI_EN))


def test_bad_requests_and_voice_errors_reach_the_caller(stub_url: str) -> None:
    for path in ("/v1/speak", "/v1/speak?stream=1"):
        req = urllib.request.Request(f"{stub_url}{path}", data=b'{"emotion": "sad"}')
        with pytest.raises(urllib.error.HTTPError) as bad:
            urllib.request.urlopen(req)
        assert bad.value.code == 400
    for url in _serve(Boom(StubTTSConfig())):
        remote = RemoteTTS(RemoteTTSConfig(base_url=url))
        with pytest.raises(RuntimeError, match=r"TTS server 500: .*model fell over"):
            remote.speak("hello", Emotion.NEUTRAL, Lang.HI_EN)
