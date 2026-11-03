import json
import urllib.parse
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from pydantic import SecretStr

from codemix.audio.io import float_to_pcm16
from codemix.audio.wav import encode_wav
from codemix.components.deepgram.client import DeepgramClient, DeepgramError, HttpRequest
from codemix.components.deepgram.client import HttpResponse as Resp
from codemix.components.deepgram.speak import decode_audio, speak_params
from codemix.components.deepgram.speak_ws import WebSocketSpeak
from codemix.components.factory import build_tts
from codemix.components.tts.deepgram import DeepgramTTS, render_rate
from codemix.components.tts.frontend import spoken_form
from codemix.config.stages import DeepgramTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS
from codemix.text.romanize import romanize

KEY = SecretStr("dg-tts-key")
TE = "మీ next EMI due date పదిహేనో తేదీ. Thank you అండి! Payment link పంపిస్తాను?"
AS_WRITTEN = {"transliterate": False, "loanwords": False, "spell_remaining": False}


def _pcm_for(req: HttpRequest) -> Resp:
    """Audio whose length encodes the sentence: 10 samples per character, at the asked rate."""
    text = json.loads(req.body)["text"]
    return Resp(200, float_to_pcm16(np.full(10 * len(text), 0.25, dtype=np.float32)))


def _query(req: HttpRequest) -> dict[str, str]:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(req.url).query))


def _tts(fake: Any, **cfg: Any) -> DeepgramTTS:
    return DeepgramTTS(DeepgramTTSConfig(**cfg), api_key=KEY, transport=fake)


def test_rest_speaks_one_request_and_one_chunk_per_sentence(fake_deepgram: Any) -> None:
    fake = fake_deepgram(_pcm_for, _pcm_for, _pcm_for)
    tts = _tts(fake, **AS_WRITTEN)
    chunks = list(tts.speak_stream(TE, Emotion.NEUTRAL, Lang.TE_EN))
    sent = [json.loads(r.body)["text"] for r in fake.requests]
    assert sent == ["మీ next EMI due date పదిహేనో తేదీ.", "Thank you అండి!", "Payment link పంపిస్తాను?"]
    assert [c.size for c in chunks] == [10 * len(s) for s in sent]
    assert all(c.dtype == np.float32 for c in chunks)
    assert np.allclose(chunks[0], 0.25, atol=1e-4)
    for req in fake.requests:
        assert urllib.parse.urlsplit(req.url).path == "/v2/speak"
        assert req.headers == {
            "Authorization": "Token dg-tts-key",
            "Content-Type": "application/json",
        }
        assert "dg-tts-key" not in req.url
    assert _query(fake.requests[0]) == {
        "model": "flux-sravani-te",
        "encoding": "linear16",
        "sample_rate": "24000",
        "mip_opt_out": "true",
        "container": "none",
    }


def test_speak_is_the_stream_back_to_back(fake_deepgram: Any) -> None:
    fake = fake_deepgram(_pcm_for, _pcm_for)
    audio = _tts(fake, **AS_WRITTEN).speak(
        "Namaste ji. Aapki EMI pending hai.", Emotion.FIRM, Lang.HI_EN
    )
    assert audio.size == 10 * (len("Namaste ji.") + len("Aapki EMI pending hai."))
    assert {_query(r)["model"] for r in fake.requests} == {"flux-anjali-hi"}
    assert "expressivity" not in _query(fake.requests[0])  # firm is the tuned default


def test_blank_text_sends_nothing(fake_deepgram: Any) -> None:
    fake = fake_deepgram()
    tts = _tts(fake, **AS_WRITTEN)
    assert list(tts.speak_stream("   ", Emotion.NEUTRAL, Lang.TE_EN)) == []
    assert tts.speak("", Emotion.NEUTRAL, Lang.TE_EN).size == 0
    assert fake.requests == []


@pytest.mark.parametrize(
    ("emotion", "expected"),
    [(Emotion.NEUTRAL, None), (Emotion.EMPATHETIC, "-1"), (Emotion.CHEERFUL, "1")],
)
def test_emotion_sets_expressivity(
    fake_deepgram: Any, emotion: Emotion, expected: str | None
) -> None:
    fake = fake_deepgram(_pcm_for)
    _tts(fake, speed=1.1, **AS_WRITTEN).speak("Theek hai.", emotion, Lang.HI_EN)
    query = _query(fake.requests[0])
    assert query.get("expressivity") == expected
    assert query["speed"] == "1.1"


def test_native_script_front_end_is_the_shared_one(fake_deepgram: Any) -> None:
    text = "Meeru payment cheyandi."
    fake = fake_deepgram(_pcm_for)
    _tts(fake).speak(text, Emotion.NEUTRAL, Lang.TE_EN)
    expected = spoken_form(
        text, Lang.TE_EN, transliterate=True, loanwords=True, spell_remaining=True
    )
    assert json.loads(fake.requests[0].body)["text"] == expected
    assert expected != text  # the front end did rewrite it


def test_romanize_sends_latin(fake_deepgram: Any) -> None:
    fake = fake_deepgram(_pcm_for)
    tts = _tts(fake, romanize=True, transliterate=False, loanwords=False)
    tts.speak("మీరు UPI ద్వారా payment చేయవచ్చు.", Emotion.NEUTRAL, Lang.TE_EN)
    body = json.loads(fake.requests[0].body)["text"]
    assert body == romanize("మీరు UPI ద్వారా payment చేయవచ్చు.")
    assert body.isascii()


def test_other_rates_are_rendered_at_the_nearest_and_resampled(fake_deepgram: Any) -> None:
    assert [render_rate(r) for r in (24_000, 22_050, 44_100, 96_000, 11_025)] == [
        24_000, 24_000, 44_100, 48_000, 16_000,
    ]  # fmt: skip
    fake = fake_deepgram(_pcm_for)
    tts = _tts(fake, sample_rate=22_050, **AS_WRITTEN)
    assert tts.sample_rate == 22_050
    [chunk] = list(tts.speak_stream("x" * 240, Emotion.NEUTRAL, Lang.HI_EN))
    assert _query(fake.requests[0])["sample_rate"] == "24000"
    assert chunk.size == pytest.approx(2400 * 22_050 / 24_000, abs=2)


def test_a_wav_container_is_decoded_at_its_own_rate() -> None:
    wav = encode_wav(np.full(1600, 0.5, dtype=np.float32), 16_000)
    audio = decode_audio(wav, 24_000)
    assert audio.size == pytest.approx(2400, abs=2)
    raw = decode_audio(float_to_pcm16(np.full(5, 0.5, dtype=np.float32)) + b"\x00", 24_000)
    assert raw.size == 5  # a stray odd byte is dropped


def test_a_language_without_a_voice_is_a_clear_error(fake_deepgram: Any) -> None:
    tts = _tts(fake_deepgram(), voices={Lang.HI_EN: "flux-ritu-hi"})
    with pytest.raises(ValueError, match="no Deepgram voice for te-en"):
        list(tts.speak_stream("Namaskaram.", Emotion.NEUTRAL, Lang.TE_EN))


def test_api_errors_surface(fake_deepgram: Any) -> None:
    body = b'{"err_code": "SPEED_NOT_SUPPORTED", "err_msg": "speed is not supported for te"}'
    tts = _tts(fake_deepgram(Resp(400, body)), speed=1.2, **AS_WRITTEN)
    with pytest.raises(DeepgramError, match="SPEED_NOT_SUPPORTED"):
        tts.speak("Namaskaram.", Emotion.NEUTRAL, Lang.TE_EN)


def test_speak_params_leave_defaults_out() -> None:
    assert speak_params("flux-ravi-te", sample_rate=16_000, mip_opt_out=False) == [
        ("model", "flux-ravi-te"),
        ("encoding", "linear16"),
        ("sample_rate", "16000"),
    ]


# --- WebSocket transport -------------------------------------------------------------------


class FakeSocket:
    """Plays Flux TTS's side: per flushed turn, SpeechStarted, two audio frames, Flushed,
    SpeechMetadata; `script` replaces that with fixed messages."""

    def __init__(self, script: list[str | bytes | BaseException] | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.inbox: list[str | bytes | BaseException] = list(script or [])
        self.scripted = script is not None
        self.closed = False
        self.timeouts: list[float | None] = []

    def send(self, message: str) -> None:
        msg = json.loads(message)
        self.sent.append(msg)
        if self.scripted or msg["type"] != "Flush":
            return
        text = next(m["text"] for m in reversed(self.sent) if m["type"] == "Speak")
        frame = float_to_pcm16(np.full(5 * len(text), 0.5, dtype=np.float32))
        half = len(frame) // 2 // 2 * 2
        self.inbox += [
            json.dumps({"type": "SpeechStarted", "speech_id": "dg_sp_1"}),
            frame[:half],
            json.dumps({"type": "Warning", "code": "X", "description": "just so you know"}),
            frame[half:],
            json.dumps({"type": "Flushed", "speech_id": "dg_sp_1"}),
            json.dumps({"type": "SpeechMetadata", "speech_id": "dg_sp_1"}),
        ]

    def recv(self, timeout: float | None = None) -> str | bytes:
        self.timeouts.append(timeout)
        if not self.inbox:
            raise TimeoutError
        item = self.inbox.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


class Connector:
    def __init__(self, socket: FakeSocket) -> None:
        self.socket = socket
        self.calls: list[tuple[str, dict[str, str], float]] = []

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> FakeSocket:
        self.calls.append((url, dict(headers), timeout))
        return self.socket


def _ws_tts(socket: FakeSocket, **cfg: Any) -> tuple[DeepgramTTS, Connector]:
    connect = Connector(socket)
    tts = DeepgramTTS(
        DeepgramTTSConfig(transport="websocket", timeout_s=3.0, **AS_WRITTEN, **cfg),
        api_key=KEY,
        ws_connect=connect,
    )
    return tts, connect


def test_websocket_queues_every_sentence_and_yields_each_at_its_metadata() -> None:
    socket = FakeSocket()
    tts, connect = _ws_tts(socket, base_url="https://api.in.deepgram.com")
    chunks = list(tts.speak_stream(TE, Emotion.EMPATHETIC, Lang.TE_EN))
    [(url, headers, timeout)] = connect.calls
    assert url.startswith("wss://api.in.deepgram.com/v2/speak?model=flux-sravani-te&")
    assert "expressivity=-1" in url and "container" not in url and "dg-tts-key" not in url
    assert headers == {"Authorization": "Token dg-tts-key"} and timeout == 3.0
    sentences = ["మీ next EMI due date పదిహేనో తేదీ.", "Thank you అండి!", "Payment link పంపిస్తాను?"]
    assert socket.sent == [
        *(m for s in sentences for m in ({"type": "Speak", "text": s}, {"type": "Flush"})),
        {"type": "Close"},
    ]
    assert [c.size for c in chunks] == [5 * len(s) for s in sentences]
    assert np.allclose(chunks[1], 0.5, atol=1e-4)
    assert socket.closed and set(socket.timeouts) == {3.0}


def test_websocket_error_message_is_raised_and_the_socket_closed() -> None:
    error = json.dumps({"type": "Error", "code": "DATA-0000", "description": "bad command"})
    socket = FakeSocket([json.dumps({"type": "Connected"}), error])
    tts, _ = _ws_tts(socket)
    with pytest.raises(DeepgramError, match="DATA-0000: bad command"):
        tts.speak("Namaskaram.", Emotion.NEUTRAL, Lang.TE_EN)
    assert socket.closed


def test_websocket_silence_times_out() -> None:
    socket = FakeSocket([b"\x00\x00"])
    tts, _ = _ws_tts(socket)
    with pytest.raises(DeepgramError, match=r"nothing for 3 s \(sentence 1 of 1\)"):
        tts.speak("Namaskaram.", Emotion.NEUTRAL, Lang.TE_EN)
    assert socket.closed


def test_websocket_server_close_is_an_error() -> None:
    socket = FakeSocket([ConnectionError("closed by the server: 1011")])
    tts, _ = _ws_tts(socket)
    with pytest.raises(DeepgramError, match="closed by the server"):
        tts.speak("Namaskaram.", Emotion.NEUTRAL, Lang.TE_EN)


def test_websocket_sends_nothing_for_no_sentences() -> None:
    connect = Connector(FakeSocket())
    client = DeepgramClient(KEY)
    assert list(WebSocketSpeak(client, connect)([], [], 24_000)) == []
    assert connect.calls == []


def test_websocket_without_the_extra_explains_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_websockets(name: str, *args: Any, **kw: Any) -> Any:
        if name.startswith("websockets"):
            raise ImportError("No module named 'websockets'")
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_websockets)
    tts = DeepgramTTS(DeepgramTTSConfig(transport="websocket", **AS_WRITTEN), api_key=KEY)
    with pytest.raises(RuntimeError, match=r"\[cloud\] extra"):
        tts.speak("Namaste.", Emotion.NEUTRAL, Lang.HI_EN)


# --- wiring ----------------------------------------------------------------------------------


def test_factory_builds_it_with_the_key_from_the_environment(deepgram_key: str) -> None:
    tts = build_tts(DeepgramTTSConfig())
    assert isinstance(tts, DeepgramTTS) and isinstance(tts, TTS)
    assert tts.sample_rate == 24_000


def test_missing_key_fails_at_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from codemix.components.deepgram import client
    from codemix.config.settings import AppSettings

    monkeypatch.delenv("CODEMIX_DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr(client, "get_settings", lambda: AppSettings(_env_file=None))
    with pytest.raises(client.MissingDeepgramKeyError, match="DEEPGRAM_API_KEY"):
        build_tts(DeepgramTTSConfig())
