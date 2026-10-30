from typing import Any

import numpy as np
import pytest

from codemix.components.stubs.tts import StubTTS
from codemix.components.tts.parler import ParlerTTS
from codemix.components.tts.say import SayTTS
from codemix.components.tts.streaming import stream_sentences, stream_speech
from codemix.config.stages import ParlerTTSConfig, SayTTSConfig, StubTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

REPLY = "Ji, main samajh sakti hoon. Aap kab tak pay kar payenge? Theek hai!"  # 5, 6, 2 words


class SpeakOnly:
    """A voice from before `speak_stream` (a plugin, a test double)."""

    sample_rate = 8_000

    def __init__(self) -> None:
        self.calls: list[str] = []

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        self.calls.append(text)
        return np.ones(80, dtype=np.float32)


def test_stub_streams_one_chunk_per_sentence_in_order() -> None:
    tts = StubTTS(StubTTSConfig(sample_rate=1_000))
    assert isinstance(tts, TTS)
    chunks = list(tts.speak_stream(REPLY, Emotion.NEUTRAL, Lang.HI_EN))
    assert [c.size for c in chunks] == [1_500, 1_800, 600]  # 0.3 s per word
    assert all(c.dtype == np.float32 for c in chunks)
    whole = tts.speak(REPLY, Emotion.NEUTRAL, Lang.HI_EN)
    assert np.array_equal(np.concatenate(chunks), whole)


def test_stream_sentences_is_lazy_and_caps_run_on_sentences() -> None:
    voice = SpeakOnly()
    chunks = stream_sentences(voice, REPLY, Emotion.NEUTRAL, Lang.HI_EN)
    assert voice.calls == []  # nothing is synthesized until the first chunk is asked for
    next(chunks)
    assert voice.calls == ["Ji, main samajh sakti hoon."]
    assert len(list(chunks)) == 2
    assert voice.calls[1:] == ["Aap kab tak pay kar payenge?", "Theek hai!"]

    voice = SpeakOnly()
    long = " ".join(["payment"] * 10) + "."  # one 79-character sentence
    assert len(list(stream_sentences(voice, long, Emotion.FIRM, Lang.HI_EN, max_chars=30))) == 4
    assert all(len(piece) <= 30 for piece in voice.calls) and " ".join(voice.calls) == long
    assert list(stream_sentences(voice, "   ", Emotion.FIRM, Lang.HI_EN)) == []


def test_stream_speech_falls_back_to_one_chunk_for_a_speak_only_voice() -> None:
    voice = SpeakOnly()
    chunks = list(stream_speech(voice, REPLY, Emotion.NEUTRAL, Lang.TE_EN))
    assert len(chunks) == 1 and chunks[0].size == 80
    assert voice.calls == [REPLY]  # the whole text, unsplit
    stub = StubTTS(StubTTSConfig(sample_rate=1_000))
    assert [c.size for c in stream_speech(stub, REPLY, Emotion.NEUTRAL, Lang.HI_EN)] == [
        1_500,
        1_800,
        600,
    ]


def test_say_streams_one_render_per_sentence_without_the_pauses(fake_say: Any) -> None:
    pytest.importorskip("soundfile")
    tts = SayTTS(SayTTSConfig(sample_rate=16_000, sentence_silence_ms=300), runner=fake_say)
    chunks = list(tts.speak_stream(REPLY, Emotion.EMPATHETIC, Lang.HI_EN))
    assert [c.size for c in chunks] == [16_000 * 5 // 10, 16_000 * 6 // 10, 16_000 * 2 // 10]
    head = "[[rate 162]] [[pbas 43]] [[volm 0.85]]"
    assert [text for _, text in fake_say.spoken] == [
        f"{head} Ji, main samajh sakti hoon.",
        f"{head} Aap kab tak pay kar payenge?",
        f"{head} Theek hai!",
    ]
    whole = tts.speak(REPLY, Emotion.EMPATHETIC, Lang.HI_EN)
    assert "[[slnc 300]]" in fake_say.spoken[-1][1]  # `speak` keeps the pauses in one render
    assert np.concatenate(chunks).size == whole.size  # the fake renders no actual silence


def test_parler_speak_is_the_streamed_sentences_plus_the_chunk_silence(fake_backend: Any) -> None:
    cfg = ParlerTTSConfig(chunk_silence_ms=50, transliterate=False)
    tts = ParlerTTS(cfg, backend=fake_backend)
    chunks = list(tts.speak_stream(REPLY, Emotion.NEUTRAL, Lang.HI_EN))
    assert [c.size for c in chunks] == [100, 100, 100]
    whole = tts.speak(REPLY, Emotion.NEUTRAL, Lang.HI_EN)
    assert whole.size == 3 * 100 + 2 * 50
    spoken = np.concatenate([whole[0:100], whole[150:250], whole[300:400]])  # minus the gaps
    assert np.array_equal(spoken, np.concatenate(chunks))
    assert np.all(whole[100:150] == 0) and np.all(whole[250:300] == 0)
