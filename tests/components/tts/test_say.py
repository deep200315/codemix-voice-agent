import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.apps.pipeline_cache import PipelineCache
from codemix.components.factory import build_tts
from codemix.components.tts import say_backend
from codemix.components.tts.say import SayTTS
from codemix.components.tts.say_backend import VoiceNotFoundError
from codemix.config.loader import load_pipeline_config
from codemix.config.stages import SayTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

pytest.importorskip("soundfile")

LINE = "Ji, main samajh sakti hoon. Aap kab tak pay kar payenge?"


def test_speaks_float32_mono_at_the_configured_rate(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(sample_rate=16_000), runner=fake_say)
    assert isinstance(tts, TTS) and tts.sample_rate == 16_000
    audio = tts.speak(LINE, Emotion.NEUTRAL, Lang.HI_EN)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert audio.size == 16_000 * 11 // 10  # the fake renders 0.1 s per word


def test_script_sets_prosody_once_and_pauses_between_sentences(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(sentence_silence_ms=300), runner=fake_say)
    assert tts.script("Pehla sentence. Doosra!", Emotion.EMPATHETIC, Lang.HI_EN) == (
        "[[rate 162]] [[pbas 43]] [[volm 0.85]] Pehla sentence. [[slnc 300]] Doosra!"
    )
    no_gap = SayTTS(SayTTSConfig(sentence_silence_ms=0), runner=fake_say)
    assert no_gap.script("Ek. Do.", Emotion.NEUTRAL, Lang.HI_EN) == "[[rate 175]] Ek. Do."


def test_each_language_uses_its_voice(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(), runner=fake_say)
    tts.speak("Namaste.", Emotion.NEUTRAL, Lang.HI_EN)
    tts.speak("Namaskaram.", Emotion.NEUTRAL, Lang.TE_EN)
    assert [voice for voice, _ in fake_say.spoken] == ["Lekha", "Geeta"]


def test_config_voice_overrides_the_table_and_drops_ignored_commands(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(voices={Lang.HI_EN: "Aman"}), runner=fake_say)
    tts.speak("Namaste.", Emotion.EMPATHETIC, Lang.HI_EN)
    assert fake_say.spoken == [("Aman", "[[rate 162]] [[pbas 43]] Namaste.")]  # no volm


def test_rate_scale_applies_to_every_style(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(rate_scale=0.8), runner=fake_say)
    assert tts.script("Namaste.", Emotion.NEUTRAL, Lang.TE_EN) == "[[rate 140]] Namaste."


def test_transliteration_is_opt_in(fake_say: Any) -> None:
    plain = SayTTS(SayTTSConfig(), runner=fake_say).script(LINE, Emotion.NEUTRAL, Lang.HI_EN)
    native = SayTTS(SayTTSConfig(transliterate=True), runner=fake_say).script(
        LINE, Emotion.NEUTRAL, Lang.HI_EN
    )
    assert plain.endswith("Aap kab tak pay kar payenge?")
    assert native.endswith("आप कब तक pay कर payenge?")


def test_blank_text_is_silent_without_rendering(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(), runner=fake_say)
    audio = tts.speak("  ", Emotion.NEUTRAL, Lang.HI_EN)
    assert audio.size == 0 and audio.dtype == np.float32
    assert list(tts.speak_stream("  ", Emotion.NEUTRAL, Lang.HI_EN)) == []
    assert fake_say.spoken == []


def test_speak_stream_renders_one_say_call_per_sentence(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(sample_rate=16_000), runner=fake_say)
    chunks = tts.speak_stream(LINE, Emotion.NEUTRAL, Lang.TE_EN)
    first = next(chunks)
    assert fake_say.spoken == [("Geeta", "[[rate 175]] Ji, main samajh sakti hoon.")]
    assert first.size == 16_000 * 5 // 10  # the fake renders 0.1 s per word
    assert [c.size for c in chunks] == [16_000 * 6 // 10]
    assert fake_say.spoken[-1] == ("Geeta", "[[rate 175]] Aap kab tak pay kar payenge?")


def test_reply_text_cannot_inject_embedded_commands(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(), runner=fake_say)
    script = tts.script("[[volm 0.1]] Namaste [[[rate 400]]]", Emotion.NEUTRAL, Lang.HI_EN)
    assert script == "[[rate 175]] [volm 0.1] Namaste [rate 400]"


def test_missing_voice_fails_when_built(fake_say_cls: Any) -> None:
    fake = fake_say_cls(listing="Lekha               hi_IN    # Namaste\n")
    with pytest.raises(VoiceNotFoundError, match="'Geeta'"):
        SayTTS(SayTTSConfig(), runner=fake)


def test_a_config_naming_its_voices_does_not_need_the_tamil_one(fake_say_cls: Any) -> None:
    # The hi/te demo configs name Lekha and Geeta; a Mac without Vani must still build them.
    fake = fake_say_cls(listing="Lekha  hi_IN    # Namaste\nGeeta  te_IN    # Namaskaram\n")
    cfg = SayTTSConfig(voices={Lang.HI_EN: "Lekha", Lang.TE_EN: "Geeta"})
    tts = SayTTS(cfg, runner=fake)
    assert tts.voices == {Lang.HI_EN: "Lekha", Lang.TE_EN: "Geeta"}
    with pytest.raises(VoiceNotFoundError, match="ta-en"):
        tts.speak("Vanakkam", Emotion.NEUTRAL, Lang.TA_EN)
    with pytest.raises(VoiceNotFoundError, match="'Vani'"):  # but a named voice must exist
        SayTTS(SayTTSConfig(voices={Lang.TA_EN: "Vani"}), runner=fake)


def test_tamil_uses_vani_with_tamil_script(fake_say: Any) -> None:
    tts = SayTTS(SayTTSConfig(transliterate=True, loanwords=True), runner=fake_say)
    tts.speak("Sari nga, naalaikku payment pannunga.", Emotion.NEUTRAL, Lang.TA_EN)
    voice, script = fake_say.spoken[-1]
    assert voice == "Vani"
    assert "சரி" in script and "நாளைக்கு" in script and "பண்ணுங்க" in script
    assert "பேமெண்ட்" in script


def test_factory_builds_say_and_the_stub_pipeline_speaks_through_it(
    monkeypatch: pytest.MonkeyPatch, fake_say: Any, repo_root: Path
) -> None:
    monkeypatch.setattr(say_backend, "default_runner", lambda: fake_say)
    assert isinstance(build_tts(SayTTSConfig()), SayTTS)
    stub = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    cfg = stub.model_copy(update={"name": "stub_say", "tts": SayTTSConfig(sample_rate=16_000)})
    pipelines = PipelineCache({"stub_say": cfg}, repo_root / "scenarios")  # as serve / demo do
    result = pipelines.run("stub_say", np.zeros(16_000, np.float32), 16_000, session_id="s1")
    assert result.sample_rate == 16_000
    assert result.audio.dtype == np.float32 and result.audio.size > 0
    voice, script = fake_say.spoken[-1]
    assert voice == "Lekha" and script.endswith(result.reply.text.split()[-1])


_HAS_SAY = sys.platform == "darwin" and shutil.which("say") is not None


@pytest.mark.skipif(not _HAS_SAY, reason="needs the macOS `say` command")
def test_real_say_renders_a_hinglish_line() -> None:
    try:
        tts = SayTTS(SayTTSConfig(sample_rate=16_000))
    except VoiceNotFoundError as e:
        pytest.skip(str(e))
    audio = tts.speak(LINE, Emotion.EMPATHETIC, Lang.HI_EN)
    seconds = audio.size / tts.sample_rate
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert 2.0 < seconds < 15.0, seconds
    assert float(np.sqrt(np.mean(audio**2))) > 0.01  # not silent
