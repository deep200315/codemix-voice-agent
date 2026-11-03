from types import SimpleNamespace
from typing import Any

import numpy as np

from codemix.components.tts.parler import ParlerTTS
from codemix.components.tts.parler_backend import pick_device
from codemix.components.tts.styles import DEFAULT_STYLES_PATH, load_styles
from codemix.config.stages import ParlerTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS


def test_improved_uses_the_emotion_style(fake_backend: Any) -> None:
    cfg = ParlerTTSConfig(styles_path=DEFAULT_STYLES_PATH, loanwords=False)
    tts = ParlerTTS(cfg, backend=fake_backend)
    assert isinstance(tts, TTS)
    audio = tts.speak("आपकी EMI कल due है।", Emotion.EMPATHETIC, Lang.HI_EN)
    assert audio.dtype == np.float32 and audio.ndim == 1 and audio.size == 100
    assert tts.sample_rate == 1_000
    styles = load_styles()
    assert fake_backend.calls == [
        ("आपकी EMI कल due है।", styles.describe(Emotion.EMPATHETIC, Lang.HI_EN))
    ]


def test_baseline_uses_one_fixed_description(fake_backend: Any) -> None:
    tts = ParlerTTS(ParlerTTSConfig(), backend=fake_backend)
    tts.speak("Namaste.", Emotion.CHEERFUL, Lang.TE_EN)
    tts.speak("Namaste.", Emotion.FIRM, Lang.TE_EN)
    descriptions = {d for _, d in fake_backend.calls}
    assert descriptions == {load_styles().baseline(Lang.TE_EN)}


def test_long_text_is_chunked_and_joined_with_silence(fake_backend: Any) -> None:
    cfg = ParlerTTSConfig(max_chars_per_chunk=20, chunk_silence_ms=50, transliterate=False)
    tts = ParlerTTS(cfg, backend=fake_backend)
    audio = tts.speak("Pehla sentence hai. Doosra sentence hai!", Emotion.NEUTRAL, Lang.HI_EN)
    assert [t for t, _ in fake_backend.calls] == ["Pehla sentence hai.", "Doosra sentence hai!"]
    assert audio.size == 100 + 50 + 100
    assert np.all(audio[100:150] == 0) and np.all(audio[:100] == 1)


def test_speak_stream_yields_each_sentence_as_it_is_synthesized(fake_backend: Any) -> None:
    tts = ParlerTTS(ParlerTTSConfig(transliterate=False), backend=fake_backend)
    text = "Pehla sentence hai. Doosra sentence hai!"
    chunks = tts.speak_stream(text, Emotion.NEUTRAL, Lang.HI_EN)
    first = next(chunks)
    assert [t for t, _ in fake_backend.calls] == ["Pehla sentence hai."]  # the second: not yet
    assert first.dtype == np.float32 and first.size == 100
    assert [c.size for c in chunks] == [100]
    assert [t for t, _ in fake_backend.calls] == ["Pehla sentence hai.", "Doosra sentence hai!"]


def test_blank_text_is_silent_without_calling_the_model(fake_backend: Any) -> None:
    tts = ParlerTTS(ParlerTTSConfig(), backend=fake_backend)
    audio = tts.speak("  ", Emotion.NEUTRAL, Lang.HI_EN)
    assert audio.size == 0 and audio.dtype == np.float32
    assert list(tts.speak_stream("  ", Emotion.NEUTRAL, Lang.HI_EN)) == []
    assert fake_backend.calls == []


def _fake_torch(cuda: bool, mps: bool) -> Any:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


def test_pick_device_prefers_cuda_then_mps_then_cpu() -> None:
    assert pick_device("auto", _fake_torch(cuda=True, mps=True)) == "cuda"
    assert pick_device("auto", _fake_torch(cuda=False, mps=True)) == "mps"
    assert pick_device("auto", _fake_torch(cuda=False, mps=False)) == "cpu"
    assert pick_device("cpu", _fake_torch(cuda=True, mps=True)) == "cpu"


def test_romanized_telugu_is_spoken_from_telugu_script(fake_backend: Any) -> None:
    tts = ParlerTTS(ParlerTTSConfig(), backend=fake_backend)
    tts.speak("Meeru oka date cheppandi.", Emotion.NEUTRAL, Lang.TE_EN)
    spoken = fake_backend.calls[-1][0]
    assert "డేట్" in spoken and "మీరు" in spoken and "Meeru" not in spoken  # date -> డేట్ (lexicon)
    raw = ParlerTTS(ParlerTTSConfig(transliterate=False, loanwords=False), backend=fake_backend)
    raw.speak("Meeru oka date cheppandi.", Emotion.NEUTRAL, Lang.TE_EN)
    assert fake_backend.calls[-1][0] == "Meeru oka date cheppandi."


def test_config_speakers_override_the_style_table(fake_backend: Any) -> None:
    cfg = ParlerTTSConfig(styles_path=DEFAULT_STYLES_PATH, speakers={Lang.TE_EN: "Prakash"})
    tts = ParlerTTS(cfg, backend=fake_backend)
    tts.speak("నమస్కారం", Emotion.NEUTRAL, Lang.TE_EN)
    tts.speak("नमस्ते", Emotion.NEUTRAL, Lang.HI_EN)
    (_, te), (_, hi) = fake_backend.calls
    assert te.startswith("Prakash speaks") and hi.startswith("Divya speaks")  # hi-en: table default


def test_loanwords_are_spelled_in_the_voice_script(fake_backend: Any) -> None:
    tts = ParlerTTS(ParlerTTSConfig(), backend=fake_backend)
    tts.speak("Meeru UPI dwara payment cheyavachu.", Emotion.NEUTRAL, Lang.TE_EN)
    spoken = fake_backend.calls[-1][0]
    assert "పేమెంట్" in spoken and "యూపీఐ" in spoken and "మీరు" in spoken
    raw = ParlerTTS(ParlerTTSConfig(loanwords=False), backend=fake_backend)
    raw.speak("Meeru UPI dwara payment cheyavachu.", Emotion.NEUTRAL, Lang.TE_EN)
    assert "payment" in fake_backend.calls[-1][0] and "UPI" in fake_backend.calls[-1][0]


def test_tenglish_the_lexicons_miss_is_still_spoken_in_telugu_script(fake_backend: Any) -> None:
    text = "Salary delay valana ee problem undi, charges app lo choopistundi."
    tts = ParlerTTS(ParlerTTSConfig(), backend=fake_backend)
    tts.speak(text, Emotion.NEUTRAL, Lang.TE_EN)
    spoken = fake_backend.calls[-1][0]
    assert "valana" not in spoken.split() and "choopistundi" not in spoken
    assert "వలన" in spoken and "చూపిస్తుంది" in spoken and "సాలరీ" in spoken
    kept = ParlerTTS(ParlerTTSConfig(spell_remaining=False), backend=fake_backend)
    kept.speak(text, Emotion.NEUTRAL, Lang.TE_EN)
    assert "choopistundi" in fake_backend.calls[-1][0]  # the old behaviour, on request
