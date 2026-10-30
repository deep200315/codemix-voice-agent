import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from codemix.apps.tts_server import make_server
from codemix.components.tts.indicf5 import IndicF5TTS
from codemix.components.tts.remote import RemoteTTS
from codemix.config.loader import load_pipeline_config
from codemix.config.stages import F5Reference, IndicF5TTSConfig, RemoteTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

TE_REF = F5Reference(audio=Path("refs/te_female.wav"), text="నమస్కారం, మీరు ఎలా ఉన్నారు")
HI_REF = F5Reference(audio=Path("refs/hi_female.wav"), text="नमस्ते, आप कैसे हैं")
TWO = "Meeru oka date cheppandi. Salary delay ki ee problem undi!"
_LATIN = re.compile(r"[A-Za-z]")


class FakeF5Backend:
    """Records (text, reference) calls; returns 0.1 s of ones per call."""

    def __init__(self, sample_rate: int = 1_000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, F5Reference]] = []

    def generate(self, text: str, reference: F5Reference) -> np.ndarray:
        self.calls.append((text, reference))
        return np.ones((1, self.sample_rate // 10), dtype=np.float64)


def _cfg(**overrides: Any) -> IndicF5TTSConfig:
    fields: dict[str, Any] = {
        "ckpt": Path("models/indicf5/model.safetensors"),
        "vocab": Path("models/indicf5/vocab.txt"),
        "references": {Lang.TE_EN: TE_REF},
    }
    return IndicF5TTSConfig(**(fields | overrides))


def _voice(**overrides: Any) -> tuple[IndicF5TTS, FakeF5Backend]:
    backend = FakeF5Backend()
    return IndicF5TTS(_cfg(**overrides), backend=backend), backend


def test_is_a_tts_at_the_backend_rate() -> None:
    tts, _ = _voice()
    assert isinstance(tts, TTS) and tts.sample_rate == 1_000


def test_latin_tenglish_reaches_the_backend_in_telugu_script() -> None:
    tts, backend = _voice()
    tts.speak("Meeru UPI dwara payment cheyavachu.", Emotion.NEUTRAL, Lang.TE_EN)
    [(spoken, reference)] = backend.calls
    assert "మీరు" in spoken and "యూపీఐ" in spoken and "పేమెంట్" in spoken
    assert not _LATIN.search(spoken) and reference == TE_REF


def test_the_front_end_flags_are_honoured() -> None:
    tts, backend = _voice(transliterate=False, loanwords=False)
    tts.speak(TWO, Emotion.NEUTRAL, Lang.TE_EN)
    assert [text for text, _ in backend.calls] == [
        "Meeru oka date cheppandi.",
        "Salary delay ki ee problem undi!",
    ]


def test_one_chunk_per_sentence_in_order_as_each_is_synthesized() -> None:
    tts, backend = _voice()
    chunks = tts.speak_stream(TWO, Emotion.NEUTRAL, Lang.TE_EN)
    first = next(chunks)
    assert len(backend.calls) == 1  # the second sentence is not synthesized yet
    assert first.dtype == np.float32 and first.ndim == 1 and first.size == 100
    assert [c.size for c in chunks] == [100]
    first_text, second_text = (text for text, _ in backend.calls)
    assert first_text.startswith("మీరు") and first_text.endswith(".")
    assert second_text.startswith("సాలరీ") and second_text.endswith("!")


def test_a_run_on_sentence_is_split_at_max_chars_per_chunk() -> None:
    tts, backend = _voice(max_chars_per_chunk=20, transliterate=False, loanwords=False)
    tts.speak("Ee nela salary late ayyindi kani EMI kattesthanu.", Emotion.NEUTRAL, Lang.TE_EN)
    assert len(backend.calls) > 1 and all(len(text) <= 20 for text, _ in backend.calls)


def test_speak_joins_the_sentences_with_silence() -> None:
    tts, _ = _voice(chunk_silence_ms=50)
    audio = tts.speak(TWO, Emotion.NEUTRAL, Lang.TE_EN)
    assert audio.dtype == np.float32 and audio.size == 100 + 50 + 100
    assert np.all(audio[:100] == 1) and np.all(audio[100:150] == 0) and np.all(audio[150:] == 1)


def test_emotion_is_accepted_and_ignored() -> None:
    tts, backend = _voice()
    audio = {emotion: tts.speak(TWO, emotion, Lang.TE_EN) for emotion in Emotion}
    calls = [backend.calls[i : i + 2] for i in range(0, len(backend.calls), 2)]
    assert len(calls) == len(Emotion) and all(c == calls[0] for c in calls)
    assert all(np.array_equal(a, audio[Emotion.NEUTRAL]) for a in audio.values())


def test_the_reference_follows_the_call_language() -> None:
    tts, backend = _voice(references={Lang.TE_EN: TE_REF, Lang.HI_EN: HI_REF})
    tts.speak("Meeru payment cheyandi.", Emotion.NEUTRAL, Lang.TE_EN)
    tts.speak("Aap payment kar dijiye.", Emotion.NEUTRAL, Lang.HI_EN)
    (te_text, te_ref), (hi_text, hi_ref) = backend.calls
    assert te_ref == TE_REF and "పేమెంట్" in te_text
    assert hi_ref == HI_REF and "पेमेंट" in hi_text  # the front end follows the call language too


def test_a_language_without_a_reference_gets_default_lang_then_the_first() -> None:
    by_default, _ = _voice(references={Lang.TE_EN: TE_REF}, default_lang=Lang.TE_EN)
    first, _ = _voice(references={Lang.HI_EN: HI_REF})
    assert by_default.reference(Lang.HI_EN) == TE_REF and by_default.reference(Lang.TE_EN) == TE_REF
    assert first.reference(Lang.TE_EN) == HI_REF


def test_blank_text_is_silent_without_calling_the_backend() -> None:
    tts, backend = _voice()
    audio = tts.speak("   ", Emotion.NEUTRAL, Lang.TE_EN)
    assert audio.size == 0 and audio.dtype == np.float32
    assert list(tts.speak_stream("\n ", Emotion.NEUTRAL, Lang.TE_EN)) == []
    assert backend.calls == []


_IMPORT_PROBE = """
import sys
import codemix.components.factory, codemix.components.tts.indicf5
heavy = ("f5_tts", "torch", "torchaudio", "safetensors", "soundfile")
print(",".join(m for m in heavy if m in sys.modules))
"""


def test_importing_the_voice_needs_neither_f5_tts_nor_torch() -> None:
    out = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


def test_the_voice_config_is_served_to_the_f5_demo_over_http(repo_root: Path) -> None:
    """tts-serve with configs/voice_indicf5_te.yaml, called as local_demo_te_f5's remote TTS."""
    voice = load_pipeline_config(repo_root / "configs" / "voice_indicf5_te.yaml").tts
    demo = load_pipeline_config(repo_root / "configs" / "local_demo_te_f5.yaml").tts
    assert isinstance(voice, IndicF5TTSConfig) and isinstance(demo, RemoteTTSConfig)
    backend = FakeF5Backend(sample_rate=voice.sample_rate)
    server = make_server(IndicF5TTS(voice, backend=backend), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        remote = RemoteTTS(demo.model_copy(update={"base_url": url}))
        chunks = list(remote.speak_stream(TWO, Emotion.CHEERFUL, Lang.TE_EN))
    finally:
        server.shutdown()
        server.server_close()
    assert [c.size for c in chunks] == [2_400, 2_400]  # 0.1 s each at 24 kHz on both ends
    assert [ref for _, ref in backend.calls] == [voice.references[Lang.TE_EN]] * 2
    assert not any(_LATIN.search(text) for text, _ in backend.calls)
