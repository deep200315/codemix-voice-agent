"""Emotive TTS with Indic Parler-TTS (plan.md §2.2, Task 7).

Baseline (`styles_path: null`): one fixed description per language, emotion ignored.
Improved: the Emotion x Lang style table in `emotion_styles.yaml`. With `transliterate` (the
default) romanized Hindi/Telugu words, as the dialogue LLM writes them, are put in native
script first: Indic Parler reads Indic words from native script, English from Latin.
"""

import numpy as np

from codemix.components.tts.chunking import split_text
from codemix.components.tts.parler_backend import HFParlerBackend, ParlerBackend
from codemix.components.tts.styles import EmotionStyles, load_styles
from codemix.config.stages import ParlerTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.text.native_script import to_native_script


class ParlerTTS:
    def __init__(
        self,
        cfg: ParlerTTSConfig,
        backend: ParlerBackend | None = None,
        styles: EmotionStyles | None = None,
    ) -> None:
        self.cfg = cfg
        self.styles = styles or load_styles(cfg.styles_path)
        if backend is None:
            backend = HFParlerBackend(cfg.model, device=cfg.device, seed=cfg.seed)
        self._backend = backend
        self.sample_rate = backend.sample_rate

    def description(self, emotion: Emotion, lang: Lang) -> str:
        """The style caption this instance sends to Parler for (emotion, lang)."""
        speaker = self.cfg.speakers.get(lang)
        if self.cfg.styles_path is None:
            return self.styles.baseline(lang, speaker)
        return self.styles.describe(emotion, lang, speaker)

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """Synthesize mono float32 audio at `self.sample_rate`; long text is chunked."""
        if self.cfg.transliterate:
            text = to_native_script(text, lang)
        chunks = split_text(text, self.cfg.max_chars_per_chunk)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        description = self.description(emotion, lang)
        gap = np.zeros(self.sample_rate * self.cfg.chunk_silence_ms // 1000, dtype=np.float32)
        parts: list[np.ndarray] = []
        for i, chunk in enumerate(chunks):
            if i:
                parts.append(gap)
            wav = self._backend.generate(chunk, description)
            parts.append(np.asarray(wav, dtype=np.float32).reshape(-1))
        return np.concatenate(parts)
