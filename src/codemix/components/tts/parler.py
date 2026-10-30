"""Emotive TTS with Indic Parler-TTS (plan.md §2.2, Task 7).

Baseline (`styles_path: null`): one fixed description per language, emotion ignored.
Improved: the Emotion x Lang style table in `emotion_styles.yaml`. With `transliterate` (the
default) romanized Hindi/Telugu words, as the dialogue LLM writes them, are put in native
script first, and with `loanwords` (also the default) English words are written the way they
are said, in the same script (payment -> పేమెంట్): measured +0.5 MOS and half the round-trip
CER for the Telugu voice (results/2026-10-30/tts_candidates_te.md).

Text is synthesized one sentence at a time (`speak_stream`; a sentence over
`max_chars_per_chunk` is split further, as Parler degrades on long inputs); `speak` joins the
sentences with `chunk_silence_ms` of silence.
"""

from collections.abc import Iterator

import numpy as np

from codemix.components.tts.chunking import sentence_chunks
from codemix.components.tts.parler_backend import HFParlerBackend, ParlerBackend
from codemix.components.tts.styles import EmotionStyles, load_styles
from codemix.config.stages import ParlerTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.text.loanwords import spell_loanwords
from codemix.text.native_script import spell_remaining, to_native_script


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

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        """Mono float32 at `self.sample_rate`, one chunk per sentence as each is synthesized."""
        if self.cfg.transliterate:
            text = to_native_script(text, lang)
        if self.cfg.loanwords:
            text = spell_loanwords(text, lang)
        if self.cfg.transliterate and self.cfg.loanwords and self.cfg.spell_remaining:
            text = spell_remaining(text, lang)  # what neither lexicon knew is Indic too
        description = self.description(emotion, lang)
        for chunk in sentence_chunks(text, self.cfg.max_chars_per_chunk):
            wav = self._backend.generate(chunk, description)
            yield np.asarray(wav, dtype=np.float32).reshape(-1)

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """The sentences of `speak_stream`, joined with `chunk_silence_ms` of silence."""
        gap = np.zeros(self.sample_rate * self.cfg.chunk_silence_ms // 1000, dtype=np.float32)
        parts: list[np.ndarray] = []
        for chunk in self.speak_stream(text, emotion, lang):
            if parts:
                parts.append(gap)
            parts.append(chunk)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
