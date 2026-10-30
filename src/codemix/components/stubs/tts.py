from collections.abc import Iterator

import numpy as np

from codemix.components.tts.streaming import stream_sentences
from codemix.config.stages import StubTTSConfig
from codemix.domain.enums import Emotion, Lang

_SECONDS_PER_WORD = 0.3


class StubTTS:
    """Silence whose length scales with the word count."""

    def __init__(self, cfg: StubTTSConfig) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        n_words = max(1, len(text.split()))
        return np.zeros(int(self.sample_rate * _SECONDS_PER_WORD * n_words), dtype=np.float32)

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        return stream_sentences(self, text, emotion, lang)
