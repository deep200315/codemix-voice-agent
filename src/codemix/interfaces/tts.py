from collections.abc import Iterator
from typing import Protocol, runtime_checkable

import numpy as np

from codemix.domain.enums import Emotion, Lang


@runtime_checkable
class TTS(Protocol):
    sample_rate: int

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray: ...

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        """Float32 chunks at `sample_rate`, one per sentence, in order; together they say `text`.

        `components.tts.streaming.stream_sentences` implements it for any backend from `speak`.
        Callers go through `stream_speech` there, which tolerates a voice without this method
        (a plugin or a test double) by speaking the whole text as one chunk.
        """
        ...
