from typing import Protocol, runtime_checkable

import numpy as np

from codemix.domain.enums import Emotion, Lang


@runtime_checkable
class TTS(Protocol):
    sample_rate: int

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray: ...
