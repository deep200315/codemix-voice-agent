from typing import Protocol, runtime_checkable

import numpy as np

from codemix.domain.speech import SpeechSegment


@runtime_checkable
class VAD(Protocol):
    def detect(self, audio: np.ndarray, sr: int) -> list[SpeechSegment]: ...
