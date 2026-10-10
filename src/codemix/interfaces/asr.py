from typing import Protocol, runtime_checkable

import numpy as np

from codemix.domain.transcript import Transcript


@runtime_checkable
class ASR(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript: ...
