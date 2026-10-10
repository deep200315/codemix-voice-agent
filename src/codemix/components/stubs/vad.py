import numpy as np

from codemix.config.stages import StubVADConfig
from codemix.domain.speech import SpeechSegment


class StubVAD:
    """Treats any non-empty audio as one speech segment."""

    def __init__(self, cfg: StubVADConfig) -> None:
        self.cfg = cfg

    def detect(self, audio: np.ndarray, sr: int) -> list[SpeechSegment]:
        if audio.size == 0:
            return []
        return [SpeechSegment(start_ms=0, end_ms=round(1000 * audio.shape[-1] / sr))]
