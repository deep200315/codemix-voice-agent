import numpy as np

from codemix.config.stages import StubASRConfig
from codemix.domain.transcript import Transcript


class StubASR:
    def __init__(self, cfg: StubASRConfig) -> None:
        self.cfg = cfg

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        return Transcript(
            text=self.cfg.text,
            confidence=self.cfg.confidence,
            audio_ms=round(1000 * audio.shape[-1] / sr),
        )
