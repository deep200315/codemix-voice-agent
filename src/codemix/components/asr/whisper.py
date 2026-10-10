"""Whisper ASR served with faster-whisper / CTranslate2 (CPU / CUDA). Needs the [asr] extra."""

from typing import Any

import numpy as np

from codemix.components.asr.common import confidence_from_logprobs, lang_tags_for
from codemix.config.stages import WhisperASRConfig
from codemix.domain.transcript import Transcript


class WhisperASR:
    def __init__(self, cfg: WhisperASRConfig) -> None:
        if cfg.adapter is not None:
            raise NotImplementedError("LoRA adapters are merged and converted in Task 10")
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self._model: Any = WhisperModel(
            cfg.model, device=cfg.device, compute_type=cfg.compute_type, cpu_threads=cfg.cpu_threads
        )

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        if sr != 16_000:
            raise ValueError("WhisperASR expects 16 kHz audio")
        segments, info = self._model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            temperature=self.cfg.temperature,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        segs = list(segments)
        return Transcript(
            text=" ".join(s.text.strip() for s in segs),
            confidence=confidence_from_logprobs((s.avg_logprob, s.end - s.start) for s in segs),
            audio_ms=round(1000 * audio.size / sr),
            lang_tags=lang_tags_for(info.language),
        )
