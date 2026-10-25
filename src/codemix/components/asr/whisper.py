"""Whisper ASR served with faster-whisper / CTranslate2 (CPU / CUDA). Needs the [asr] extra.

CTranslate2 can't apply a LoRA at load time, so `adapter` names a merged, CT2-converted
checkpoint (Task 10's output), usually a `models:/` registry ref; it is loaded instead of `model`.
"""

from typing import Any

import numpy as np

from codemix.components.asr.common import confidence_from_logprobs, finish_text, lang_tags_for
from codemix.config.model_refs import resolve_adapter
from codemix.config.stages import WhisperASRConfig
from codemix.domain.transcript import Transcript


class WhisperASR:
    def __init__(self, cfg: WhisperASRConfig) -> None:
        weights = resolve_adapter(cfg.adapter) or cfg.model
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self._model: Any = WhisperModel(
            weights, device=cfg.device, compute_type=cfg.compute_type, cpu_threads=cfg.cpu_threads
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
            text=finish_text(
                " ".join(s.text.strip() for s in segs),
                audio.size / sr,
                loop_guard=self.cfg.loop_guard,
            ),
            confidence=confidence_from_logprobs((s.avg_logprob, s.end - s.start) for s in segs),
            audio_ms=round(1000 * audio.size / sr),
            lang_tags=lang_tags_for(info.language),
        )
