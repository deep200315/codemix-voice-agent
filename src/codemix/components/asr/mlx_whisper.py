"""Whisper on the Apple GPU via MLX (Apple Silicon only). Needs the [asr-mlx] extra.

mlx-whisper can't apply a LoRA at load time, so `adapter` names a merged, MLX-converted
checkpoint (Task 10's output), usually a `models:/` registry ref; it is loaded instead of `model`.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from codemix.components.asr.common import confidence_from_logprobs, finish_text, lang_tags_for
from codemix.config.model_refs import resolve_adapter
from codemix.config.stages import MlxWhisperASRConfig
from codemix.domain.transcript import Transcript

TranscribeFn = Callable[..., dict[str, Any]]


class MlxWhisperASR:
    def __init__(self, cfg: MlxWhisperASRConfig, transcribe_fn: TranscribeFn | None = None) -> None:
        self._weights = resolve_adapter(cfg.adapter) or cfg.model
        if transcribe_fn is None:
            import mlx_whisper

            transcribe_fn = mlx_whisper.transcribe
        self.cfg = cfg
        self._transcribe = transcribe_fn

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        if sr != 16_000:
            raise ValueError("MlxWhisperASR expects 16 kHz audio")
        out = self._transcribe(
            audio.astype(np.float32, copy=False),
            path_or_hf_repo=self._weights,
            language=self.cfg.language,
            temperature=self.cfg.temperature,
            condition_on_previous_text=False,
            verbose=None,
        )
        segs = out.get("segments", [])
        return Transcript(
            text=finish_text(
                str(out.get("text", "")).strip(), audio.size / sr, loop_guard=self.cfg.loop_guard
            ),
            confidence=confidence_from_logprobs(
                (s["avg_logprob"], s["end"] - s["start"]) for s in segs
            ),
            audio_ms=round(1000 * audio.size / sr),
            lang_tags=lang_tags_for(out.get("language")),
        )
