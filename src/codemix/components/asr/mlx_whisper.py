"""Whisper on the Apple GPU via MLX (Apple Silicon only). Needs the [asr-mlx] extra."""

from collections.abc import Callable
from typing import Any

import numpy as np

from codemix.components.asr.common import confidence_from_logprobs, lang_tags_for
from codemix.config.stages import MlxWhisperASRConfig
from codemix.domain.transcript import Transcript

TranscribeFn = Callable[..., dict[str, Any]]


class MlxWhisperASR:
    def __init__(self, cfg: MlxWhisperASRConfig, transcribe_fn: TranscribeFn | None = None) -> None:
        if cfg.adapter is not None:
            raise NotImplementedError("LoRA adapters are merged and converted in Task 10")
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
            path_or_hf_repo=self.cfg.model,
            language=self.cfg.language,
            temperature=self.cfg.temperature,
            condition_on_previous_text=False,
            verbose=None,
        )
        segs = out.get("segments", [])
        return Transcript(
            text=str(out.get("text", "")).strip(),
            confidence=confidence_from_logprobs(
                (s["avg_logprob"], s["end"] - s["start"]) for s in segs
            ),
            audio_ms=round(1000 * audio.size / sr),
            lang_tags=lang_tags_for(out.get("language")),
        )
