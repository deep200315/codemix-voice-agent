"""The listener of the TTS benchmark: Whisper large-v3-turbo on MLX, decoded deterministically.

Greedy with every fallback off (no temperature retries, no compression-ratio, log-prob or
no-speech thresholds), so a voice's score does not depend on a sampling draw and two runs of
the same clip agree. This is the protocol of results/2026-10-30/tts_female_screen.md.
Needs the [asr-mlx] extra (Apple Silicon).
"""

from collections.abc import Callable

import numpy as np

from codemix.domain.enums import Lang

DEFAULT_MODEL = "models/whisper-large-v3-turbo"
SAMPLE_RATE = 16_000
DECODE = {
    "temperature": 0.0,
    "compression_ratio_threshold": None,
    "logprob_threshold": None,
    "no_speech_threshold": None,
    "condition_on_previous_text": False,
    "verbose": None,
}
WHISPER_LANGUAGE = {Lang.HI_EN: "hi", Lang.TE_EN: "te", Lang.TA_EN: "ta"}

Transcribe = Callable[[np.ndarray, Lang], str]
"""(16 kHz mono float32, the line's language) -> Whisper's raw transcript."""


def mlx_whisper_transcriber(model: str = DEFAULT_MODEL) -> Transcribe:
    import mlx_whisper

    def transcribe(audio: np.ndarray, lang: Lang) -> str:
        out = mlx_whisper.transcribe(
            np.asarray(audio, dtype=np.float32),
            path_or_hf_repo=model,
            language=WHISPER_LANGUAGE[lang],
            **DECODE,
        )
        return str(out.get("text", "")).strip()

    return transcribe
