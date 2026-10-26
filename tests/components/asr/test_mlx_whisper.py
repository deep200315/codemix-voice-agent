from typing import Any

import numpy as np

from codemix.components.asr.mlx_whisper import MlxWhisperASR
from codemix.config.stages import MlxWhisperASRConfig
from codemix.domain.enums import Lang


def test_adapts_mlx_output_and_passes_config() -> None:
    calls: list[dict[str, Any]] = []

    def fake(audio: np.ndarray, **kw: Any) -> dict[str, Any]:
        calls.append(kw)
        return {
            "text": " कल pay करूँगा ",
            "language": "hi",
            "segments": [{"avg_logprob": np.log(0.8), "start": 0.0, "end": 2.0}],
        }

    asr = MlxWhisperASR(MlxWhisperASRConfig(language="hi", temperature=0.0), transcribe_fn=fake)
    t = asr.transcribe(np.zeros(32_000, dtype=np.float32), 16_000)
    assert t.text == "कल pay करूँगा"
    assert t.lang_tags == (Lang.HI_EN,)
    assert t.audio_ms == 2000
    assert abs(t.confidence - 0.8) < 1e-6
    assert calls[0]["language"] == "hi" and calls[0]["temperature"] == 0.0
    assert calls[0]["path_or_hf_repo"] == "mlx-community/whisper-small-mlx"


def test_no_segments_means_zero_confidence() -> None:
    asr = MlxWhisperASR(MlxWhisperASRConfig(), transcribe_fn=lambda a, **kw: {"text": ""})
    assert asr.transcribe(np.zeros(160, dtype=np.float32), 16_000).confidence == 0.0


def test_registered_checkpoint_replaces_the_base_model(production_model: Any) -> None:
    ref, path = production_model("asr-hi-en")
    calls: list[dict[str, Any]] = []

    def fake(audio: np.ndarray, **kw: Any) -> dict[str, Any]:
        calls.append(kw)
        return {"text": "ok"}

    asr = MlxWhisperASR(MlxWhisperASRConfig(adapter=ref), transcribe_fn=fake)
    asr.transcribe(np.zeros(160, dtype=np.float32), 16_000)
    assert calls[0]["path_or_hf_repo"] == path


def test_loop_guard_collapses_a_repetition_loop() -> None:
    looped = {"text": "तो मैं " + "अगर " * 60, "segments": []}
    audio = np.zeros(32_000, dtype=np.float32)
    guarded = MlxWhisperASR(
        MlxWhisperASRConfig(loop_guard=True), transcribe_fn=lambda a, **k: looped
    )
    plain = MlxWhisperASR(MlxWhisperASRConfig(), transcribe_fn=lambda a, **k: looped)
    assert guarded.transcribe(audio, 16_000).text == "तो मैं अगर"
    assert len(plain.transcribe(audio, 16_000).text.split()) == 62
