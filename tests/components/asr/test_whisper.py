import os
import sys
import types
from typing import Any

import numpy as np
import pytest

from codemix.components.asr.common import confidence_from_logprobs, lang_tags_for
from codemix.domain.enums import Lang


def test_confidence_is_duration_weighted() -> None:
    conf = confidence_from_logprobs([(np.log(0.9), 3.0), (np.log(0.5), 1.0)])
    assert conf == pytest.approx(np.exp((3 * np.log(0.9) + np.log(0.5)) / 4))


def test_confidence_empty_is_zero() -> None:
    assert confidence_from_logprobs([]) == 0.0


def test_lang_tags() -> None:
    assert lang_tags_for("hi") == (Lang.HI_EN,)
    assert lang_tags_for("te") == (Lang.TE_EN,)
    assert lang_tags_for("en") == ()


@pytest.mark.skipif(
    not os.environ.get("CODEMIX_SLOW"), reason="downloads a model; set CODEMIX_SLOW=1"
)
def test_real_model_runs_on_silence() -> None:
    from codemix.components.asr.whisper import WhisperASR
    from codemix.config.stages import WhisperASRConfig

    asr = WhisperASR(WhisperASRConfig(model="tiny", device="cpu"))
    t = asr.transcribe(np.zeros(16_000, dtype=np.float32), 16_000)
    assert t.audio_ms == 1000


def test_registered_checkpoint_replaces_the_base_model(
    monkeypatch: pytest.MonkeyPatch, production_model: Any
) -> None:
    from codemix.components.asr.whisper import WhisperASR
    from codemix.config.stages import WhisperASRConfig

    ref, path = production_model("asr-hi-en")
    loaded: list[str] = []
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = lambda model, **kw: loaded.append(model)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    WhisperASR(WhisperASRConfig(adapter=ref))
    WhisperASR(WhisperASRConfig(model="tiny"))
    assert loaded == [path, "tiny"]


def test_loop_guard_applies_to_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    from codemix.components.asr.whisper import WhisperASR
    from codemix.config.stages import WhisperASRConfig

    seg = types.SimpleNamespace(text=" कल " + "pay " * 30, avg_logprob=-0.2, start=0.0, end=2.0)

    class FakeModel:
        def __init__(self, model: str, **kw: Any) -> None: ...

        def transcribe(self, audio: np.ndarray, **kw: Any) -> tuple[Any, Any]:
            return iter([seg]), types.SimpleNamespace(language="hi")

    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    asr = WhisperASR(WhisperASRConfig(loop_guard=True))
    assert asr.transcribe(np.zeros(32_000, dtype=np.float32), 16_000).text == "कल pay"
