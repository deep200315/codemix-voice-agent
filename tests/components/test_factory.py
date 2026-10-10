from pathlib import Path

import numpy as np
import pytest

from codemix.components.factory import ComponentUnavailableError, build_pipeline_components
from codemix.config.loader import load_pipeline_config
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion, Lang, Speaker
from codemix.interfaces.asr import ASR
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.interfaces.tts import TTS
from codemix.interfaces.vad import VAD


def test_stub_config_builds_protocol_conforming_stages(repo_root: Path) -> None:
    parts = build_pipeline_components(load_pipeline_config(repo_root / "configs" / "stub.yaml"))
    assert isinstance(parts.vad, VAD)
    assert isinstance(parts.asr, ASR)
    assert isinstance(parts.llm_small, LLM)
    assert isinstance(parts.llm_large, LLM)
    assert isinstance(parts.retriever, Retriever)
    assert isinstance(parts.tts, TTS)


def test_stub_stages_run_end_to_end(repo_root: Path) -> None:
    parts = build_pipeline_components(load_pipeline_config(repo_root / "configs" / "stub.yaml"))
    audio = np.zeros(16_000, dtype=np.float32)
    assert parts.vad.detect(audio, 16_000)[0].end_ms == 1000
    transcript = parts.asr.transcribe(audio, 16_000)
    assert transcript.audio_ms == 1000
    chunks = parts.retriever.search(transcript.text, k=1)
    assert len(chunks) == 1
    reply = parts.llm_small.reply([Turn(speaker=Speaker.USER, text=transcript.text)], chunks)
    wav = parts.tts.speak(reply.text, reply.emotion or Emotion.NEUTRAL, Lang.HI_EN)
    assert wav.dtype == np.float32 and wav.size > 0


def test_unimplemented_component_explains_itself(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "improved.yaml")
    with pytest.raises(ComponentUnavailableError, match="Task"):
        build_pipeline_components(cfg)
