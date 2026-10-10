from pathlib import Path

import numpy as np

from codemix.config.loader import load_pipeline_config
from codemix.domain.enums import Action, StageName
from codemix.services.dialogue.canned import CLARIFY_REPLY
from codemix.services.pipeline.pipeline import Pipeline

SR = 16_000


def _pipeline(repo_root: Path) -> Pipeline:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    return Pipeline.from_config(cfg, repo_root / "scenarios")


def test_stub_pipeline_end_to_end(repo_root: Path) -> None:
    pipeline = _pipeline(repo_root)
    result = pipeline.run(np.zeros(2 * SR, dtype=np.float32), SR, session_id="call-1")

    assert result.transcript is not None
    assert result.transcript.text == "sir meri salary late aayi hai"
    assert result.transcript.audio_ms == 2000
    assert result.reply.action is Action.CONTINUE
    assert result.reply.citations == ("policy-1",)
    assert result.audio.dtype == np.float32 and result.audio.size > 0
    assert result.sample_rate == pipeline.components.tts.sample_rate

    stages = [s.stage for s in result.trace.spans]
    assert stages == [StageName.VAD, StageName.ASR, StageName.RAG, StageName.LLM, StageName.TTS]
    assert all(s.cold for s in result.trace.spans)
    asr = result.trace.span(StageName.ASR)
    assert asr is not None and asr.model_version == "stub"
    assert pipeline.dialogue.session("call-1").turns[0].text == result.transcript.text

    again = pipeline.run(np.zeros(SR, dtype=np.float32), SR, session_id="call-1")
    assert not any(s.cold for s in again.trace.spans)
    assert pipeline.dialogue.session("call-1").turn_index == 4


def test_no_speech_clarifies_without_asr(repo_root: Path) -> None:
    pipeline = _pipeline(repo_root)
    result = pipeline.run(np.zeros(0, dtype=np.float32), SR, session_id="call-2")
    assert result.transcript is None
    assert result.reply == CLARIFY_REPLY
    assert [s.stage for s in result.trace.spans] == [StageName.VAD, StageName.TTS]
    assert result.audio.size > 0
    assert pipeline.dialogue.session("call-2").turns == ()
