from pathlib import Path

import numpy as np
import pytest

from codemix.apps.demo.turn import LATENCY_HEADERS, run_demo_turn, to_pipeline_audio
from codemix.apps.pipeline_cache import PipelineCache
from codemix.config.loader import load_pipeline_config
from codemix.domain.enums import StageName

SR = 16_000


@pytest.fixture
def pipelines(repo_root: Path) -> PipelineCache:
    stub = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    broken = stub.model_copy(update={"scenario": "no-such-scenario"})
    configs = {"baseline": stub, "improved": stub, "broken": broken}
    return PipelineCache(configs, repo_root / "scenarios")


def _mic(seconds: float, sr: int = SR) -> tuple[int, np.ndarray]:
    t = np.arange(int(seconds * sr)) / sr
    return sr, (8_000 * np.sin(2 * np.pi * 300 * t)).astype(np.int16)


def test_turn_returns_audio_transcript_reply_and_latency(pipelines: PipelineCache) -> None:
    turn = run_demo_turn(pipelines, "improved", "collections", _mic(1.0), "s1")

    assert turn.audio is not None
    sr, audio = turn.audio
    assert sr == 24_000 and audio.dtype == np.int16 and audio.size > 0
    assert "sir meri salary late aayi hai" in turn.transcript and "1000 ms" in turn.transcript
    assert "emotion `empathetic`" in turn.reply and "action `continue`" in turn.reply
    assert "`policy-1`" in turn.reply
    assert [row[0] for row in turn.latency] == [
        *("vad", "asr", "lid", "rag", "route", "llm", "guard", "tts"),
        "total",
    ]
    assert all(len(row) == len(LATENCY_HEADERS) for row in turn.latency)
    assert {row[2] for row in turn.latency} == {"cold"}
    assert turn.latency[-1][3] == "1480" and turn.latency[3][4] == "stub"
    assert "first turn" in turn.status and "`improved`" in turn.status

    again = run_demo_turn(pipelines, "improved", "collections", _mic(0.5), "s1")
    assert {row[2] for row in again.latency} == {"warm"}
    assert "first turn" not in again.status
    assert not pipelines.is_loaded("baseline")  # the other system is still lazy


def test_typed_turn_skips_vad_and_asr(pipelines: PipelineCache) -> None:
    turn = run_demo_turn(pipelines, "improved", None, None, "s3", text="thoda time chahiye")
    assert "**thoda time chahiye**" in turn.transcript and "typed (no ASR)" in turn.transcript
    assert turn.audio is not None and "`policy-1`" in turn.reply
    assert [row[0] for row in turn.latency][:2] == ["lid", "rag"]
    assert "vad" not in {row[0] for row in turn.latency}
    # typed text wins over audio when both are given
    both = run_demo_turn(pipelines, "improved", None, _mic(0.5), "s3", text="kal tak")
    assert "**kal tak**" in both.transcript


def test_every_turn_is_logged_in_full(pipelines: PipelineCache, tmp_path: Path) -> None:
    from codemix.apps.demo.log import DemoLog

    log = DemoLog(tmp_path / "demo")
    spoken = run_demo_turn(pipelines, "improved", None, _mic(1.0), "call-1", log=log)
    typed = run_demo_turn(pipelines, "improved", None, None, "call-1", text="kal tak", log=log)
    assert "logged to" in spoken.status and "logged to" in typed.status
    first, second = log.log.read()
    assert first.audio_ref and (log.root / first.audio_ref).is_file()  # the caller's clip
    assert second.audio_ref is None  # typed: no caller audio
    for rec in (first, second):
        assert rec.reply_audio_ref and (log.root / rec.reply_audio_ref).is_file()
        assert rec.trace is not None and rec.trace.trace_id == rec.trace_id
        assert rec.config_name == "improved" and rec.session_id == "call-1"
    rag = first.trace.span(StageName.RAG) if first.trace else None
    assert rag is not None and rag.attributes["chunk_ids"] == "policy-1"
    assert "**route** route `small`" in spoken.details and "chunk_ids `policy-1`" in spoken.details


def test_errors_show_in_the_status_instead_of_raising(pipelines: PipelineCache) -> None:
    missing = run_demo_turn(pipelines, "baseline", None, None, "s2")
    assert missing.status.startswith("**Error:**") and missing.audio is None

    broken = run_demo_turn(pipelines, "broken", None, _mic(0.5), "s2")
    assert "ConfigError" in broken.status and "no-such-scenario" in broken.status
    assert broken.audio is None and broken.latency == []


def test_to_pipeline_audio_scales_and_downmixes() -> None:
    stereo = np.stack([np.full(1_600, 16_384), np.zeros(1_600)], axis=1).astype(np.int16)
    mono = to_pipeline_audio((SR, stereo))
    assert mono.dtype == np.float32 and mono.shape == (1_600,)
    assert mono[0] == pytest.approx(0.25)
    assert to_pipeline_audio((SR, np.full(10, 0.5))).dtype == np.float32


def test_to_pipeline_audio_resamples_mic_rate() -> None:
    pytest.importorskip("soxr")
    assert to_pipeline_audio(_mic(1.0, sr=48_000)).size == SR
