from dataclasses import replace
from pathlib import Path

import numpy as np

from codemix.config.loader import load_pipeline_config
from codemix.domain.enums import Action, Lang, Route, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.trace import StageSpan, Trace
from codemix.domain.transcript import Transcript
from codemix.services.pipeline.pipeline import Pipeline, PipelineResult
from codemix.services.pipeline.traffic_log import (
    TrafficLog,
    TrafficObserver,
    config_version,
    record_from_result,
)

SR = 16_000


def _pipeline(repo_root: Path) -> Pipeline:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    return Pipeline.from_config(cfg, repo_root / "scenarios")


def test_record_from_stub_pipeline(repo_root: Path) -> None:
    result = _pipeline(repo_root).run(np.zeros(2 * SR, np.float32), SR, session_id="call-1")
    rec = record_from_result(result, "call-1", "stub", audio_ref="audio/call-1/0.wav")

    assert rec.session_id == "call-1" and rec.config_name == "stub"
    assert rec.trace_id == result.trace.trace_id
    assert rec.transcript == result.transcript and rec.reply == result.reply
    assert set(rec.stage_ms) == {s.stage for s in result.trace.spans}
    assert rec.latency_ms == sum(s.ms for s in result.trace.spans)
    assert rec.cold and rec.route is Route.SMALL
    assert rec.config_version == config_version(result.trace) != ""
    assert rec.audio_ref == "audio/call-1/0.wav"
    assert not rec.flags.handoff and not rec.flags.guard_triggered


def _result(
    *spans: StageSpan, transcript: Transcript | None = None, reply: AgentReply | None = None
) -> PipelineResult:
    return PipelineResult(
        audio=np.zeros(10, np.float32),
        sample_rate=SR,
        transcript=transcript,
        reply=reply or AgentReply(text="Ji."),
        trace=Trace(trace_id="t1", spans=spans),
    )


def test_flags_and_route_from_spans() -> None:
    low = Transcript(text="kal", confidence=0.3, audio_ms=500, lang_tags=(Lang.TE_EN,))
    result = _result(
        StageSpan(stage=StageName.ROUTE, ms=1.0, attributes={"route": "large"}),
        StageSpan(stage=StageName.LLM, ms=300.0, model_version="qwen:7b"),
        StageSpan(stage=StageName.LLM, ms=200.0, model_version="qwen:7b"),
        StageSpan(stage=StageName.GUARD, ms=2.0, attributes={"triggered": True}),
        transcript=low,
        reply=AgentReply(text="Connecting.", action=Action.ESCALATE_HUMAN),
    )
    rec = record_from_result(result, "s", "routed")
    assert rec.route is Route.LARGE
    assert rec.stage_ms[StageName.LLM] == 500.0  # a cascade retry adds up
    assert rec.lang is Lang.TE_EN
    assert rec.flags.low_confidence and rec.flags.guard_triggered and rec.flags.handoff


def test_the_last_route_decision_wins() -> None:
    # The router said clarify; the fallback cap then handed the turn to a human.
    result = _result(
        StageSpan(stage=StageName.ROUTE, ms=1.0, attributes={"route": "clarify"}),
        StageSpan(stage=StageName.ROUTE, ms=0.0, attributes={"route": "human"}),
        transcript=Transcript(text="kal", confidence=0.3, audio_ms=500),
        reply=AgentReply(text="Connecting.", action=Action.ESCALATE_HUMAN),
    )
    rec = record_from_result(result, "s", "routed")
    assert rec.route is Route.HUMAN and rec.flags.handoff


def test_route_fallbacks() -> None:
    assert record_from_result(_result(), "s", "c").route is Route.CLARIFY
    handoff = _result(
        transcript=Transcript(text="police", confidence=0.9, audio_ms=1),
        reply=AgentReply(text="Connecting.", action=Action.ESCALATE_HUMAN),
    )
    assert record_from_result(handoff, "s", "c").route is Route.HUMAN


def test_append_and_read_tolerates_a_torn_last_line(tmp_path: Path, repo_root: Path) -> None:
    pipeline = _pipeline(repo_root)
    log = TrafficLog(tmp_path / "traffic" / "log.jsonl")
    for i in range(3):
        result = pipeline.run(np.zeros(SR, np.float32), SR, session_id="call-1")
        log.append(record_from_result(result, "call-1", "stub", audio_ref=f"a/{i}.wav"))
    with log.path.open("a", encoding="utf-8") as f:
        f.write('{"session_id": "call-1", "conf')  # server killed mid-write
    records = log.read()
    assert [r.audio_ref for r in records] == ["a/0.wav", "a/1.wav", "a/2.wav"]
    lines = log.path.read_text(encoding="utf-8").splitlines()[:3]
    # Audio by reference, never inline: 1 s of 16 kHz PCM16 as base64 would be ~43k chars.
    assert max(len(line) for line in lines) < 8000
    assert all(r.trace is not None and r.trace.spans for r in records)  # the full trace is kept


def test_observer_logs_each_finished_turn(repo_root: Path, tmp_path: Path) -> None:
    log = TrafficLog(tmp_path / "log.jsonl")
    pipeline = _pipeline(repo_root)
    pipeline.observers = (TrafficObserver(log, "stub"),)
    results = [pipeline.run(np.zeros(SR, np.float32), SR, session_id="call-2") for _ in range(2)]
    records = log.read()
    assert [r.trace_id for r in records] == [r.trace.trace_id for r in results]
    assert {(r.session_id, r.config_name) for r in records} == {("call-2", "stub")}


def test_missing_log_reads_empty(tmp_path: Path) -> None:
    assert TrafficLog(tmp_path / "none.jsonl").read() == []


def test_config_version_tracks_model_versions(repo_root: Path) -> None:
    result = _pipeline(repo_root).run(np.zeros(SR, np.float32), SR, session_id="x")
    bumped = replace(
        result,
        trace=result.trace.model_copy(
            update={
                "spans": tuple(
                    s.model_copy(update={"model_version": "whisper:small+lora-v2"})
                    if s.stage is StageName.ASR
                    else s
                    for s in result.trace.spans
                )
            }
        ),
    )
    assert config_version(bumped.trace) != config_version(result.trace)


def test_typed_turns_run_the_pipeline_without_vad_and_asr(repo_root: Path, tmp_path: Path) -> None:
    log = TrafficLog(tmp_path / "log.jsonl")
    pipeline = _pipeline(repo_root)
    pipeline.observers = (TrafficObserver(log, "stub"),)
    result = pipeline.run_text("  Kal   tak pay kar dunga ", session_id="typed")
    stages = [s.stage for s in result.trace.spans]
    assert StageName.VAD not in stages and StageName.ASR not in stages
    assert stages[0] is StageName.LID and stages[-1] is StageName.TTS
    assert result.transcript is not None and result.transcript.text == "kal tak pay kar dunga"
    assert result.audio.size > 0 and len(log.read()) == 1  # observers see typed turns too
    assert log.read()[0].lang is not None  # from the LID stage: typed text has no ASR tags
    assert pipeline.run_text("   ", session_id="typed").transcript is None  # nothing said
