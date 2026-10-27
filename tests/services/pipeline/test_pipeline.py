from pathlib import Path

import numpy as np

from codemix.config.loader import load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.domain.enums import Action, Lang, Route, StageName
from codemix.services.dialogue.canned import CLARIFY_REPLY
from codemix.services.pipeline.pipeline import Pipeline
from codemix.services.routing.responder import RoutedResponder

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
    assert stages == [
        StageName.VAD,
        StageName.ASR,
        StageName.LID,
        StageName.RAG,
        StageName.ROUTE,
        StageName.LLM,
        StageName.GUARD,
        StageName.TTS,
    ]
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


def _config(repo_root: Path, **update: object) -> PipelineConfig:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    return PipelineConfig.model_validate({**cfg.model_dump(), **update})


def test_routed_pipeline_records_the_route_decision(repo_root: Path) -> None:
    pipeline = _pipeline(repo_root)
    responder = pipeline.dialogue.responder
    assert isinstance(responder, RoutedResponder)
    result = pipeline.run(np.zeros(SR, dtype=np.float32), SR, session_id="call-3")
    route = result.trace.span(StageName.ROUTE)
    guard = result.trace.span(StageName.GUARD)
    assert route is not None and route.attributes["route"] == Route.SMALL.value
    assert route.attributes["router"] == "rules"
    assert guard is not None and guard.attributes["n_violations"] == 0
    assert responder.last_decision is not None and responder.last_decision.route is Route.SMALL


def test_always_small_keeps_the_plain_responder(repo_root: Path) -> None:
    pipeline = Pipeline.from_config(
        _config(repo_root, routing={"kind": "always_small"}), repo_root / "scenarios"
    )
    assert not isinstance(pipeline.dialogue.responder, RoutedResponder)
    result = pipeline.run(np.zeros(SR, dtype=np.float32), SR, session_id="call-4")
    stages = [s.stage for s in result.trace.spans]
    assert StageName.ROUTE not in stages and StageName.GUARD not in stages
    assert StageName.LID in stages


def test_language_router_switches_the_call_language(repo_root: Path) -> None:
    cfg = _config(repo_root, asr={"kind": "stub", "text": "nenu repu EMI kattesanu andi"})
    pipeline = Pipeline.from_config(cfg, repo_root / "scenarios")
    audio = np.zeros(SR, dtype=np.float32)
    first = pipeline.run(audio, SR, session_id="call-5")
    lid = first.trace.span(StageName.LID)
    assert lid is not None and lid.attributes["lang"] == Lang.HI_EN.value
    pipeline.run(audio, SR, session_id="call-5")
    state = pipeline.dialogue.session("call-5")
    assert state.lang is Lang.TE_EN
    assert state.turns[-2].lang is Lang.TE_EN  # the caller turn is recorded in Telugu-English
    assert pipeline.dialogue.session("other").lang is Lang.HI_EN


def test_an_explicit_language_default_starts_new_calls(repo_root: Path) -> None:
    routing = {"kind": "always_small", "language": {"default": "te-en"}}
    cfg = _config(repo_root, routing=routing)  # the scenario itself defaults to hi-en
    pipeline = Pipeline.from_config(cfg, repo_root / "scenarios")
    result = pipeline.run_text("haan ok", session_id="call-te")
    lid = result.trace.span(StageName.LID)
    assert lid is not None and lid.attributes["lang"] == Lang.TE_EN.value
    assert pipeline.dialogue.session("call-te").lang is Lang.TE_EN  # so TTS speaks Telugu
    implicit = Pipeline.from_config(_config(repo_root), repo_root / "scenarios")
    assert implicit.run_text("haan ok", session_id="c").trace.span(StageName.LID) is not None
    assert implicit.dialogue.session("c").lang is Lang.HI_EN  # no explicit default: scenario's
