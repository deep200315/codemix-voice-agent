from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from codemix.config.loader import load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.domain.enums import Action, Emotion, Lang, Route, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.canned import CLARIFY_REPLY, clarify_reply
from codemix.services.pipeline.events import NullEvents, PipelineEvents
from codemix.services.pipeline.pipeline import Pipeline
from codemix.services.routing.responder import RoutedResponder

SR = 16_000


class RecordingEvents:
    """Keeps every callback, in order, as (kind, payload)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def on_transcript(self, transcript: Transcript | None) -> None:
        self.calls.append(("transcript", transcript))

    def on_reply(self, reply: AgentReply) -> None:
        self.calls.append(("reply", reply))

    def on_audio(self, chunk: np.ndarray, sample_rate: int) -> None:
        self.calls.append(("audio", (chunk, sample_rate)))

    @property
    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.calls]

    @property
    def chunks(self) -> list[np.ndarray]:
        return [payload[0] for kind, payload in self.calls if kind == "audio"]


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


def test_native_script_turns_are_romanized_for_the_model_but_logged_as_heard(
    repo_root: Path,
) -> None:
    pipeline = _pipeline(repo_root)
    heard = "హాయండి నా పేరు తనుష, నాకు పేమెంట్ pending లో ఉంది"
    result = pipeline.run_text(heard, session_id="call-te")
    assert result.transcript is not None and result.transcript.text == heard
    lid = result.trace.span(StageName.LID)
    assert lid is not None and lid.attributes["romanized"] is True
    model_text = "haayandi naa peru tanusha, naaku payment pending lo undi"
    assert lid.attributes["model_text"] == model_text  # what the model read, beside what was heard
    assert pipeline.dialogue.session("call-te").turns[0].text == model_text
    latin = pipeline.run_text("salary late aayi hai", session_id="call-hi")
    lid = latin.trace.span(StageName.LID)
    assert lid is not None and lid.attributes["romanized"] is False
    assert "model_text" not in lid.attributes


def test_no_speech_clarifies_without_asr(repo_root: Path) -> None:
    pipeline = _pipeline(repo_root)
    result = pipeline.run(np.zeros(0, dtype=np.float32), SR, session_id="call-2")
    assert result.transcript is None
    assert result.reply == CLARIFY_REPLY
    assert [s.stage for s in result.trace.spans] == [StageName.VAD, StageName.TTS]
    assert result.audio.size > 0
    assert pipeline.dialogue.session("call-2").turns == ()


def test_events_hear_transcript_then_reply_then_each_sentence(repo_root: Path) -> None:
    pipeline = _pipeline(repo_root)
    events = RecordingEvents()
    assert isinstance(events, PipelineEvents) and isinstance(NullEvents(), PipelineEvents)
    result = pipeline.run(np.zeros(SR, dtype=np.float32), SR, session_id="ev-1", events=events)

    assert events.kinds == ["transcript", "reply", "audio", "audio"]  # a two-sentence reply
    assert events.calls[0][1] == result.transcript  # normalized, as in the result
    assert events.calls[1][1] == result.reply
    assert {payload[1] for kind, payload in events.calls if kind == "audio"} == {result.sample_rate}
    assert np.array_equal(np.concatenate(events.chunks), result.audio)
    assert [c.size for c in events.chunks] == [int(24_000 * 0.3 * n) for n in (5, 6)]
    tts = result.trace.span(StageName.TTS)
    assert tts is not None and 0.0 <= float(tts.attributes["first_audio_ms"]) <= tts.ms

    typed = RecordingEvents()
    pipeline.run_text("kal tak", session_id="ev-1", events=typed)
    assert typed.kinds[:2] == ["transcript", "reply"] and "audio" in typed.kinds
    quiet = RecordingEvents()
    silent = pipeline.run(np.zeros(0, dtype=np.float32), SR, session_id="ev-2", events=quiet)
    assert quiet.calls[:2] == [("transcript", None), ("reply", CLARIFY_REPLY)]
    assert np.array_equal(np.concatenate(quiet.chunks), silent.audio)


def test_a_voice_without_speak_stream_is_heard_as_one_chunk(repo_root: Path) -> None:
    class SpeakOnly:
        sample_rate = 8_000

        def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
            return np.ones(800, dtype=np.float32)

    base = _pipeline(repo_root)
    pipeline = Pipeline(replace(base.components, tts=SpeakOnly()), base.scenario)
    events = RecordingEvents()
    result = pipeline.run_text("kal tak", session_id="s", events=events)
    assert events.kinds == ["transcript", "reply", "audio"]
    assert result.audio.size == 800 and result.sample_rate == 8_000
    tts = result.trace.span(StageName.TTS)
    assert tts is not None and "first_audio_ms" in tts.attributes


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


def test_a_telugu_call_with_no_speech_is_asked_to_repeat_in_tenglish(repo_root: Path) -> None:
    routing = {"kind": "always_small", "language": {"default": "te-en"}}
    pipeline = Pipeline.from_config(_config(repo_root, routing=routing), repo_root / "scenarios")
    pipeline.run_text("namaskaram andi", session_id="call-te")  # the call is now Telugu
    result = pipeline.run(np.zeros(0, dtype=np.float32), SR, session_id="call-te")
    assert result.transcript is None
    assert result.reply == clarify_reply(Lang.TE_EN) != CLARIFY_REPLY
    assert "andi" in result.reply.text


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


def test_silence_twice_then_an_unclear_turn_hands_off(repo_root: Path) -> None:
    # Two silences (no speech) and a low-confidence turn are three "say that again" in a row.
    cfg = _config(repo_root, asr={"kind": "stub", "text": "kal ... payment", "confidence": 0.3})
    pipeline = Pipeline.from_config(cfg, repo_root / "scenarios")
    silence = np.zeros(0, dtype=np.float32)
    for _ in range(2):
        assert pipeline.run(silence, SR, session_id="c").reply == CLARIFY_REPLY
    result = pipeline.run(np.zeros(SR, dtype=np.float32), SR, session_id="c")
    assert result.reply.action is Action.ESCALATE_HUMAN
    route = [s for s in result.trace.spans if s.stage is StageName.ROUTE][-1]
    assert route.attributes["route"] == Route.HUMAN.value
    assert str(route.attributes["reason"]).startswith("fallback_cap:2")
    assert pipeline.dialogue.session("other").fallback_streak == 0


def test_the_routing_config_sets_the_fallback_cap(repo_root: Path) -> None:
    routing = {"kind": "rules", "max_consecutive_fallbacks": None}
    pipeline = Pipeline.from_config(_config(repo_root, routing=routing), repo_root / "scenarios")
    silence = np.zeros(0, dtype=np.float32)
    replies = [pipeline.run(silence, SR, session_id="c").reply for _ in range(4)]
    assert replies == [CLARIFY_REPLY] * 4
    assert pipeline.dialogue.session("c").fallback_streak == 4


def test_the_stub_llm_reports_a_natural_stop(repo_root: Path) -> None:
    result = _pipeline(repo_root).run_text("salary late aayi hai", session_id="c")
    llm = result.trace.span(StageName.LLM)
    assert llm is not None and llm.attributes["finish_reason"] == "stop"
