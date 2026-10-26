from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.domain.enums import Emotion, Lang
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.evals.agent.agent import AgentTurn
from codemix.evals.agent.runner_audio import ASR_SR, AudioChannel
from codemix.evals.agent.runner_text import run_case, run_suite
from codemix.evals.agent.simulator import ScriptedCaller, caller_factory

Make = Callable[..., Any]


class ToneTTS:
    """One 300 ms tone per word, at 24 kHz."""

    sample_rate = 24_000

    def __init__(self) -> None:
        self.calls: list[tuple[str, Emotion, Lang]] = []

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        self.calls.append((text, emotion, lang))
        t = np.arange(int(0.3 * self.sample_rate * len(text.split()))) / self.sample_rate
        return (0.3 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)


class RecordingASR:
    """Hears the audio and 'transcribes' it with a canned, un-normalized text."""

    def __init__(self, text: str = "Kal ₹2,000 de DOONGA") -> None:
        self.text = text
        self.audio: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        assert sr == ASR_SR
        self.audio.append(audio)
        return Transcript(text=self.text, confidence=0.42, audio_ms=1000 * audio.size // sr)


class TranscriptAgentSpy:
    def __init__(self) -> None:
        self.heard: list[Transcript] = []

    def respond(self, session_id: str, caller_text: str) -> AgentTurn:  # pragma: no cover
        raise AssertionError("audio mode should pass the full transcript")

    def respond_transcript(self, session_id: str, transcript: Transcript) -> AgentTurn:
        self.heard.append(transcript)
        return AgentTurn(reply=AgentReply(text="Ji, theek hai."), route="small")


def test_caller_line_goes_through_tts_phone_line_and_asr(make_case: Make) -> None:
    tts, asr = ToneTTS(), RecordingASR()
    channel = AudioChannel(tts, asr, snr_db=10.0)
    case = make_case(persona={"mix": "tenglish"})
    heard = channel.transmit("salary inka raaledu andi", case=case, turn=1)
    assert tts.calls == [("salary inka raaledu andi", Emotion.NEUTRAL, Lang.TE_EN)]
    assert heard.text == "kal 2000 rupees de doonga"  # post-ASR normalization
    assert heard.confidence == 0.42
    assert asr.audio[0].size == pytest.approx(4 * 0.3 * ASR_SR, rel=0.01)
    again = AudioChannel(ToneTTS(), RecordingASR(), snr_db=10.0)
    again.transmit("salary inka raaledu andi", case=case, turn=1)
    assert np.array_equal(asr.audio[0], again.asr.audio[0])  # type: ignore[attr-defined]


def test_silence_and_noise_markers(make_case: Make) -> None:
    tts, asr = ToneTTS(), RecordingASR("")
    channel = AudioChannel(tts, asr)
    channel.transmit("[silence]", case=make_case(), turn=1)
    channel.transmit("[noise]", case=make_case(), turn=2)
    silence, noise = asr.audio
    assert tts.calls == []
    assert np.max(np.abs(silence)) < 1e-3
    assert np.sqrt(np.mean(noise**2)) > 0.005


def test_audio_run_keeps_asr_confidence(make_case: Make) -> None:
    agent = TranscriptAgentSpy()
    channel = AudioChannel(ToneTTS(), RecordingASR("hello"))
    conv = run_case(agent, ScriptedCaller(["hello?", "ok [END]"]), make_case(), channel=channel)
    assert conv.mode == "audio" and conv.n_turns == 2
    assert [ex.asr_confidence for ex in conv.exchanges] == [0.42, 0.42]
    assert [ex.heard for ex in conv.exchanges] == ["hello", "hello"]
    assert agent.heard[0].confidence == 0.42


def test_run_suite_in_audio_mode(write_suite: Callable[[str], Path], fake_agent: Any) -> None:
    path = write_suite(
        "- id: a\n  persona: {mix: hinglish, mood: calm}\n  goal: g\n"
        "  script: ['haan ji bolo', 'kal pay karunga [END]']\n"
    )
    channel = AudioChannel(ToneTTS(), RecordingASR("kal pay karunga"))
    report = run_suite(path, fake_agent(), caller_factory(None), mode="audio", channel=channel)
    assert report.mode == "audio" and report.results[0].turns == 2
    with pytest.raises(ValueError, match="mode='text' but the channel is 'audio'"):
        run_suite(path, fake_agent(), caller_factory(None), channel=channel)
