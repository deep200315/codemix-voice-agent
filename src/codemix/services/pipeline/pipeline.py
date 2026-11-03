"""VAD → ASR → normalize → dialogue (RAG + LLM) → TTS, with every stage traced (Task 8).

Task 13 adds a `lid` span (sticky per-call language router; it sets the session language
the LLM replies in and TTS speaks) and, unless `routing.kind` is `always_small`, a routed
`Responder` that records `route` and `guard` spans alongside `rag` and `llm`
(`small_guarded` gets one with the small model in both slots).

A caller may pass `events` (`PipelineEvents`) to hear the transcript, the reply and each
synthesized sentence as they happen; TTS runs sentence by sentence (`stream_speech`), and the
TTS span records `first_audio_ms`, the wait for the first of them.

A turn with no speech is answered "please say that again" by the dialogue manager
(`DialogueManager.no_speech`), which counts it toward the fallback cap
(`routing.max_consecutive_fallbacks`) like every other clarify / rephrase reply.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from codemix.components.factory import PipelineComponents, build_pipeline_components
from codemix.components.tts.streaming import stream_speech
from codemix.config.loader import load_scenario
from codemix.config.pipeline import PipelineConfig
from codemix.config.routing import DEFAULT_MAX_FALLBACKS, LanguageRouterConfig
from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import Lang, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.speech import SpeechSegment
from codemix.domain.trace import Trace
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.manager import DialogueManager
from codemix.services.dialogue.responder import Responder
from codemix.services.dialogue.retrieval_query import DEFAULT_K
from codemix.services.pipeline.events import NullEvents, PipelineEvents
from codemix.services.pipeline.observers import PipelineObserver
from codemix.services.pipeline.tracer import SpanHandle, Tracer, TraceRecorder
from codemix.services.pipeline.versions import stage_versions
from codemix.services.routing.language_router import LanguageRouter
from codemix.services.routing.wiring import build_routed_responder
from codemix.text.normalize import normalize
from codemix.text.romanize import has_native_script, romanize


@dataclass(frozen=True)
class PipelineResult:
    audio: np.ndarray
    sample_rate: int
    transcript: Transcript | None  # None when VAD found no speech
    reply: AgentReply
    trace: Trace


def _speech_span(audio: np.ndarray, sr: int, segments: list[SpeechSegment]) -> np.ndarray:
    start = segments[0].start_ms * sr // 1000
    end = segments[-1].end_ms * sr // 1000
    return audio[..., start:end]


class Pipeline:
    def __init__(
        self,
        components: PipelineComponents,
        scenario: ScenarioConfig,
        *,
        tracer: Tracer | None = None,
        responder: Responder | None = None,
        k: int = DEFAULT_K,
        observers: Sequence[PipelineObserver] = (),
        language: LanguageRouterConfig | None = None,
        max_fallbacks: int | None = DEFAULT_MAX_FALLBACKS,
    ) -> None:
        self.observers = tuple(observers)
        self.components = components
        self.scenario = scenario
        self.tracer = tracer or Tracer()
        self.dialogue = DialogueManager(
            scenario,
            components.llm_small,
            components.retriever,
            k=k,
            responder=responder,
            max_fallbacks=max_fallbacks,
        )
        self.language = language or LanguageRouterConfig()
        self._languages: dict[str, LanguageRouter] = {}  # one sticky router per call

    @classmethod
    def from_config(
        cls, cfg: PipelineConfig, scenarios_dir: str | Path = "scenarios"
    ) -> "Pipeline":
        """Build every stage from config and load the scenario pack it names."""
        components = build_pipeline_components(cfg)
        scenario = load_scenario(cfg.scenario, scenarios_dir)
        k = getattr(cfg.retriever, "k", DEFAULT_K)
        return cls(
            components,
            scenario,
            tracer=Tracer(stage_versions(cfg)),
            k=k,
            responder=build_routed_responder(cfg.routing, components, scenario, k=k),
            language=cfg.routing.language,
            max_fallbacks=cfg.routing.max_consecutive_fallbacks,
        )

    def _update_language(self, session_id: str, transcript: Transcript) -> Lang:
        """Fold this turn into the call's language router and store the result on the session.

        A new call starts in `routing.language.default` when the config sets it explicitly
        (e.g. Telugu for a Telugu demo), else in the scenario's language.
        """
        state = self.dialogue.session(session_id)
        initial = state.lang
        if not state.turns and "default" in self.language.model_fields_set:
            initial = self.language.default
        router = self._languages.setdefault(
            session_id, LanguageRouter(self.language, initial=initial)
        )
        lang = router.update(transcript)
        if lang is not state.lang:
            self.dialogue.store.put(state.model_copy(update={"lang": lang}))
        return lang

    def run(
        self,
        audio: np.ndarray,
        sr: int,
        *,
        session_id: str,
        events: PipelineEvents | None = None,
    ) -> PipelineResult:
        """One caller utterance in, the spoken agent reply out; `events` hears it as it forms."""
        parts = self.components
        rec = self.tracer.trace()
        with rec.stage(StageName.VAD) as span:
            segments = parts.vad.detect(audio, sr)
            span.set("n_segments", len(segments))

        transcript: Transcript | None = None
        if segments:
            with rec.stage(StageName.ASR) as span:
                transcript = parts.asr.transcribe(_speech_span(audio, sr, segments), sr)
                span.set("confidence", transcript.confidence)
                span.set("audio_ms", transcript.audio_ms)
        return self._answer(rec, transcript, session_id, events)

    def run_text(
        self, text: str, *, session_id: str, events: PipelineEvents | None = None
    ) -> PipelineResult:
        """A typed caller turn: the same pipeline without VAD and ASR (demo text box, debugging).

        The text is taken as a certain transcript (confidence 1.0), so it never clarifies on
        ASR confidence; LID, the dialogue stack, the guard and TTS all run as for speech.
        """
        transcript = Transcript(text=text, confidence=1.0, audio_ms=0) if text.strip() else None
        return self._answer(self.tracer.trace(), transcript, session_id, events)

    def _answer(
        self,
        rec: TraceRecorder,
        transcript: Transcript | None,
        session_id: str,
        events: PipelineEvents | None,
    ) -> PipelineResult:
        """Everything after ASR: normalize, LID, dialogue (or clarify on no speech), TTS."""
        parts = self.components
        if events is None:
            events = NullEvents()
        if transcript is None:
            events.on_transcript(None)
            reply = self.dialogue.no_speech(session_id, timer=rec.stage)
        else:
            transcript = transcript.model_copy(update={"text": normalize(transcript.text)})
            events.on_transcript(transcript)
            with rec.stage(StageName.LID) as span:
                span.set("lang", self._update_language(session_id, transcript).value)
                # The dialogue manager romanizes native-script turns before the model sees
                # them; the span keeps what the model read next to what Whisper heard.
                if romanized := has_native_script(transcript.text):
                    span.set("model_text", romanize(transcript.text))
                span.set("romanized", romanized)
            reply = self.dialogue.step(session_id, transcript, timer=rec.stage)
        events.on_reply(reply)

        lang = self.dialogue.session(session_id).lang
        with rec.stage(StageName.TTS) as span:
            out = self._speak(reply, lang, span, events)
            span.set("emotion", str(reply.emotion))
            span.set("audio_s", out.shape[-1] / parts.tts.sample_rate)
        result = PipelineResult(out, parts.tts.sample_rate, transcript, reply, rec.build())
        for observer in self.observers:
            observer.on_result(result, session_id=session_id)
        return result

    def _speak(
        self, reply: AgentReply, lang: Lang, span: SpanHandle, events: PipelineEvents
    ) -> np.ndarray:
        """Synthesize sentence by sentence, handing each to `events`; the whole reply comes back.

        `first_audio_ms` on the TTS span is the wait for the first sentence; it stays unset
        when the reply produced no audio. Empty chunks are dropped rather than announced.
        """
        tts = self.components.tts
        chunks: list[np.ndarray] = []
        for chunk in stream_speech(tts, reply.text, reply.emotion, lang):
            if chunk.size == 0:
                continue
            if not chunks:
                span.set("first_audio_ms", span.elapsed_ms())
            chunks.append(chunk)
            events.on_audio(chunk, tts.sample_rate)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
