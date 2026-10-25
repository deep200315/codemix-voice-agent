"""VAD → ASR → normalize → dialogue (RAG + LLM) → TTS, with every stage traced (Task 8).

Language ID, turn routing and the policy guard (lid / route / guard spans) arrive in
Task 13; routing slots in as a `Responder` on the dialogue manager.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from codemix.components.factory import PipelineComponents, build_pipeline_components
from codemix.config.loader import load_scenario
from codemix.config.pipeline import PipelineConfig
from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import StageName
from codemix.domain.reply import AgentReply
from codemix.domain.speech import SpeechSegment
from codemix.domain.trace import Trace
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.canned import CLARIFY_REPLY
from codemix.services.dialogue.manager import DialogueManager
from codemix.services.dialogue.responder import Responder
from codemix.services.pipeline.observers import PipelineObserver
from codemix.services.pipeline.tracer import Tracer
from codemix.services.pipeline.versions import stage_versions
from codemix.text.normalize import normalize

DEFAULT_K = 4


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
    ) -> None:
        self.observers = tuple(observers)
        self.components = components
        self.scenario = scenario
        self.tracer = tracer or Tracer()
        self.dialogue = DialogueManager(
            scenario, components.llm_small, components.retriever, k=k, responder=responder
        )

    @classmethod
    def from_config(
        cls, cfg: PipelineConfig, scenarios_dir: str | Path = "scenarios"
    ) -> "Pipeline":
        """Build every stage from config and load the scenario pack it names."""
        return cls(
            build_pipeline_components(cfg),
            load_scenario(cfg.scenario, scenarios_dir),
            tracer=Tracer(stage_versions(cfg)),
            k=getattr(cfg.retriever, "k", DEFAULT_K),
        )

    def run(self, audio: np.ndarray, sr: int, *, session_id: str) -> PipelineResult:
        """One caller utterance in, the spoken agent reply out."""
        parts = self.components
        rec = self.tracer.trace()
        with rec.stage(StageName.VAD) as span:
            segments = parts.vad.detect(audio, sr)
            span.set("n_segments", len(segments))

        transcript: Transcript | None = None
        if not segments:
            reply = CLARIFY_REPLY
        else:
            with rec.stage(StageName.ASR) as span:
                transcript = parts.asr.transcribe(_speech_span(audio, sr, segments), sr)
                span.set("confidence", transcript.confidence)
                span.set("audio_ms", transcript.audio_ms)
            transcript = transcript.model_copy(update={"text": normalize(transcript.text)})
            reply = self.dialogue.step(session_id, transcript, timer=rec.stage)

        lang = self.dialogue.session(session_id).lang
        with rec.stage(StageName.TTS) as span:
            out = parts.tts.speak(reply.text, reply.emotion, lang)
            span.set("emotion", str(reply.emotion))
            span.set("audio_s", out.shape[-1] / parts.tts.sample_rate)
        result = PipelineResult(out, parts.tts.sample_rate, transcript, reply, rec.build())
        for observer in self.observers:
            observer.on_result(result, session_id=session_id)
        return result
