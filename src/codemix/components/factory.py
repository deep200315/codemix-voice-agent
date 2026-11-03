"""Builds stage implementations from config.

The registry maps (stage, kind) to an import path so heavy dependencies (torch, faiss, ...)
are imported only when that component is actually built.
"""

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Literal, cast

from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import ASRConfig, LLMConfig, RetrieverConfig, TTSConfig, VADConfig
from codemix.interfaces.asr import ASR
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.interfaces.tts import TTS
from codemix.interfaces.vad import VAD

Stage = Literal["vad", "asr", "llm", "retriever", "tts"]


@dataclass(frozen=True)
class _Entry:
    target: str  # "module:Class"
    task: str  # owning task in plan.md §11, for helpful errors
    extra: str | None = None  # pip extra that provides its dependencies


_REGISTRY: dict[tuple[Stage, str], _Entry] = {
    ("vad", "stub"): _Entry("codemix.components.stubs.vad:StubVAD", "Task 1"),
    ("vad", "silero"): _Entry("codemix.components.vad.silero:SileroVAD", "Task 8", "asr"),
    ("asr", "stub"): _Entry("codemix.components.stubs.asr:StubASR", "Task 1"),
    ("asr", "whisper"): _Entry("codemix.components.asr.whisper:WhisperASR", "Task 3", "asr"),
    ("asr", "mlx_whisper"): _Entry(
        "codemix.components.asr.mlx_whisper:MlxWhisperASR", "Task 3", "asr-mlx"
    ),
    ("asr", "hf_whisper"): _Entry(
        "codemix.components.asr.hf_whisper:HfWhisperASR", "Task 10", "asr"
    ),
    ("asr", "deepgram"): _Entry(
        "codemix.components.asr.deepgram:DeepgramASR", "Deepgram cloud stages"
    ),
    ("llm", "stub"): _Entry("codemix.components.stubs.llm:StubLLM", "Task 1"),
    ("llm", "qwen"): _Entry("codemix.components.llm.qwen:QwenLLM", "Task 5", "llm"),
    ("llm", "remote"): _Entry("codemix.components.llm.remote:RemoteLLM", "Task 5"),
    ("llm", "mlx"): _Entry("codemix.components.llm.mlx:MlxLLM", "Task 5", "llm-mlx"),
    ("retriever", "none"): _Entry("codemix.components.stubs.retriever:NullRetriever", "Task 1"),
    ("retriever", "stub"): _Entry("codemix.components.stubs.retriever:StubRetriever", "Task 1"),
    ("retriever", "faiss"): _Entry(
        "codemix.components.rag.faiss_retriever:FaissRetriever", "Task 6", "rag"
    ),
    ("tts", "stub"): _Entry("codemix.components.stubs.tts:StubTTS", "Task 1"),
    ("tts", "parler"): _Entry("codemix.components.tts.parler:ParlerTTS", "Task 7", "tts"),
    ("tts", "indicf5"): _Entry("codemix.components.tts.indicf5:IndicF5TTS", "Task 7", "tts-f5"),
    ("tts", "say"): _Entry("codemix.components.tts.say:SayTTS", "Task 7"),
    ("tts", "remote"): _Entry("codemix.components.tts.remote:RemoteTTS", "Task 7"),
    # The websocket transport needs [cloud] (websockets), imported only when it connects.
    ("tts", "deepgram"): _Entry(
        "codemix.components.tts.deepgram:DeepgramTTS", "Deepgram cloud stages", "cloud"
    ),
}


class ComponentUnavailableError(RuntimeError):
    """The configured component is unknown, not implemented yet, or missing its extra."""


def register(
    stage: Stage, kind: str, target: str, *, task: str = "", extra: str | None = None
) -> None:
    """Register an extra component (e.g. from a plugin or a test)."""
    _REGISTRY[(stage, kind)] = _Entry(target, task, extra)


def build(stage: Stage, cfg: Any) -> Any:
    kind: str = cfg.kind
    entry = _REGISTRY.get((stage, kind))
    if entry is None:
        known = sorted(k for s, k in _REGISTRY if s == stage)
        raise ComponentUnavailableError(f"unknown {stage} kind {kind!r}; known: {known}")
    module_name, _, cls_name = entry.target.partition(":")
    try:
        cls = getattr(import_module(module_name), cls_name)
    except (ImportError, AttributeError) as e:
        hint = f"; install with `pip install -e '.[{entry.extra}]'`" if entry.extra else ""
        raise ComponentUnavailableError(
            f"{stage} kind {kind!r} ({entry.target}) is unavailable: {e}. "
            f"It is implemented in {entry.task}{hint}"
        ) from e
    return cls(cfg)


def build_vad(cfg: VADConfig) -> VAD:
    return cast(VAD, build("vad", cfg))


def build_asr(cfg: ASRConfig) -> ASR:
    return cast(ASR, build("asr", cfg))


def build_llm(cfg: LLMConfig) -> LLM:
    return cast(LLM, build("llm", cfg))


def build_retriever(cfg: RetrieverConfig) -> Retriever:
    return cast(Retriever, build("retriever", cfg))


def build_tts(cfg: TTSConfig) -> TTS:
    return cast(TTS, build("tts", cfg))


@dataclass(frozen=True)
class PipelineComponents:
    vad: VAD
    asr: ASR
    llm_small: LLM
    llm_large: LLM | None
    retriever: Retriever
    tts: TTS


def build_pipeline_components(cfg: PipelineConfig) -> PipelineComponents:
    return PipelineComponents(
        vad=build_vad(cfg.vad),
        asr=build_asr(cfg.asr),
        llm_small=build_llm(cfg.llm.small),
        llm_large=build_llm(cfg.llm.large) if cfg.llm.large else None,
        retriever=build_retriever(cfg.retriever),
        tts=build_tts(cfg.tts),
    )
