"""Per-stage configs. Each stage is a discriminated union on `kind` (plan.md §2.5)."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from codemix.config.base import ConfigModel
from codemix.domain.enums import Emotion, Lang
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk

# --- VAD ---------------------------------------------------------------------------------


class StubVADConfig(ConfigModel):
    kind: Literal["stub"] = "stub"


class SileroVADConfig(ConfigModel):
    kind: Literal["silero"] = "silero"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_silence_ms: int = Field(default=500, ge=0)


VADConfig = Annotated[StubVADConfig | SileroVADConfig, Field(discriminator="kind")]

# --- ASR ---------------------------------------------------------------------------------

# Whisper's default fallback: retry at higher temperature when decoding loops or fails.
WHISPER_TEMPERATURES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
# Neither Whisper backend applies a LoRA at load time: the fine-tune is merged and converted.
_ASR_ADAPTER_DOC = "Merged fine-tuned checkpoint (models:/ ref, path or HF id); replaces `model`"


class StubASRConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    text: str = "sir meri salary late aayi hai"
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class WhisperASRConfig(ConfigModel):
    kind: Literal["whisper"] = "whisper"
    model: str = Field(
        default="small", description="faster-whisper size name, CT2 repo id or local path"
    )
    language: str | None = Field(default=None, description="None = Whisper language ID")
    adapter: str | None = Field(default=None, description=_ASR_ADAPTER_DOC)
    compute_type: Literal["int8", "float16", "float32"] = "int8"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    beam_size: int = Field(default=1, ge=1)
    cpu_threads: int = Field(default=0, ge=0, description="0 = CTranslate2 default")
    temperature: float | tuple[float, ...] = WHISPER_TEMPERATURES


class MlxWhisperASRConfig(ConfigModel):
    """Whisper on the Apple GPU (MLX). Greedy decoding only."""

    kind: Literal["mlx_whisper"] = "mlx_whisper"
    model: str = "mlx-community/whisper-small-mlx"
    language: str | None = Field(default=None, description="None = Whisper language ID")
    adapter: str | None = Field(default=None, description=_ASR_ADAPTER_DOC)
    temperature: float | tuple[float, ...] = WHISPER_TEMPERATURES


ASRConfig = Annotated[
    StubASRConfig | WhisperASRConfig | MlxWhisperASRConfig, Field(discriminator="kind")
]

# --- LLM ---------------------------------------------------------------------------------


class StubLLMConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    reply: AgentReply = AgentReply(
        text="Ji, main samajh sakta hoon. Aap kab tak pay kar payenge?",
        emotion=Emotion.EMPATHETIC,
    )


# `scenario` names the scenario pack whose prompt the LLM uses (scenarios/<name>/).
_SCENARIO_FIELD = Field(default="collections", description="scenarios/<name> pack to prompt with")


class QwenLLMConfig(ConfigModel):
    kind: Literal["qwen"] = "qwen"
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    adapter: str | None = None
    load_in_4bit: bool = False
    max_new_tokens: int = Field(default=96, ge=1)
    temperature: float = Field(default=0.3, ge=0.0)
    scenario: str = _SCENARIO_FIELD


class RemoteLLMConfig(ConfigModel):
    """Any OpenAI-compatible chat-completions server: cloud API, exo, llama.cpp, mlx_lm.server."""

    kind: Literal["remote"] = "remote"
    model: str
    base_url: str | None = Field(default=None, description="None = https://api.openai.com/v1")
    max_new_tokens: int = Field(default=96, ge=1)
    temperature: float = Field(default=0.3, ge=0.0)
    scenario: str = _SCENARIO_FIELD
    api_key_env: str | None = Field(
        default=None, description="Env var holding the key; falls back to CODEMIX_LLM_API_KEY"
    )
    timeout_s: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)
    response_format: Literal["none", "json_object", "json_schema"] = Field(
        default="none", description="Server-side JSON mode; not every local server supports it"
    )


class MlxLLMConfig(ConfigModel):
    """Quantized LLM on the Apple GPU via mlx-lm (Mac mode, plan.md §5)."""

    kind: Literal["mlx"] = "mlx"
    model: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    adapter: str | None = Field(default=None, description="Local mlx-lm LoRA adapter directory")
    max_new_tokens: int = Field(default=96, ge=1)
    temperature: float = Field(default=0.3, ge=0.0)
    scenario: str = _SCENARIO_FIELD


LLMConfig = Annotated[
    StubLLMConfig | QwenLLMConfig | RemoteLLMConfig | MlxLLMConfig, Field(discriminator="kind")
]


class LLMRoutesConfig(ConfigModel):
    small: LLMConfig
    large: LLMConfig | None = None


# --- Retrieval ---------------------------------------------------------------------------


class NoRetrieverConfig(ConfigModel):
    kind: Literal["none"] = "none"


class StubRetrieverConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    chunks: tuple[Chunk, ...] = ()


EmbedderKind = Literal["bge_m3", "hashing"]


class FaissRetrieverConfig(ConfigModel):
    """`index_dir` is one built index (see `codemix build-index`).

    By convention that is data/indexes/<scenario>/<embedder_kind>.
    """

    kind: Literal["faiss"] = "faiss"
    embedder: str = "BAAI/bge-m3"
    embedder_kind: EmbedderKind = Field(
        default="bge_m3", description="'hashing' is a model-free embedder for tests and CI"
    )
    index_dir: Path = Path("data/indexes")
    k: int = Field(default=4, ge=1)


RetrieverConfig = Annotated[
    NoRetrieverConfig | StubRetrieverConfig | FaissRetrieverConfig, Field(discriminator="kind")
]

# --- TTS ---------------------------------------------------------------------------------


class StubTTSConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    sample_rate: int = Field(default=24_000, gt=0)


class ParlerTTSConfig(ConfigModel):
    kind: Literal["parler"] = "parler"
    model: str = "ai4bharat/indic-parler-tts"
    styles_path: Path | None = Field(default=None, description="None = fixed baseline description")
    sample_rate: int = Field(default=44_100, gt=0)
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    max_chars_per_chunk: int = Field(default=200, ge=20, description="Parler degrades on long text")
    chunk_silence_ms: int = Field(default=150, ge=0)
    seed: int | None = Field(default=0, description="None = nondeterministic sampling")


class SayTTSConfig(ConfigModel):
    """macOS `say` voices, offline: the baseline TTS alongside Parler (components/tts/say.py)."""

    kind: Literal["say"] = "say"
    voices: dict[Lang, str] = Field(
        default_factory=dict, description="Voice per language; default Lekha (hi-en), Geeta (te-en)"
    )
    prosody_path: Path | None = Field(default=None, description="None = packaged say_prosody.yaml")
    sample_rate: int = Field(default=24_000, gt=0)
    transliterate: bool = Field(
        default=False, description="Write romanized Hindi/Telugu words in native script first"
    )
    rate_scale: float = Field(default=1.0, gt=0.0, description="Multiplies every style's rate")
    sentence_silence_ms: int = Field(default=250, ge=0)


TTSConfig = Annotated[StubTTSConfig | ParlerTTSConfig | SayTTSConfig, Field(discriminator="kind")]
