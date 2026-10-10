"""Per-stage configs. Each stage is a discriminated union on `kind` (plan.md §2.5)."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from codemix.config.base import ConfigModel
from codemix.domain.enums import Emotion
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


class StubASRConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    text: str = "sir meri salary late aayi hai"
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class WhisperASRConfig(ConfigModel):
    kind: Literal["whisper"] = "whisper"
    model: str = "openai/whisper-small"
    adapter: str | None = Field(default=None, description="Registry ref or HF Hub id of a LoRA")
    compute_type: Literal["int8", "float16", "float32"] = "int8"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    beam_size: int = Field(default=1, ge=1)


ASRConfig = Annotated[StubASRConfig | WhisperASRConfig, Field(discriminator="kind")]

# --- LLM ---------------------------------------------------------------------------------


class StubLLMConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    reply: AgentReply = AgentReply(
        text="Ji, main samajh sakta hoon. Aap kab tak pay kar payenge?",
        emotion=Emotion.EMPATHETIC,
    )


class QwenLLMConfig(ConfigModel):
    kind: Literal["qwen"] = "qwen"
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    adapter: str | None = None
    load_in_4bit: bool = False
    max_new_tokens: int = Field(default=96, ge=1)
    temperature: float = Field(default=0.3, ge=0.0)


class RemoteLLMConfig(ConfigModel):
    kind: Literal["remote"] = "remote"
    model: str
    base_url: str | None = None
    max_new_tokens: int = Field(default=96, ge=1)
    temperature: float = Field(default=0.3, ge=0.0)


LLMConfig = Annotated[StubLLMConfig | QwenLLMConfig | RemoteLLMConfig, Field(discriminator="kind")]


class LLMRoutesConfig(ConfigModel):
    small: LLMConfig
    large: LLMConfig | None = None


# --- Retrieval ---------------------------------------------------------------------------


class NoRetrieverConfig(ConfigModel):
    kind: Literal["none"] = "none"


class StubRetrieverConfig(ConfigModel):
    kind: Literal["stub"] = "stub"
    chunks: tuple[Chunk, ...] = ()


class FaissRetrieverConfig(ConfigModel):
    kind: Literal["faiss"] = "faiss"
    embedder: str = "BAAI/bge-m3"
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


TTSConfig = Annotated[StubTTSConfig | ParlerTTSConfig, Field(discriminator="kind")]
