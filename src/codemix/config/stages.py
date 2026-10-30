"""Per-stage configs. Each stage is a discriminated union on `kind` (plan.md §2.5)."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, field_validator, model_validator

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
# The CT2 and MLX backends can't apply a LoRA at load time: the fine-tune is merged and converted
# (hf_whisper applies it directly).
_ASR_ADAPTER_DOC = "Merged fine-tuned checkpoint (models:/ ref, path or HF id); replaces `model`"
_LOOP_GUARD_DOC = "Collapse repetition loops, cap words per second (components/asr/loop_guard.py)"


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
    loop_guard: bool = Field(default=False, description=_LOOP_GUARD_DOC)


class MlxWhisperASRConfig(ConfigModel):
    """Whisper on the Apple GPU (MLX). Greedy decoding only."""

    kind: Literal["mlx_whisper"] = "mlx_whisper"
    model: str = "mlx-community/whisper-small-mlx"
    language: str | None = Field(default=None, description="None = Whisper language ID")
    adapter: str | None = Field(default=None, description=_ASR_ADAPTER_DOC)
    temperature: float | tuple[float, ...] = WHISPER_TEMPERATURES
    loop_guard: bool = Field(default=False, description=_LOOP_GUARD_DOC)


class HfWhisperASRConfig(ConfigModel):
    """Whisper via transformers on MPS / CUDA / CPU; applies a PEFT LoRA at load time (Task 10).

    At most `tokens_per_s` x clip seconds + `extra_tokens` new tokens are decoded, so a
    repetition loop stops near the length a real transcript could have.
    """

    kind: Literal["hf_whisper"] = "hf_whisper"
    model: str = Field(default="openai/whisper-small", description="HF id or path (or merged)")
    adapter: str | None = Field(
        default=None, description="PEFT LoRA adapter (models:/ ref, path or HF id) merged at load"
    )
    language: str | None = Field(default="hi", description="None = Whisper language ID")
    task: Literal["transcribe", "translate"] = "transcribe"
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    dtype: Literal["auto", "float32", "float16"] = Field(
        default="auto", description="auto = float16 on CUDA, float32 elsewhere"
    )
    num_beams: int = Field(default=1, ge=1)
    no_repeat_ngram_size: int = Field(
        default=0, ge=0, description="0 = off; Hindi repeats 5-11 token n-grams legitimately"
    )
    repetition_penalty: float = Field(default=1.0, gt=0.0, description="1.0 = off")
    tokens_per_s: float = Field(default=12.0, gt=0.0, description="New-token budget per second")
    extra_tokens: int = Field(default=16, ge=1)
    max_new_tokens: int = Field(
        default=444, ge=1, le=444, description="Whisper's 448 positions minus the 4-token prompt"
    )
    loop_guard: bool = Field(default=False, description=_LOOP_GUARD_DOC)


ASRConfig = Annotated[
    StubASRConfig | WhisperASRConfig | MlxWhisperASRConfig | HfWhisperASRConfig,
    Field(discriminator="kind"),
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
    prefix_cache: bool = Field(
        default=False,
        description=(
            "Reuse the prefilled KV of the static system prefix (~3% faster). Off keeps the "
            "single-pass prefill the published eval numbers used: MLX picks 4-bit kernels by "
            "pass size, so the two-chunk prefill changes some greedy outputs"
        ),
    )
    repetition_penalty: float = Field(
        default=1.0,
        ge=1.0,
        description=(
            "mlx-lm repetition penalty on the last repetition_context_size tokens; 1.0 = off"
        ),
    )
    repetition_context_size: int = Field(default=20, ge=1)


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


# The text front end Parler and IndicF5 share (components/tts/frontend.py).
_TRANSLITERATE_DOC = "Write romanized Hindi/Telugu words in native script first"
_SPELL_REMAINING_DOC = (
    "After the lexicons, read every Latin word left (not acronyms or numbers) as "
    "romanized Indic too: the small lexicon misses words like 'kattesthe'"
)
_LOANWORDS_DOC = "Spell English loanwords in the voice's script (text/lexicons/loanwords.tsv)"


class ParlerTTSConfig(ConfigModel):
    kind: Literal["parler"] = "parler"
    model: str = "ai4bharat/indic-parler-tts"
    styles_path: Path | None = Field(default=None, description="None = fixed baseline description")
    sample_rate: int = Field(default=44_100, gt=0)
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    max_chars_per_chunk: int = Field(default=200, ge=20, description="Parler degrades on long text")
    chunk_silence_ms: int = Field(default=150, ge=0)
    seed: int | None = Field(default=0, description="None = nondeterministic sampling")
    transliterate: bool = Field(default=True, description=_TRANSLITERATE_DOC)
    spell_remaining: bool = Field(default=True, description=_SPELL_REMAINING_DOC)
    speakers: dict[Lang, str] = Field(
        default_factory=dict,
        description="Voice per language, e.g. {te-en: Prakash}; default: the style table's",
    )
    loanwords: bool = Field(default=True, description=_LOANWORDS_DOC)


class F5Reference(ConfigModel):
    """A clip for IndicF5 to clone: 6-10 s of one clean voice, and exactly what it says."""

    audio: Path = Field(description="Any soundfile format; relative to the working directory")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="The exact transcript of the clip (f5-tts would otherwise run Whisper on it)"
    )


class IndicF5TTSConfig(ConfigModel):
    """IndicF5 (AI4Bharat's F5-TTS fine-tune) cloning a reference voice: components/tts/indicf5.py.

    Paths are relative to the working directory, like every model path here, and are not
    checked: the config must load on a machine without the weights.
    """

    kind: Literal["indicf5"] = "indicf5"
    ckpt: Path = Field(description="The raw ai4bharat/IndicF5 model.safetensors")
    vocab: Path = Field(description="IndicF5's vocab.txt")
    clean_ckpt: Path | None = Field(
        default=None,
        description=(
            "The CFM-only state dict f5-tts loads; None = indicf5_cfm_clean.safetensors next to "
            "ckpt. Written from ckpt on the first load if missing"
        ),
    )
    vocoder: Path | None = Field(
        default=None,
        description=(
            "A local Vocos directory (config.yaml + pytorch_model.bin); None = f5-tts fetches "
            "charactr/vocos-mel-24khz from the Hub cache"
        ),
    )
    references: dict[Lang, F5Reference] = Field(description="The voice to clone, per language")
    default_lang: Lang | None = Field(
        default=None, description="Whose reference a language without one gets; None = the first"
    )
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    nfe_step: int = Field(default=32, ge=4, description="Flow-matching steps per sentence")
    cfg_strength: float = Field(default=2.0, ge=0.0, description="Classifier-free guidance")
    speed: float = Field(default=1.0, gt=0.0)
    seed: int | None = Field(
        default=0, ge=0, lt=2**64, description="None = a fresh seed per call (torch's range)"
    )
    sample_rate: int = Field(
        default=24_000, gt=0, description="IndicF5 renders 24 kHz; another rate is resampled"
    )
    max_chars_per_chunk: int = Field(
        default=160,
        ge=20,
        description=(
            "f5-tts re-splits by UTF-8 bytes against a budget set by the reference clip (about "
            "480 bytes for an 8 s clip); 160 Telugu characters stay under it"
        ),
    )
    chunk_silence_ms: int = Field(default=150, ge=0)
    warm_up: bool = Field(
        default=True, description="Synthesize one short line at load, so the first caller does not"
    )
    transliterate: bool = Field(default=True, description=_TRANSLITERATE_DOC)
    loanwords: bool = Field(default=True, description=_LOANWORDS_DOC)
    spell_remaining: bool = Field(default=True, description=_SPELL_REMAINING_DOC)

    @field_validator("clean_ckpt")
    @classmethod
    def _safetensors_only(cls, path: Path | None) -> Path | None:
        if path is not None and path.suffix != ".safetensors":
            raise ValueError("clean_ckpt must end in .safetensors (f5-tts picks its loader by it)")
        return path

    @model_validator(mode="after")
    def _references_cover_the_default(self) -> "IndicF5TTSConfig":
        if not self.references:
            raise ValueError("references: at least one clip to clone is needed")
        if self.default_lang is not None and self.default_lang not in self.references:
            known = ", ".join(self.references)
            raise ValueError(f"default_lang {self.default_lang} has no reference (have: {known})")
        return self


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
    loanwords: bool = Field(
        default=False, description="Also spell English loanwords in the voice's script (lexicon)"
    )
    rate_scale: float = Field(default=1.0, gt=0.0, description="Multiplies every style's rate")
    sentence_silence_ms: int = Field(default=250, ge=0)


class RemoteTTSConfig(ConfigModel):
    """A voice served over HTTP by `codemix tts-serve`, e.g. Parler from its own venv."""

    kind: Literal["remote"] = "remote"
    base_url: str = "http://127.0.0.1:8790"
    sample_rate: int = Field(default=44_100, gt=0, description="Server audio is resampled to it")
    timeout_s: float = Field(default=180.0, gt=0.0, description="Parler can take a while")


TTSConfig = Annotated[
    StubTTSConfig | ParlerTTSConfig | IndicF5TTSConfig | SayTTSConfig | RemoteTTSConfig,
    Field(discriminator="kind"),
]
