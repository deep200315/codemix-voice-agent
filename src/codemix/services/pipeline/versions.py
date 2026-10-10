"""Model + adapter version strings for trace spans (plan.md §8.1)."""

from codemix.config.pipeline import PipelineConfig
from codemix.domain.enums import StageName


def _version(cfg: object) -> str:
    kind = str(getattr(cfg, "kind", "unknown"))
    model = getattr(cfg, "model", None) or getattr(cfg, "embedder", None)
    adapter = getattr(cfg, "adapter", None)
    out = f"{kind}:{model}" if model else kind
    return f"{out}+{adapter}" if adapter else out


def stage_versions(cfg: PipelineConfig) -> dict[StageName, str]:
    """e.g. {ASR: 'whisper:small+hf/lora', LLM: 'qwen:Qwen/Qwen2.5-3B-Instruct'}."""
    return {
        StageName.VAD: _version(cfg.vad),
        StageName.ASR: _version(cfg.asr),
        StageName.RAG: _version(cfg.retriever),
        StageName.LLM: _version(cfg.llm.small),
        StageName.TTS: _version(cfg.tts),
    }
