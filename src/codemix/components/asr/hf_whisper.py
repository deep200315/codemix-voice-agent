"""Whisper via transformers on MPS / CUDA / CPU, with an optional PEFT LoRA (Task 10).

Needs the [asr] extra (torch, transformers, peft). Unlike the MLX and CTranslate2 backends this
one applies a LoRA adapter at load time, merged into the weights so it decodes as fast as the
base model: Task 10's fine-tune can be evaluated before it is merged and converted.

Decoding is bounded by `new_token_budget`, so a repetition loop stops near the length a real
transcript of the clip could have instead of running to Whisper's 448-token limit. Clips over
30 s are truncated (no long-form decoding).
"""

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from codemix.components.asr.common import confidence_from_logprobs, finish_text, lang_tags_for
from codemix.components.tts.parler_backend import pick_device
from codemix.config.model_refs import resolve_adapter
from codemix.config.stages import HfWhisperASRConfig
from codemix.domain.transcript import Transcript

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Decoded:
    text: str
    mean_logprob: float | None  # over the text tokens; None when there were none


def new_token_budget(cfg: HfWhisperASRConfig, audio_s: float) -> int:
    return min(cfg.max_new_tokens, math.ceil(cfg.tokens_per_s * audio_s) + cfg.extra_tokens)


def generate_kwargs(cfg: HfWhisperASRConfig, max_new_tokens: int) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "task": cfg.task,
        "num_beams": cfg.num_beams,
        "max_new_tokens": max_new_tokens,
    }
    if cfg.language:
        kw["language"] = cfg.language
    if cfg.no_repeat_ngram_size:
        kw["no_repeat_ngram_size"] = cfg.no_repeat_ngram_size
    if cfg.repetition_penalty != 1.0:
        kw["repetition_penalty"] = cfg.repetition_penalty
    return kw


def decoder_prompt(generation_config: Any, cfg: HfWhisperASRConfig) -> list[int]:
    """<|startoftranscript|><|lang|><|task|><|notimestamps|> (no language token without one)."""
    lang = [generation_config.lang_to_id[f"<|{cfg.language}|>"]] if cfg.language else []
    task = generation_config.task_to_id[cfg.task]
    return [
        generation_config.decoder_start_token_id,
        *lang,
        task,
        generation_config.no_timestamps_token_id,
    ]


def mean_text_logprobs(torch: Any, logits: Any, targets: Any, eos_id: int) -> list[float | None]:
    """Mean log-probability of each row's text tokens (ids below <|endoftext|>)."""
    picked = logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    is_text = targets < eos_id
    sums = torch.where(is_text, picked, torch.zeros_like(picked)).sum(dim=1).tolist()
    counts = is_text.sum(dim=1).tolist()
    return [s / n if n else None for s, n in zip(sums, counts, strict=True)]


def decode_features(
    model: Any, tokenizer: Any, features: Any, cfg: HfWhisperASRConfig, *, audio_s: float
) -> list[Decoded]:
    """Decode a batch of log-mel `features`; `audio_s` (the longest clip) sets the budget.

    Confidence comes from re-scoring the decoded tokens in one teacher-forced decoder pass on
    the same encoder output, not from generate's scores: `return_dict_in_generate` crashes
    encoder-decoder models on MPS in transformers 5.20 (EncoderDecoderCache has no `layers`).
    """
    torch: Any = importlib.import_module("torch")
    with torch.inference_mode():
        encoded = model.get_encoder()(input_features=features)
        kwargs = generate_kwargs(cfg, new_token_budget(cfg, audio_s))
        tokens = model.generate(encoder_outputs=encoded, **kwargs)
        prompt = decoder_prompt(model.generation_config, cfg)
        if not bool((tokens[:, 0] == prompt[0]).all()):  # newer transformers drop the prompt
            head = torch.tensor(prompt, device=tokens.device).expand(tokens.shape[0], -1)
            tokens = torch.cat([head, tokens], dim=1)
        logits = model(
            encoder_outputs=encoded, decoder_input_ids=tokens[:, :-1], use_cache=False
        ).logits
    texts: Sequence[str] = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    logprobs = mean_text_logprobs(torch, logits, tokens[:, 1:], int(tokenizer.eos_token_id))
    return [Decoded(t.strip(), lp) for t, lp in zip(texts, logprobs, strict=True)]


def model_dtype(cfg: HfWhisperASRConfig, device: str) -> str:
    if cfg.dtype != "auto":
        return cfg.dtype
    return "float16" if device == "cuda" else "float32"


def load_whisper(cfg: HfWhisperASRConfig) -> tuple[Any, Any]:
    """(model in eval mode on its device, processor); the adapter, if any, merged in."""
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    processor = transformers.WhisperProcessor.from_pretrained(cfg.model)
    model = transformers.WhisperForConditionalGeneration.from_pretrained(cfg.model)
    adapter = resolve_adapter(cfg.adapter)  # models:/ refs -> registry artifact path
    if adapter:
        peft: Any = importlib.import_module("peft")
        model = peft.PeftModel.from_pretrained(model, adapter).merge_and_unload()
    device = pick_device(cfg.device, torch)
    dtype = getattr(torch, model_dtype(cfg, device))
    return model.to(device=device, dtype=dtype).eval(), processor


class HfWhisperASR:
    def __init__(self, cfg: HfWhisperASRConfig) -> None:
        self.cfg = cfg
        self.model, self.processor = load_whisper(cfg)

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        if sr != SAMPLE_RATE:
            raise ValueError("HfWhisperASR expects 16 kHz audio")
        audio_s = audio.size / sr
        mel = self.processor.feature_extractor(
            audio.astype(np.float32, copy=False), sampling_rate=sr, return_tensors="pt"
        ).input_features
        param = next(self.model.parameters())
        features = mel.to(device=param.device, dtype=param.dtype)
        [out] = decode_features(
            self.model, self.processor.tokenizer, features, self.cfg, audio_s=audio_s
        )
        lp = out.mean_logprob if out.text else None
        return Transcript(
            text=finish_text(out.text, audio_s, loop_guard=self.cfg.loop_guard),
            confidence=0.0 if lp is None else confidence_from_logprobs([(lp, audio_s)]),
            audio_ms=round(1000 * audio_s),
            lang_tags=lang_tags_for(self.cfg.language),
        )
