"""Whisper with a trainable PEFT LoRA for Task 10 (the [asr] extra: torch, transformers, peft)."""

import importlib
from pathlib import Path
from typing import Any

from codemix.training.asr_config import AsrTrainConfig


def lora_targets(cfg: AsrTrainConfig) -> list[str] | str:
    """Module names (encoder and decoder), or a decoder-only regex without `lora_encoder`."""
    if cfg.lora_encoder:
        return list(cfg.target_modules)
    return rf".*decoder.*\.({'|'.join(cfg.target_modules)})$"


def load_processor(cfg: AsrTrainConfig) -> Any:
    """The base model's processor; its tokenizer prefixes labels with the hi/transcribe prompt."""
    transformers: Any = importlib.import_module("transformers")
    processor = transformers.WhisperProcessor.from_pretrained(cfg.base_model)
    processor.tokenizer.set_prefix_tokens(
        language=cfg.language, task="transcribe", predict_timestamps=False
    )
    return processor


def load_trainable(cfg: AsrTrainConfig, device: str, *, adapter_dir: Path | None = None) -> Any:
    """The base model with a fresh LoRA, or with the adapter saved in `adapter_dir`."""
    transformers: Any = importlib.import_module("transformers")
    peft: Any = importlib.import_module("peft")
    model = transformers.WhisperForConditionalGeneration.from_pretrained(cfg.base_model)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter_dir is not None:
        model = peft.PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    else:
        lora = peft.LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=lora_targets(cfg),
            bias="none",
        )
        model = peft.get_peft_model(model, lora)
    return model.to(device)
