"""Hugging Face Parler-TTS backend. Needs the [tts] extra (parler-tts, transformers, torch)."""

from typing import Any, Literal, Protocol

import numpy as np

Device = Literal["auto", "mps", "cuda", "cpu"]


class ParlerBackend(Protocol):
    """Text + style description -> waveform. Injected as a fake in tests."""

    sample_rate: int

    def generate(self, text: str, description: str) -> np.ndarray: ...


def pick_device(preference: Device, torch: Any) -> str:
    """Resolve "auto" to cuda, then mps (Apple GPU), then cpu."""
    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFParlerBackend:
    """Indic Parler-TTS: the prompt and the description use different tokenizers."""

    def __init__(self, model: str, device: Device = "auto", seed: int | None = 0) -> None:
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self._torch = torch
        self.device = pick_device(device, torch)
        self.seed = seed
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model).to(self.device)
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(model)
        self.description_tokenizer = AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )
        self.sample_rate = int(self.model.config.sampling_rate)

    def generate(self, text: str, description: str) -> np.ndarray:
        if self.seed is not None:
            self._torch.manual_seed(self.seed)
        desc = self.description_tokenizer(description, return_tensors="pt").to(self.device)
        prompt = self.prompt_tokenizer(text, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            out = self.model.generate(
                input_ids=desc.input_ids,
                attention_mask=desc.attention_mask,
                prompt_input_ids=prompt.input_ids,
                prompt_attention_mask=prompt.attention_mask,
            )
        return np.asarray(out.to(self._torch.float32).cpu().numpy())
