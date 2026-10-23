"""Qwen2.5-Instruct via transformers (chat template, optional 4-bit, optional PEFT adapter).

Needs the [llm] extra; nothing heavy is imported until a real model is loaded.
"""

import importlib
from collections.abc import Sequence
from typing import Any

from codemix.components.llm.chat_llm import ChatFn, ChatLLM, default_prompt
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.config.stages import QwenLLMConfig
from codemix.domain.llm import Message


class QwenLLM(ChatLLM):
    def __init__(
        self,
        cfg: QwenLLMConfig,
        *,
        prompt: ScenarioPrompt | None = None,
        generate_fn: ChatFn | None = None,
    ) -> None:
        self.cfg = cfg
        super().__init__(
            generate_fn or _TransformersChat(cfg),
            prompt or default_prompt(cfg.scenario),
            max_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
        )


class _TransformersChat:
    def __init__(self, cfg: QwenLLMConfig) -> None:
        if cfg.adapter and cfg.adapter.startswith("models:/"):
            raise NotImplementedError("registry refs (models:/...) are resolved in Task 16")
        # Optional heavy deps, typed as Any: their stubs vary across versions.
        torch: Any = importlib.import_module("torch")
        transformers: Any = importlib.import_module("transformers")

        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": "auto"}
        if cfg.load_in_4bit:
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        self._torch = torch
        self.tokenizer: Any = transformers.AutoTokenizer.from_pretrained(cfg.model)
        model: Any = transformers.AutoModelForCausalLM.from_pretrained(cfg.model, **kwargs)
        if cfg.adapter:
            peft: Any = importlib.import_module("peft")
            model = peft.PeftModel.from_pretrained(model, cfg.adapter)
        self.model: Any = model.eval()

    def __call__(self, messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        inputs = self.tokenizer.apply_chat_template(
            [m.as_dict() for m in messages],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
        sampling: dict[str, Any] = (
            {"do_sample": True, "temperature": temperature}
            if temperature > 0
            else {"do_sample": False}
        )
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                **sampling,
            )
        new_tokens = out[0, inputs["input_ids"].shape[-1] :]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
