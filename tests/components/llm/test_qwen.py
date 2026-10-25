import contextlib
import sys
import types
from typing import Any

import pytest

from codemix.components.llm.qwen import QwenLLM
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.config.model_refs import ModelRefError
from codemix.config.stages import QwenLLMConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion
from codemix.domain.retrieval import Chunk
from codemix.interfaces.llm import LLM


def test_injected_generate_fn(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk], fake_chat: Any
) -> None:
    llm = QwenLLM(
        QwenLLMConfig(max_new_tokens=50, temperature=0.0), prompt=prompt, generate_fn=fake_chat
    )
    assert isinstance(llm, LLM)
    assert llm.reply(history, chunks).emotion is Emotion.EMPATHETIC
    assert fake_chat.calls[0][1:] == (50, 0.0)


def test_unresolvable_registry_ref_fails_before_loading(prompt: ScenarioPrompt) -> None:
    with pytest.raises(ModelRefError, match="codemix register"):
        QwenLLM(QwenLLMConfig(adapter="models:/llm-collections/production"), prompt=prompt)


class _Ids:
    shape = (1, 3)


class _Inputs(dict[str, Any]):
    def to(self, device: str) -> "_Inputs":
        return self


class _Out:
    def __getitem__(self, idx: Any) -> list[int]:
        return [7, 8]


def _fake_transformers(calls: dict[str, Any]) -> types.ModuleType:
    class Tok:
        eos_token_id = 0

        @classmethod
        def from_pretrained(cls, name: str) -> "Tok":
            calls["tokenizer"] = name
            return cls()

        def apply_chat_template(self, msgs: list[dict[str, str]], **kw: Any) -> _Inputs:
            calls["template"] = (msgs, kw)
            return _Inputs(input_ids=_Ids())

        def decode(self, toks: list[int], skip_special_tokens: bool) -> str:
            return '{"text": "Theek hai", "emotion": "firm"}'

    class Model:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, name: str, **kw: Any) -> "Model":
            calls["model"] = (name, kw)
            return cls()

        def eval(self) -> "Model":
            return self

        def generate(self, **kw: Any) -> _Out:
            calls["generate"] = kw
            return _Out()

    mod = types.ModuleType("transformers")
    mod.AutoTokenizer = Tok  # type: ignore[attr-defined]
    mod.AutoModelForCausalLM = Model  # type: ignore[attr-defined]
    return mod


def _fake_backend(monkeypatch: pytest.MonkeyPatch, calls: dict[str, Any]) -> None:
    """torch / transformers / peft stand-ins, so this runs without the [llm] extra (CI)."""
    torch = types.ModuleType("torch")
    torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    peft = types.ModuleType("peft")

    class PeftModel:
        @staticmethod
        def from_pretrained(model: Any, path: str) -> Any:
            calls["adapter"] = path
            return model

    peft.PeftModel = PeftModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(calls))


def test_transformers_backend_with_fake_modules(
    prompt: ScenarioPrompt, history: list[Turn], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {}
    _fake_backend(monkeypatch, calls)
    reply = QwenLLM(QwenLLMConfig(temperature=0.0), prompt=prompt).reply(history, [])
    assert reply.text == "Theek hai" and reply.emotion is Emotion.FIRM
    assert calls["model"][0] == "Qwen/Qwen2.5-3B-Instruct"
    assert "quantization_config" not in calls["model"][1]
    msgs, kw = calls["template"]
    assert msgs[0]["role"] == "system" and kw["add_generation_prompt"] is True
    assert calls["generate"]["do_sample"] is False and calls["generate"]["max_new_tokens"] == 96


def test_registry_adapter_ref_loads_the_registered_artifact(
    prompt: ScenarioPrompt, monkeypatch: pytest.MonkeyPatch, production_model: Any
) -> None:
    ref, path = production_model("llm-collections")
    calls: dict[str, Any] = {}
    _fake_backend(monkeypatch, calls)
    QwenLLM(QwenLLMConfig(adapter=ref), prompt=prompt)
    assert calls["adapter"] == path
