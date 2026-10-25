import sys
import types
from typing import Any

import pytest

from codemix.components.factory import _REGISTRY
from codemix.components.llm.mlx import MlxLLM
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import MlxLLMConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion
from codemix.domain.retrieval import Chunk
from codemix.interfaces.llm import LLM


def test_injected_generate_fn(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk], fake_chat: Any
) -> None:
    llm = MlxLLM(MlxLLMConfig(), prompt=prompt, generate_fn=fake_chat)
    assert isinstance(llm, LLM)
    assert llm.reply(history, chunks).citations == ("p1",)
    assert fake_chat.calls[0][1:] == (96, 0.3)


def test_mlx_lm_backend_with_fake_module(
    prompt: ScenarioPrompt, history: list[Turn], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {}

    class Tok:
        def apply_chat_template(self, msgs: list[dict[str, str]], **kw: Any) -> str:
            calls["template"] = kw
            return "PROMPT"

    def load(model: str, adapter_path: str | None = None) -> tuple[object, Tok]:
        calls["load"] = (model, adapter_path)
        return object(), Tok()

    def generate(model: object, tok: Tok, **kw: Any) -> str:
        calls["generate"] = kw
        return 'Sure: {"text": "Ji", "emotion": "cheerful"}'

    mod = types.ModuleType("mlx_lm")
    mod.load = load  # type: ignore[attr-defined]
    mod.generate = generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", None)  # old mlx-lm: no sampler

    reply = MlxLLM(MlxLLMConfig(adapter="adapters/x"), prompt=prompt).reply(history, [])
    assert reply.emotion is Emotion.CHEERFUL
    assert calls["load"] == ("mlx-community/Qwen2.5-3B-Instruct-4bit", "adapters/x")
    assert calls["template"] == {"add_generation_prompt": True, "tokenize": False}
    assert calls["generate"]["prompt"] == "PROMPT" and calls["generate"]["temp"] == 0.3


def test_registered_and_selectable_by_kind() -> None:
    assert ("llm", "mlx") in _REGISTRY
    cfg = PipelineConfig.model_validate(
        {
            "name": "mac",
            "scenario": "collections",
            "vad": {"kind": "stub"},
            "asr": {"kind": "stub"},
            "llm": {"small": {"kind": "mlx"}},
            "retriever": {"kind": "none"},
            "tts": {"kind": "stub"},
        }
    )
    assert isinstance(cfg.llm.small, MlxLLMConfig)


def test_registry_adapter_ref_is_resolved(
    prompt: ScenarioPrompt, monkeypatch: pytest.MonkeyPatch, production_model: Any
) -> None:
    ref, path = production_model("llm-collections")
    loaded: list[str | None] = []
    mod = types.ModuleType("mlx_lm")
    mod.load = lambda model, adapter_path=None: (loaded.append(adapter_path), object())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    MlxLLM(MlxLLMConfig(adapter=ref), prompt=prompt)
    assert loaded == [path]
