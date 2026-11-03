import sys
import types
from typing import Any

import pytest
from pydantic import ValidationError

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


@pytest.mark.parametrize("prefix_cache", [True, False])
def test_mlx_lm_backend_with_fake_module(
    prompt: ScenarioPrompt,
    history: list[Turn],
    chunks: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
    fake_mlx_lm: Any,
    fake_model: Any,
    fake_tokenizer: Any,
    fake_cache_ops: Any,
    prefix_cache: bool,
) -> None:
    calls: dict[str, Any] = {}

    def load(model: str, adapter_path: str | None = None) -> tuple[object, Any]:
        calls["load"] = (model, adapter_path)
        return fake_model, fake_tokenizer

    mod = types.ModuleType("mlx_lm")
    mod.load = load  # type: ignore[attr-defined]
    mod.stream_generate = fake_mlx_lm.stream_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    fake_mlx_lm.reply = 'Sure: {"text": "Ji", "emotion": "cheerful"}'

    llm = MlxLLM(MlxLLMConfig(adapter="adapters/x", prefix_cache=prefix_cache), prompt=prompt)
    assert llm.reply(history, chunks).emotion is Emotion.CHEERFUL
    assert llm.reply(history, chunks).emotion is Emotion.CHEERFUL
    assert calls["load"] == ("mlx-community/Qwen2.5-3B-Instruct-4bit", "adapters/x")
    # fake_cache_ops hides mlx_lm.sample_utils, as on old mlx-lm: `temp` instead of a sampler
    assert all(c["temp"] == 0.3 and c["max_tokens"] == 96 for c in fake_mlx_lm.calls)
    # On: the static prefix is prefilled once, then reused. Off: no anchor, so no separate
    # prefix pass; mlx-lm's stream_generate prefills the whole prompt in one go.
    assert len(fake_model.passes) == (1 if prefix_cache else 0)


def test_prefix_cache_is_off_by_default() -> None:
    # Off keeps the one-pass prefill behind the published eval numbers (see MlxLLMConfig).
    assert MlxLLMConfig().prefix_cache is False
    assert MlxLLMConfig.model_validate({"prefix_cache": True}).prefix_cache is True


def test_repetition_penalty_from_the_config_reaches_mlx_lm(
    prompt: ScenarioPrompt,
    history: list[Turn],
    chunks: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
    fake_mlx_lm: Any,
    fake_model: Any,
    fake_tokenizer: Any,
    fake_sample_utils: Any,
) -> None:
    mlx_lm = types.SimpleNamespace(
        load=lambda model, adapter_path=None: (fake_model, fake_tokenizer),
        stream_generate=fake_mlx_lm.stream_generate,
    )
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    MlxLLM(MlxLLMConfig(repetition_penalty=1.1), prompt=prompt).reply(history, chunks)
    [call] = fake_mlx_lm.calls
    assert call["logits_processors"] == [("repetition_penalty", 1.1, 20)]
    assert call["sampler"] == ("sampler", 0.3) and call["max_tokens"] == 96


def test_repetition_penalty_is_off_by_default_and_never_below_one() -> None:
    cfg = MlxLLMConfig()
    assert (cfg.repetition_penalty, cfg.repetition_context_size) == (1.0, 20)
    assert MlxLLMConfig.model_validate({"repetition_penalty": 1.1}).repetition_penalty == 1.1
    for bad in ({"repetition_penalty": 0.9}, {"repetition_context_size": 0}):
        with pytest.raises(ValidationError):
            MlxLLMConfig.model_validate(bad)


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


def test_mlx_llm_reports_why_generation_stopped(
    prompt: ScenarioPrompt,
    history: list[Turn],
    chunks: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
    fake_mlx_lm: Any,
    fake_model: Any,
    fake_tokenizer: Any,
    fake_cache_ops: Any,
) -> None:
    mod = types.ModuleType("mlx_lm")
    mod.load = lambda model, adapter_path=None: (fake_model, fake_tokenizer)  # type: ignore[attr-defined]
    mod.stream_generate = fake_mlx_lm.stream_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    fake_mlx_lm.reply = (
        '{"text": "Ji, 14 din ka extension mil sakta hai.", "emotion": "empathetic"}'
    )

    natural = MlxLLM(MlxLLMConfig(max_new_tokens=200), prompt=prompt)
    assert natural.reply_with_status(history, chunks).finish_reason == "stop"
    cut = MlxLLM(MlxLLMConfig(max_new_tokens=20), prompt=prompt).reply_with_status(history, chunks)
    assert cut.finish_reason == "length" and not cut.ok  # a truncated JSON object
