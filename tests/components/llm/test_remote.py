import json
from typing import Any

import pytest

from codemix.components.factory import build_llm
from codemix.components.llm.openai_client import HttpResponse, OpenAIClient
from codemix.components.llm.remote import RemoteLLM
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.config.stages import RemoteLLMConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion
from codemix.domain.retrieval import Chunk
from codemix.interfaces.llm import LLM

CFG = RemoteLLMConfig(model="qwen2.5-7b", base_url="http://mini.local:52415/v1", max_new_tokens=80)


def test_remote_reply_end_to_end(
    prompt: ScenarioPrompt,
    history: list[Turn],
    chunks: list[Chunk],
    make_transport: Any,
    make_completion: Any,
) -> None:
    reply_json = '```json\n{"text": "Ji, extension mil jayega", "emotion": "Empathetic"}\n```'
    t = make_transport(make_completion(reply_json))
    llm = RemoteLLM(CFG, prompt=prompt, client=OpenAIClient(CFG.base_url or "", transport=t))
    assert isinstance(llm, LLM)
    reply = llm.reply(history, chunks)
    assert reply.text == "Ji, extension mil jayega" and reply.emotion is Emotion.EMPATHETIC
    payload = t.requests[0][1]
    assert payload["model"] == "qwen2.5-7b" and payload["max_tokens"] == 80
    assert payload["messages"][0]["role"] == "system"
    assert "response_format" not in payload


@pytest.mark.parametrize("mode", ["json_object", "json_schema"])
def test_response_format_modes(
    prompt: ScenarioPrompt,
    history: list[Turn],
    make_transport: Any,
    make_completion: Any,
    mode: str,
) -> None:
    t = make_transport(make_completion('{"text": "ok"}'))
    cfg = CFG.model_copy(update={"response_format": mode})
    RemoteLLM(cfg, prompt=prompt, client=OpenAIClient("http://x/v1", transport=t)).reply(
        history, []
    )
    fmt = t.requests[0][1]["response_format"]
    assert fmt["type"] == mode
    if mode == "json_schema":
        assert fmt["json_schema"]["schema"]["$defs"]["Action"]["enum"] == [
            a.value for a in prompt.scenario.allowed_actions
        ]


def test_builds_its_own_client_from_config(
    prompt: ScenarioPrompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXO_KEY", "k1")
    cfg = CFG.model_copy(update={"api_key_env": "EXO_KEY", "timeout_s": 3.0, "max_retries": 0})
    llm = RemoteLLM(cfg, prompt=prompt)
    assert llm.client.url == "http://mini.local:52415/v1/chat/completions"
    assert llm.client.timeout_s == 3.0 and llm.client.max_retries == 0
    assert llm.client._api_key == "k1"


def test_factory_builds_remote_with_default_scenario(
    repo_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repo_root)  # AppSettings.scenarios_dir is relative
    llm = build_llm(CFG)
    assert isinstance(llm, RemoteLLM) and llm.prompt.scenario.name == "collections"


def test_config_round_trips() -> None:
    assert RemoteLLMConfig.model_validate(json.loads(CFG.model_dump_json())) == CFG


def test_remote_reply_carries_the_servers_finish_reason(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk], make_transport: Any
) -> None:
    body = {
        "choices": [
            {
                "message": {"role": "assistant", "content": '{"text": "Ji, extension'},
                "finish_reason": "length",
            }
        ]
    }
    t = make_transport(HttpResponse(200, json.dumps(body).encode()))
    llm = RemoteLLM(CFG, prompt=prompt, client=OpenAIClient(CFG.base_url or "", transport=t))
    res = llm.reply_with_status(history, chunks)
    assert res.finish_reason == "length" and res.reply.text == "Ji, extension"
