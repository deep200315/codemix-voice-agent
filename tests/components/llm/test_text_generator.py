from typing import Any

from codemix.components.llm.openai_client import OpenAIClient
from codemix.components.llm.text_generator import OpenAITextGenerator


def test_generate_sends_prompt_as_user_message(make_transport: Any, make_completion: Any) -> None:
    t = make_transport(make_completion("row"))
    gen = OpenAITextGenerator(OpenAIClient("http://x/v1", transport=t), "gen-model")
    assert gen.generate("make a dialogue", max_tokens=300, temperature=0.9) == "row"
    payload = t.requests[0][1]
    assert payload["messages"] == [{"role": "user", "content": "make a dialogue"}]
    assert payload["model"] == "gen-model" and payload["max_tokens"] == 300
    assert payload["temperature"] == 0.9


def test_optional_system_prompt(make_transport: Any, make_completion: Any) -> None:
    t = make_transport(make_completion("ok"))
    gen = OpenAITextGenerator(OpenAIClient("http://x/v1", transport=t), "m", system_prompt="JSONL")
    gen.generate("p")
    assert [m["role"] for m in t.requests[0][1]["messages"]] == ["system", "user"]
