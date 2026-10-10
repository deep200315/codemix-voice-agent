import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from codemix.components.llm.openai_client import HttpResponse
from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion, Speaker
from codemix.domain.llm import Message
from codemix.domain.retrieval import Chunk

REPLY_JSON = json.dumps(
    {"text": "Ji, 14 din ka extension mil sakta hai.", "emotion": "Empathetic", "citations": ["p1"]}
)


class FakeChat:
    """Records each (messages, max_tokens, temperature) call and returns canned outputs."""

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs) or [REPLY_JSON]
        self.calls: list[tuple[list[Message], int, float]] = []

    def __call__(self, messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        self.calls.append((list(messages), max_tokens, temperature))
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


@pytest.fixture
def prompt(repo_root: Path) -> ScenarioPrompt:
    return load_scenario_prompt("collections", repo_root / "scenarios")


@pytest.fixture
def history() -> list[Turn]:
    return [
        Turn(
            speaker=Speaker.AGENT,
            text="Namaste, main Priya bol rahi hoon.",
            emotion=Emotion.CHEERFUL,
        ),
        Turn(speaker=Speaker.USER, text="Salary late aayi hai, thoda time chahiye."),
    ]


@pytest.fixture
def chunks() -> list[Chunk]:
    return [Chunk(id="p1", text="Extensions up to 14 days, once per loan.", source="kb/policy.md")]


@pytest.fixture
def fake_chat() -> FakeChat:
    return FakeChat()


def completion(content: object) -> HttpResponse:
    body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
    return HttpResponse(200, json.dumps(body).encode())


class FakeTransport:
    """Replays queued responses (or raises queued exceptions) and records requests."""

    def __init__(self, *responses: HttpResponse | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[str, dict[str, Any], dict[str, str], float]] = []

    def __call__(
        self, url: str, body: bytes, headers: dict[str, str], timeout: float
    ) -> HttpResponse:
        self.requests.append((url, json.loads(body), headers, timeout))
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def make_transport() -> type[FakeTransport]:
    return FakeTransport


@pytest.fixture
def make_completion() -> Callable[[object], HttpResponse]:
    return completion
