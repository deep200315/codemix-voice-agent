from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from codemix.config.loader import load_scenario
from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.services.dialogue.manager import DialogueManager


class FakeLLM:
    """Returns a fixed reply and records every call."""

    def __init__(self, reply: AgentReply) -> None:
        self._reply = reply
        self.calls: list[tuple[list[Turn], list[Chunk]]] = []

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        self.calls.append((list(history), list(context)))
        return self._reply


class FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        self.queries.append(query)
        return [Chunk(id="policy-1", text="Extensions up to 14 days.")][:k]


@pytest.fixture
def scenario(repo_root: Path) -> ScenarioConfig:
    return load_scenario("collections", repo_root / "scenarios")


@pytest.fixture
def make_llm() -> Callable[..., FakeLLM]:
    def make(
        emotion: Emotion = Emotion.NEUTRAL, action: Action = Action.CONTINUE, text: str = "Ji."
    ) -> FakeLLM:
        return FakeLLM(AgentReply(text=text, emotion=emotion, action=action))

    return make


@pytest.fixture
def retriever() -> FakeRetriever:
    return FakeRetriever()


@pytest.fixture
def make_manager(
    scenario: ScenarioConfig, retriever: FakeRetriever
) -> Callable[[FakeLLM], DialogueManager]:
    def make(llm: FakeLLM) -> DialogueManager:
        return DialogueManager(scenario, llm, retriever, k=2)

    return make


@pytest.fixture
def make_scenario(scenario: ScenarioConfig) -> Callable[..., ScenarioConfig]:
    def make(**update: object) -> ScenarioConfig:
        return ScenarioConfig.model_validate({**scenario.model_dump(), **update})

    return make
