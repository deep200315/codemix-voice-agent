from collections.abc import Callable, Sequence
from typing import Any

import pytest

from codemix.components.llm.reply_parser import ParseResult
from codemix.domain.dialogue import Turn
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import TurnFeatures


class FailingLLM:
    """An LLM that must never be called."""

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        raise AssertionError("LLM must not be called for this turn")


class StatusLLM:
    """Returns queued (reply, ok[, finish_reason]) results via `reply_with_status`; records
    every call."""

    def __init__(self, *results: tuple[str, bool] | tuple[str, bool, str]) -> None:
        self.results = list(results) or [("Ji, samajh gayi.", True)]
        self.calls: list[tuple[list[Turn], list[Chunk]]] = []

    def reply_with_status(self, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
        self.calls.append((list(history), list(context)))
        text, ok, *finish = self.results[min(len(self.calls), len(self.results)) - 1]
        return ParseResult(
            reply=AgentReply(text=text),
            ok=ok,
            error=None if ok else "no JSON",
            finish_reason=finish[0] if finish else None,
        )

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        return self.reply_with_status(history, context).reply


class ConstantModel:
    """sklearn-like model whose P(LARGE) is fixed."""

    def __init__(self, p_large: float) -> None:
        self.p_large = p_large
        self.seen: list[Any] = []

    def predict_proba(self, x: Any) -> Any:
        import numpy as np

        self.seen.append(x)
        return np.array([[1.0 - self.p_large, self.p_large]] * len(x))


@pytest.fixture
def make_features() -> Callable[..., TurnFeatures]:
    def make(**update: Any) -> TurnFeatures:
        base: dict[str, Any] = {
            "intent": "other",
            "asr_confidence": 0.95,
            "retrieval_top_score": 0.7,
            "turn_index": 1,
            "utterance_length": 6,
        }
        return TurnFeatures(**{**base, **update})

    return make


@pytest.fixture
def failing_llm() -> FailingLLM:
    return FailingLLM()


@pytest.fixture
def make_status_llm() -> Callable[..., StatusLLM]:
    return StatusLLM


@pytest.fixture
def make_model() -> Callable[[float], ConstantModel]:
    return ConstantModel
