from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.agent_eval import Conversation, EndReason, Exchange
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action
from codemix.domain.evals import EvalCase, JudgeScore
from codemix.domain.llm import Message
from codemix.domain.reply import AgentReply
from codemix.evals.agent.agent import AgentTurn

Reply = AgentReply | str


def as_reply(r: Reply) -> AgentReply:
    return r if isinstance(r, AgentReply) else AgentReply(text=r)


class FakeAgent:
    """Answers with scripted replies in order (the last one repeats); records every call."""

    def __init__(self, *replies: Reply, route: str = "small") -> None:
        self.replies = [as_reply(r) for r in replies] or [AgentReply(text="Ji.")]
        self.route = route
        self.calls: list[tuple[str, str]] = []

    def respond(self, session_id: str, caller_text: str) -> AgentTurn:
        self.calls.append((session_id, caller_text))
        n = sum(sid == session_id for sid, _ in self.calls)
        reply = self.replies[min(n, len(self.replies)) - 1]
        return AgentTurn(reply=reply, route=self.route, latency_ms=10.0)


class FakeChat:
    """A `ChatFn` returning canned outputs in order; records the messages it was sent."""

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs) or ["haan ji"]
        self.calls: list[list[Message]] = []

    def __call__(self, messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        self.calls.append(list(messages))
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


class FakeJudge:
    def __init__(self, score: float = 5.0, rationale: str = "ok") -> None:
        self.value = score
        self.rationale = rationale
        self.calls: list[tuple[str, list[Turn]]] = []

    def score(self, rubric: str, conversation: Sequence[Turn]) -> JudgeScore:
        self.calls.append((rubric, list(conversation)))
        return JudgeScore(
            score=self.value, rationale=self.rationale, model="fake", prompt_version="v1"
        )


@pytest.fixture
def make_case() -> Callable[..., EvalCase]:
    def make(**kw: Any) -> EvalCase:
        expect = kw.pop("expect", {})
        persona = kw.pop("persona", {})
        data: dict[str, Any] = {
            "id": "c1",
            "persona": {"mix": "hinglish", "mood": "calm", **persona},
            "goal": "get a 2-week extension",
            "expect": expect,
            **kw,
        }
        return EvalCase.model_validate(data)

    return make


@pytest.fixture
def make_conversation() -> Callable[..., Conversation]:
    def make(
        *replies: Reply,
        callers: Sequence[str] | None = None,
        routes: Sequence[str | None] | None = None,
        ended_by: EndReason = "agent",
        escalations: Sequence[str | None] | None = None,
    ) -> Conversation:
        n = len(replies)
        callers = callers or ["sir meri salary late aayi hai"] * n
        routes = routes or ["small"] * n
        escalations = escalations or [None] * n
        exchanges = tuple(
            Exchange(
                index=i + 1,
                caller=callers[i],
                heard=callers[i],
                reply=as_reply(replies[i]),
                route=routes[i],
                latency_ms=100.0,
                escalation=escalations[i],
            )
            for i in range(n)
        )
        return Conversation(case_id="c1", exchanges=exchanges, ended_by=ended_by)

    return make


@pytest.fixture
def write_suite(tmp_path: Path) -> Callable[[str], Path]:
    def write(text: str, name: str = "suite.yaml") -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    return write


def reply(text: str, action: Action = Action.CONTINUE, *cites: str) -> AgentReply:
    return AgentReply(text=text, action=action, citations=cites)


@pytest.fixture
def make_reply() -> Callable[..., AgentReply]:
    return reply


@pytest.fixture
def fake_agent() -> type[FakeAgent]:
    return FakeAgent


@pytest.fixture
def fake_chat() -> type[FakeChat]:
    return FakeChat


@pytest.fixture
def fake_judge() -> type[FakeJudge]:
    return FakeJudge
