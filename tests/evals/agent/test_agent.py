from collections.abc import Iterator, Sequence
from itertools import count
from pathlib import Path

import pytest

from codemix.config.loader import load_pipeline_config, load_scenario
from codemix.config.pipeline import PipelineConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.transcript import Transcript
from codemix.evals.agent.agent import (
    AgentUnderTest,
    DialogueAgent,
    TranscriptAgent,
    build_agent,
)
from codemix.services.dialogue.manager import DialogueManager
from codemix.services.dialogue.responder import TurnInput
from codemix.services.dialogue.timing import StageTimer
from codemix.services.routing.responder import RoutedResponder


class EchoLLM:
    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        return AgentReply(text=f"Ji, aapne kaha: {history[-1].text}")


class NoRetriever:
    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return []


class LargeRouteResponder:
    """Stands in for Task 13's router: records its decision on a ROUTE span."""

    def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply:
        with timer(StageName.ROUTE) as span:
            span.set("route", "large")
        return AgentReply(text="Ji, main check karti hoon.")


def ticks(step_s: float = 0.25) -> Iterator[float]:
    return (i * step_s for i in count())


def make_manager(repo_root: Path, **kw: object) -> DialogueManager:
    scenario = load_scenario("collections", repo_root / "scenarios")
    return DialogueManager(scenario, EchoLLM(), NoRetriever(), **kw)  # type: ignore[arg-type]


def test_dialogue_agent_reports_route_and_latency(repo_root: Path) -> None:
    clock = ticks()
    agent = DialogueAgent(make_manager(repo_root), clock=lambda: next(clock))
    assert isinstance(agent, AgentUnderTest) and isinstance(agent, TranscriptAgent)
    turn = agent.respond("s1", "salary late hai")
    assert turn.reply.text == "Ji, aapne kaha: salary late hai"
    assert (turn.route, turn.latency_ms, turn.escalation) == ("small", 250.0, None)


def test_rule_handoff_is_the_human_route(repo_root: Path) -> None:
    agent = DialogueAgent(make_manager(repo_root))
    turn = agent.respond("s1", "main court jaunga")
    assert turn.reply.action is Action.ESCALATE_HUMAN
    assert (turn.route, turn.escalation) == ("human", "intent:legal_threat")


def test_route_span_attribute_wins(repo_root: Path) -> None:
    agent = DialogueAgent(make_manager(repo_root, responder=LargeRouteResponder()))
    assert agent.respond("s1", "kitna dena hai?").route == "large"


def test_transcript_entry_point_keeps_asr_text(repo_root: Path) -> None:
    agent = DialogueAgent(make_manager(repo_root))
    heard = Transcript(text="hello", confidence=0.4, audio_ms=900)
    assert agent.respond_transcript("s1", heard).reply.text.endswith("hello")


def test_build_agent_from_the_stub_config(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    agent = build_agent(cfg, repo_root / "scenarios")
    turn = agent.respond("s1", "thoda time chahiye")
    assert turn.reply.citations == ("policy-1",)
    assert turn.route == "small"
    # stub.yaml routes with rules: the agent under test gets the router and guard, as served
    assert isinstance(agent.manager.responder, RoutedResponder)
    assert agent.manager.responder.guard is not None


@pytest.mark.parametrize(("kind", "routed"), [("always_small", False), ("small_guarded", True)])
def test_build_agent_wires_routing_like_the_pipeline(
    repo_root: Path, kind: str, routed: bool
) -> None:
    data = load_pipeline_config(repo_root / "configs" / "stub.yaml").model_dump()
    data["llm"]["large"] = None
    data["routing"]["kind"] = kind
    agent = build_agent(PipelineConfig.model_validate(data), repo_root / "scenarios")
    assert isinstance(agent.manager.responder, RoutedResponder) is routed
