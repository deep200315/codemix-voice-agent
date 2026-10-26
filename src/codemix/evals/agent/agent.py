"""The agent under test: one caller utterance in, one agent turn out (plan.md §7).

`DialogueAgent` adapts the dialogue manager, so swapping its `Responder` (e.g. Task 13's turn
router) is all it takes to evaluate a different agent. `build_agent` wires the config's
routing the way the pipeline does, so a routed config is evaluated with its router and guard.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import Field

from codemix.components.factory import build_llm, build_retriever
from codemix.config.loader import load_scenario
from codemix.config.pipeline import PipelineConfig
from codemix.domain.base import DomainModel
from codemix.domain.enums import Route, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.trace import Trace
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.manager import DialogueManager, DialogueStep
from codemix.services.dialogue.responder import Responder
from codemix.services.dialogue.retrieval_query import DEFAULT_K
from codemix.services.pipeline.tracer import Tracer
from codemix.services.routing.wiring import routed_responder


class AgentTurn(DomainModel):
    reply: AgentReply
    route: str | None = None  # Route value ("small", "large", "human", "clarify")
    latency_ms: float = Field(default=0.0, ge=0.0)
    escalation: str | None = None  # dialogue rule that forced a human handoff


@runtime_checkable
class AgentUnderTest(Protocol):
    def respond(self, session_id: str, caller_text: str) -> AgentTurn: ...


@runtime_checkable
class TranscriptAgent(Protocol):
    """Optional audio-mode entry point that keeps the ASR confidence (CLARIFY routing)."""

    def respond_transcript(self, session_id: str, transcript: Transcript) -> AgentTurn: ...


def route_of(step: DialogueStep, trace: Trace) -> str | None:
    """Rules handoff -> human; else a span's `route` attribute; else small if an LLM ran."""
    if step.escalation is not None:
        return Route.HUMAN.value
    for span in trace.spans:
        route = span.attributes.get("route")
        if isinstance(route, str):
            return route
    return Route.SMALL.value if trace.span(StageName.LLM) is not None else None


class DialogueAgent:
    def __init__(
        self, manager: DialogueManager, *, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.manager = manager
        self._clock = clock
        self._tracer = Tracer()

    def respond(self, session_id: str, caller_text: str) -> AgentTurn:
        transcript = Transcript(text=caller_text, confidence=1.0, audio_ms=0)
        return self.respond_transcript(session_id, transcript)

    def respond_transcript(self, session_id: str, transcript: Transcript) -> AgentTurn:
        rec = self._tracer.trace()
        t0 = self._clock()
        step = self.manager.run_turn(session_id, transcript, timer=rec.stage)
        ms = max(0.0, 1000 * (self._clock() - t0))
        return AgentTurn(
            reply=step.reply,
            route=route_of(step, rec.build()),
            latency_ms=ms,
            escalation=step.escalation,
        )


def build_agent(
    cfg: PipelineConfig,
    scenarios_dir: str | Path = "scenarios",
    *,
    responder: Responder | None = None,
) -> DialogueAgent:
    """The config's dialogue stack behind a dialogue manager (text in, reply out).

    That is the small LLM + retriever, plus the turn router and guard (and the large LLM) when
    `cfg.routing` asks for them; `responder` overrides the wiring.
    """
    scenario = load_scenario(cfg.scenario, scenarios_dir)
    small, retriever = build_llm(cfg.llm.small), build_retriever(cfg.retriever)
    k = getattr(cfg.retriever, "k", DEFAULT_K)
    if responder is None:
        large = build_llm(cfg.llm.large) if cfg.llm.large else None
        responder = routed_responder(cfg.routing, small, large, retriever, scenario, k=k)
    return DialogueAgent(DialogueManager(scenario, small, retriever, k=k, responder=responder))
