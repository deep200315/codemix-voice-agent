"""Builds the routed responder a pipeline config asks for (the pipeline, agent evals, shadow)."""

from codemix.components.factory import PipelineComponents
from codemix.config.routing import RouterConfig
from codemix.config.scenario import ScenarioConfig
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.guard.guard import Guard
from codemix.services.routing.responder import RoutedResponder
from codemix.services.routing.turn_router import TurnRouter


def routed_responder(
    routing: RouterConfig,
    small: LLM,
    large: LLM | None,
    retriever: Retriever,
    scenario: ScenarioConfig,
    *,
    k: int,
) -> RoutedResponder | None:
    """None for the `always_small` baseline (or with no large model): plain RAG + one LLM.

    `small_guarded` routes with the small model in both slots, so the safety rules and the
    guard run without a large model.
    """
    if routing.kind == "small_guarded":
        large = small
    if routing.kind == "always_small" or large is None:
        return None
    router = TurnRouter(routing, escalation=scenario.escalation)
    return RoutedResponder(small, large, retriever, router, Guard.for_scenario(scenario), k=k)


def build_routed_responder(
    routing: RouterConfig, parts: PipelineComponents, scenario: ScenarioConfig, *, k: int
) -> RoutedResponder | None:
    return routed_responder(
        routing, parts.llm_small, parts.llm_large, parts.retriever, scenario, k=k
    )
