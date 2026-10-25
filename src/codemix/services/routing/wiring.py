"""Builds the routed responder a pipeline config asks for."""

from codemix.components.factory import PipelineComponents
from codemix.config.routing import RouterConfig
from codemix.config.scenario import ScenarioConfig
from codemix.services.guard.guard import Guard
from codemix.services.routing.responder import RoutedResponder
from codemix.services.routing.turn_router import TurnRouter


def build_routed_responder(
    routing: RouterConfig, parts: PipelineComponents, scenario: ScenarioConfig, *, k: int
) -> RoutedResponder | None:
    """None for the `always_small` baseline (or with no large model): plain RAG + one LLM."""
    if routing.kind == "always_small" or parts.llm_large is None:
        return None
    router = TurnRouter(routing, escalation=scenario.escalation)
    guard = Guard.for_scenario(scenario)
    return RoutedResponder(parts.llm_small, parts.llm_large, parts.retriever, router, guard, k=k)
