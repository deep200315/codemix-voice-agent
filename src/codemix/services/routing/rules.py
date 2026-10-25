"""Safety overrides that run before any model choice (plan.md §6.2 "rules first").

Abuse, legal threats, self-harm cues and the angry streak hand the call to a human (the same
rules as `DialogueManager`, via `escalation.human_reason`). A transcript the ASR is unsure of
gets a clarifying question instead of an answer, with no LLM call.
"""

from codemix.config.scenario import EscalationRules
from codemix.domain.enums import Route
from codemix.domain.routing import RouteDecision, TurnFeatures
from codemix.services.dialogue.escalation import human_reason


def safety_override(
    features: TurnFeatures, *, tau: float, escalation: EscalationRules
) -> RouteDecision | None:
    """HUMAN or CLARIFY when a safety rule fires, else None (the router decides)."""
    reason = human_reason(features.intent, features.angry_streak, escalation)
    if reason is not None:
        return RouteDecision(route=Route.HUMAN, reason=reason, features=features)
    if features.asr_confidence < tau:
        return RouteDecision(
            route=Route.CLARIFY,
            reason=f"asr_confidence {features.asr_confidence:.2f} < tau {tau:.2f}",
            features=features,
        )
    return None
