"""Escalation rules from `ScenarioConfig.escalation` and the reply post-processor (Task 8).

All functions are pure so the turn router (Task 13) can reuse them as safety overrides.
"""

from codemix.config.scenario import EscalationRules, ScenarioConfig
from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Action, Emotion
from codemix.domain.reply import AgentReply
from codemix.services.dialogue.signals import Intent, TurnSignals


def next_angry_streak(streak: int, signals: TurnSignals) -> int:
    """Consecutive angry caller turns; any calm turn resets the count."""
    return streak + 1 if signals.angry else 0


def escalation_reason(
    state: SessionState, signals: TurnSignals, rules: EscalationRules
) -> str | None:
    """Why this turn must go to a human, or None. `state` already counts this turn."""
    if state.escalated:
        return "already_escalated"
    return human_reason(signals.intent, state.angry_streak, rules)


def human_reason(intent: str, angry_streak: int, rules: EscalationRules) -> str | None:
    """The per-turn handoff rules (human intents, angry streak); the turn router reuses this."""
    if intent in rules.human_on_intents:
        return f"intent:{intent}"
    if angry_streak >= rules.angry_turns_to_human:
        return f"angry_streak:{angry_streak}"
    return None


def postprocess_reply(
    reply: AgentReply, signals: TurnSignals, scenario: ScenarioConfig
) -> AgentReply:
    """Enforce tone and action policy on an LLM reply, whatever the model returned."""
    update: dict[str, object] = {}
    if signals.intent is Intent.ALREADY_PAID and reply.emotion is Emotion.FIRM:
        update["emotion"] = Emotion.EMPATHETIC
    if reply.action not in scenario.allowed_actions:
        update["action"] = Action.CONTINUE
    return reply.model_copy(update=update) if update else reply
