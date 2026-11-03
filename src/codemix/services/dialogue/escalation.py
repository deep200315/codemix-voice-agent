"""Escalation rules from `ScenarioConfig.escalation` and the reply post-processor (Task 8).

All functions are pure so the turn router (Task 13) can reuse them as safety overrides.

The fallback cap: a turn answered "please say that again" is a fallback, whether the caller
was not heard (no speech, or ASR confidence under tau: `clarify_reply`) or the model's draft
was unusable (unparseable, or degenerate twice: `rephrase_reply`, or the parser's own Hindi
stand-in when no router replaced it). They all leave the caller repeating themselves, so they
share one streak; after `max_consecutive_fallbacks` of them in a row the next one becomes a
human handoff instead, so a bad stretch cannot loop "say that again" for the rest of the call.
"""

from codemix.components.llm.reply_parser import FALLBACK_TEXT
from codemix.config.scenario import EscalationRules, ScenarioConfig
from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Action, Emotion, Lang
from codemix.domain.reply import AgentReply
from codemix.services.dialogue.canned import clarify_reply, rephrase_reply
from codemix.services.dialogue.signals import Intent, TurnSignals


def next_angry_streak(streak: int, signals: TurnSignals) -> int:
    """Consecutive angry caller turns; any calm turn resets the count."""
    return streak + 1 if signals.angry else 0


def is_fallback_reply(reply: AgentReply, lang: Lang | None) -> bool:
    """True for the canned "please say that again" replies in `lang` (never a model reply)."""
    return reply in (clarify_reply(lang), rephrase_reply(lang)) or reply.text == FALLBACK_TEXT


def next_fallback_streak(streak: int, fallback: bool) -> int:
    """Consecutive fallback turns; any other reply (a model's, a handoff) resets the count."""
    return streak + 1 if fallback else 0


def fallback_cap_reason(streak: int, cap: int | None) -> str | None:
    """Why this fallback must go to a human instead: `streak` fallbacks already came before it."""
    if cap is None or streak < cap:
        return None
    return f"fallback_cap:{cap} ({streak} clarify/rephrase replies in a row)"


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
