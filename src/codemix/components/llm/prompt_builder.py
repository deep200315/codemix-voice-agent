"""Builds chat messages for the dialogue LLM from a scenario pack, history and RAG context.

The system message carries persona, policy, the retrieved chunks with their ids (so the model
can cite them), the language-mix instruction and the exact reply JSON schema. Agent turns are
rendered back as reply JSON so the model keeps answering in the same format.
"""

import json
from collections.abc import Sequence

from codemix.components.llm.schema import reply_schema
from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion, Lang, Speaker
from codemix.domain.llm import Message
from codemix.domain.retrieval import Chunk

LANG_NAMES: dict[Lang, str] = {
    Lang.HI_EN: "Hinglish (Hindi-English code-mixed)",
    Lang.TE_EN: "Tenglish (Telugu-English code-mixed)",
    Lang.TA_EN: "Tanglish (Tamil-English code-mixed)",
}
OPENING_USER_MESSAGE = "(The call has just connected. Greet the caller and say why you called.)"


def build_messages(
    scenario: ScenarioConfig,
    system_prompt: str,
    history: Sequence[Turn],
    context: Sequence[Chunk],
) -> list[Message]:
    """System message followed by the conversation so far, oldest first."""
    system = "\n\n".join(
        part
        for part in (
            system_prompt.strip(),
            _persona(scenario),
            _policy(scenario),
            _language(scenario, history),
            _context(context),
            _output_format(scenario),
        )
        if part
    )
    turns = [_turn_message(t) for t in history] or [
        Message(role="user", content=OPENING_USER_MESSAGE)
    ]
    return [Message(role="system", content=system), *turns]


def caller_lang(scenario: ScenarioConfig, history: Sequence[Turn]) -> Lang:
    """Language of the latest caller turn that has one, else the persona default."""
    for turn in reversed(history):
        if turn.speaker is Speaker.USER and turn.lang is not None:
            return turn.lang
    return scenario.persona.language_mix


def _persona(s: ScenarioConfig) -> str:
    return (
        f"## Persona\nYou are {s.persona.name}. Tone: {s.persona.tone}.\nScenario: {s.description}"
    )


def _policy(s: ScenarioConfig) -> str:
    lines = [
        "## Policy",
        "- Use only facts from the policy context below; never invent amounts, dates or rules.",
        '- Put the ids of the context chunks you relied on in "citations".',
    ]
    if s.forbidden_phrases:
        lines.append("- Never say: " + ", ".join(f'"{p}"' for p in s.forbidden_phrases) + ".")
    if Action.ESCALATE_HUMAN in s.allowed_actions:
        intents = ", ".join(i.replace("_", " ") for i in s.escalation.human_on_intents)
        lines.append(
            f'- Use action "escalate_human" on {intents}, or after '
            f"{s.escalation.angry_turns_to_human} angry caller turns in a row."
        )
    return "\n".join(lines)


def _language(s: ScenarioConfig, history: Sequence[Turn]) -> str:
    # This wording is what every SFT row was rendered with, so it stays for train/serve
    # parity. Caller turns reach the model romanized (services/dialogue/manager.py), so
    # "their script" is Latin; the adapter copies the caller's script whatever this says.
    # The example words come from the scenario (collections: EMI, due date, payment).
    lang = caller_lang(s, history)
    examples = ", ".join(s.loanword_examples)
    return (
        "## Language\n"
        f"Reply in the caller's language mix: {LANG_NAMES.get(lang, lang.value)}. "
        f"Mirror their script and keep English words they use ({examples}) as is. "
        "Keep replies short: one or two spoken sentences."
    )


def _context(context: Sequence[Chunk]) -> str:
    if not context:
        return "## Policy context\n(none retrieved: do not state policy details; cite nothing)"
    items = [f"[{c.id}]{f' ({c.source})' if c.source else ''} {c.text}" for c in context]
    return "## Policy context\n" + "\n".join(items)


def _output_format(s: ScenarioConfig) -> str:
    schema = json.dumps(reply_schema(s.allowed_actions), ensure_ascii=False)
    actions = ", ".join(a.value for a in Action if a in s.allowed_actions)
    emotions = ", ".join(e.value for e in Emotion)
    return (
        "## Output format\n"
        "Respond with exactly one JSON object and nothing else (no prose, no code fences), "
        f"matching this JSON schema:\n{schema}\n"
        f"Allowed emotion values: {emotions}.\nAllowed action values: {actions}."
    )


def _turn_message(turn: Turn) -> Message:
    if turn.speaker is Speaker.USER:
        return Message(role="user", content=turn.text)
    payload: dict[str, object] = {
        "text": turn.text,
        "emotion": (turn.emotion or Emotion.NEUTRAL).value,
        "action": (turn.action or Action.CONTINUE).value,
        "citations": [],
    }
    return Message(role="assistant", content=json.dumps(payload, ensure_ascii=False))
