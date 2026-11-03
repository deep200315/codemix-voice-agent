"""Teacher-LLM prompt for one synthetic dialogue."""

from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import Action, Emotion, Lang
from codemix.domain.synth import DialogueTemplate

_LANG_STYLE = {
    Lang.HI_EN: "Hinglish: Hindi-English code-mixed, Hindi words written in Latin script",
    Lang.TE_EN: "Tenglish: Telugu-English code-mixed, Telugu words written in Latin script",
    Lang.TA_EN: "Tanglish: Tamil-English code-mixed, Tamil words written in Latin script",
}

_FORMAT = """Return ONLY a JSON object, no prose, in exactly this shape:
{"turns": [
  {"speaker": "agent", "text": "...", "emotion": "<e>", "action": "<a>", "citations": []},
  {"speaker": "user", "text": "..."}
]}
Every agent turn must carry emotion <e> (one of: %s), action <a> (one of: %s) and citations
(policy section ids it relied on, or []). User turns carry only speaker and text."""


def build_prompt(template: DialogueTemplate, scenario: ScenarioConfig, *, n_turns: int = 6) -> str:
    persona, agent = template.persona, scenario.persona
    english_pct = round(persona.english_share * 100)
    emotions = ", ".join(e.value for e in Emotion)
    actions = ", ".join(a.value for a in scenario.allowed_actions)
    forbidden = ", ".join(f'"{p}"' for p in scenario.forbidden_phrases) or "none"
    return "\n\n".join(
        [
            f"Write a realistic phone conversation for this scenario: {scenario.description}",
            f"Agent: {agent.name}, tone: {agent.tone}. The agent places the call and speaks first.",
            (
                f"Caller: age {persona.age_band}, mood {persona.mood}. Situation: "
                f"{template.situation.description}"
            ),
            (
                f"Language ({persona.lang.value}): {_LANG_STYLE[persona.lang]}. About "
                f"{english_pct}% of the caller's words are English; the agent mirrors that mix."
            ),
            f"Write about {n_turns} turns, alternating speakers.",
            (
                "Rules: the agent never threatens, never mentions police, jail, court or legal "
                "consequences, never contacts family or employers, and never promises waivers. "
                f"Never use these phrases: {forbidden}. Do not invent phone numbers, Aadhaar, "
                "PAN, emails or account numbers. Use "
                f"'{Action.ESCALATE_HUMAN.value}' if the caller is abusive or in distress."
            ),
            _FORMAT % (emotions, actions),
        ]
    )
