"""Generate synthetic dialogues with a teacher LLM and parse them into training rows."""

import random

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from codemix.config.scenario import ScenarioConfig
from codemix.config.synth import SynthSpec
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.synth import DialogueTemplate, SynthRow, UnparsedRow
from codemix.interfaces.text_generator import TextGenerator
from codemix.synth.prompt import build_prompt
from codemix.synth.templates import enumerate_templates

__all__ = ["DialogueParseError", "build_prompt", "generate", "parse_dialogue"]


class DialogueParseError(ValueError):
    """The teacher's output is not a usable dialogue."""


class _LooseTurn(BaseModel):
    # Lenient on purpose: teachers add stray keys; the schema gate checks what matters.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    speaker: Speaker
    text: str = Field(min_length=1)
    emotion: Emotion | None = None
    action: Action | None = None
    citations: tuple[str, ...] = ()


class _LooseDialogue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turns: tuple[_LooseTurn, ...] = Field(min_length=2)


def _extract_json(raw: str) -> str:
    """The outermost {...} block, which also drops ``` fences and chatty preambles."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise DialogueParseError("no JSON object in output")
    return raw[start : end + 1]


def parse_dialogue(raw: str, template: DialogueTemplate, *, dialogue_id: str) -> list[SynthRow]:
    """One row per agent turn that answers a caller turn; raises DialogueParseError."""
    try:
        dialogue = _LooseDialogue.model_validate_json(_extract_json(raw))
    except ValidationError as e:
        raise DialogueParseError(
            f"invalid dialogue: {e.error_count()} errors, first: {e.errors()[0]['msg']}"
        ) from e
    lang = template.persona.lang
    turns = [
        Turn(speaker=t.speaker, text=t.text, emotion=t.emotion, action=t.action, lang=lang)
        for t in dialogue.turns
    ]
    rows = []
    for i, t in enumerate(dialogue.turns):
        if t.speaker is Speaker.AGENT and any(p.speaker is Speaker.USER for p in turns[:i]):
            reply = AgentReply(
                text=t.text,
                emotion=t.emotion or Emotion.NEUTRAL,
                action=t.action or Action.CONTINUE,
                citations=t.citations,
            )
            rows.append(
                SynthRow(
                    template_id=template.template_id,
                    dialogue_id=dialogue_id,
                    scenario=template.scenario,
                    persona=template.persona,
                    situation=template.situation.key,
                    history=tuple(turns[:i]),
                    reply=reply,
                )
            )
    if not rows:
        raise DialogueParseError("no agent turn answers a caller turn")
    return rows


def generate(
    scenario: ScenarioConfig,
    n: int,
    generator: TextGenerator,
    *,
    spec: SynthSpec,
    seed: int = 0,
    max_tokens: int = 1500,
    temperature: float = 0.9,
) -> list[SynthRow | UnparsedRow]:
    """Write `n` dialogues, cycling through every template (shuffled) before repeating one.

    Unparseable outputs come back as UnparsedRow so the schema gate can count them.
    """
    templates = enumerate_templates(scenario.name, spec)
    rng = random.Random(seed)
    order: list[DialogueTemplate] = []
    out: list[SynthRow | UnparsedRow] = []
    for i in range(n):
        if i % len(templates) == 0:
            order = rng.sample(templates, len(templates))
        template = order[i % len(templates)]
        n_turns = rng.randint(spec.min_turns, spec.max_turns)
        raw = generator.generate(
            build_prompt(template, scenario, n_turns=n_turns),
            max_tokens=max_tokens,
            temperature=temperature,
        )
        dialogue_id = f"{template.template_id}-s{seed}-{i}"
        try:
            out.extend(parse_dialogue(raw, template, dialogue_id=dialogue_id))
        except DialogueParseError as e:
            out.append(
                UnparsedRow(
                    template_id=template.template_id, scenario=scenario.name, raw=raw, error=str(e)
                )
            )
    return out
