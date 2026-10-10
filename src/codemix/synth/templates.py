"""Enumerate dialogue templates as scenario x persona x situation (plan.md §3.1)."""

import hashlib
import itertools
import json

from codemix.config.synth import SynthSpec
from codemix.domain.synth import DialogueTemplate, Situation, SynthPersona


def template_id_for(scenario: str, persona: SynthPersona, situation: Situation) -> str:
    """Stable id from the template's components; independent of enumeration order."""
    key = json.dumps(
        {
            "scenario": scenario,
            "persona": persona.model_dump(mode="json"),
            "situation": situation.key,
        },
        sort_keys=True,
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def enumerate_templates(scenario: str, spec: SynthSpec) -> list[DialogueTemplate]:
    """Every combination of the spec's axes, in a deterministic order."""
    out = []
    for situation, lang, share, mood, age in itertools.product(
        spec.situations, spec.langs, spec.english_shares, spec.moods, spec.age_bands
    ):
        persona = SynthPersona(lang=lang, english_share=share, mood=mood, age_band=age)
        out.append(
            DialogueTemplate(
                template_id=template_id_for(scenario, persona, situation),
                scenario=scenario,
                persona=persona,
                situation=situation,
            )
        )
    return out
