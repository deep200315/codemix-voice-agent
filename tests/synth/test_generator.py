from collections.abc import Callable
from typing import Any

import pytest

from codemix.config.scenario import ScenarioConfig
from codemix.config.synth import SynthSpec
from codemix.domain.enums import Action, Emotion, Lang, Speaker
from codemix.domain.synth import Situation, SynthRow, UnparsedRow
from codemix.synth.generator import (
    DialogueParseError,
    build_prompt,
    generate,
    parse_dialogue,
)
from codemix.synth.templates import enumerate_templates

FakeGen = Callable[[list[str]], Any]


@pytest.fixture
def spec() -> SynthSpec:
    return SynthSpec(
        situations=(Situation(key="salary_delay", description="Salary is late this month"),),
        langs=(Lang.HI_EN,),
        english_shares=(0.3,),
        moods=("anxious", "angry"),
        age_bands=("26-40",),
    )


def test_parse_dialogue_yields_one_row_per_answered_agent_turn(
    spec: SynthSpec, good_dialogue_json: str
) -> None:
    template = enumerate_templates("collections", spec)[0]
    rows = parse_dialogue(good_dialogue_json, template, dialogue_id="d0")
    assert len(rows) == 2  # the opening agent turn has no user turn to answer
    first, second = rows
    assert [t.speaker for t in first.history] == [Speaker.AGENT, Speaker.USER]
    assert first.reply.emotion is Emotion.EMPATHETIC
    assert first.reply.citations == ("policy#grace",)
    assert second.reply.action is Action.SCHEDULE_CALLBACK
    assert len(second.history) == 4
    assert second.history[2].emotion is Emotion.EMPATHETIC  # agent turns keep their labels
    assert {r.template_id for r in rows} == {template.template_id}


def test_parse_dialogue_strips_code_fences(spec: SynthSpec, good_dialogue_json: str) -> None:
    template = enumerate_templates("collections", spec)[0]
    raw = f"Sure! Here it is:\n```json\n{good_dialogue_json}\n```"
    assert len(parse_dialogue(raw, template, dialogue_id="d0")) == 2


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        '{"turns": [{"speaker": "user", "text": "hi"}, ',
        '{"turns": [{"speaker": "robot", "text": "x"}, {"speaker": "agent", "text": "y"}]}',
        '{"turns": [{"speaker": "user", "text": "a"}, {"speaker": "agent", "text": "b", '
        '"emotion": "furious"}]}',
        '{"turns": [{"speaker": "user", "text": "only the caller talks"}]}',
        "[1, 2, 3]",
    ],
)
def test_parse_dialogue_rejects_malformed(spec: SynthSpec, raw: str) -> None:
    template = enumerate_templates("collections", spec)[0]
    with pytest.raises(DialogueParseError):
        parse_dialogue(raw, template, dialogue_id="d0")


def test_prompt_mentions_persona_situation_and_rules(
    spec: SynthSpec, scenario: ScenarioConfig
) -> None:
    template = enumerate_templates("collections", spec)[0]
    prompt = build_prompt(template, scenario)
    for needle in ("Salary is late", "hi-en", "30%", "Priya", "legal action", "schedule_callback"):
        assert needle in prompt
    assert "empathetic" in prompt and '"turns"' in prompt


def test_generate_with_fake_generator(
    spec: SynthSpec,
    scenario: ScenarioConfig,
    fake_generator: FakeGen,
    good_dialogue_json: str,
) -> None:
    gen = fake_generator([good_dialogue_json, "garbage", good_dialogue_json])
    out = generate(scenario, 3, gen, spec=spec, seed=7)
    assert len(gen.prompts) == 3
    rows = [r for r in out if isinstance(r, SynthRow)]
    bad = [r for r in out if isinstance(r, UnparsedRow)]
    assert len(rows) == 4 and len(bad) == 1
    assert bad[0].raw == "garbage"
    assert len({r.dialogue_id for r in rows}) == 2
    templates = {t.template_id for t in enumerate_templates("collections", spec)}
    assert {r.template_id for r in out} <= templates


def test_generate_is_deterministic_per_seed(
    spec: SynthSpec, scenario: ScenarioConfig, fake_generator: FakeGen, good_dialogue_json: str
) -> None:
    def run(seed: int) -> list[str]:
        gen = fake_generator([good_dialogue_json] * 4)
        generate(scenario, 4, gen, spec=spec, seed=seed)
        return list(gen.prompts)

    assert run(1) == run(1)
    assert run(1) != run(2)


def test_generate_covers_templates_before_repeating(
    spec: SynthSpec, scenario: ScenarioConfig, fake_generator: FakeGen, good_dialogue_json: str
) -> None:
    out = generate(scenario, 2, fake_generator([good_dialogue_json] * 2), spec=spec, seed=0)
    assert len({r.template_id for r in out}) == 2
