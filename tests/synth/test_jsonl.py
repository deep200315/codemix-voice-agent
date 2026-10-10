import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from codemix.config.scenario import ScenarioConfig
from codemix.config.synth import SynthSpec
from codemix.domain.enums import Lang
from codemix.domain.synth import Situation, UnparsedRow
from codemix.synth.generator import generate
from codemix.synth.jsonl import read_jsonl, write_jsonl

FakeGen = Callable[[list[str]], Any]


def _spec() -> SynthSpec:
    return SynthSpec(
        situations=(Situation(key="dispute", description="Disputes the amount"),),
        langs=(Lang.HI_EN,),
        english_shares=(0.5,),
        moods=("calm",),
        age_bands=("41-60",),
    )


def test_jsonl_round_trip(
    tmp_path: Path,
    scenario: ScenarioConfig,
    fake_generator: FakeGen,
    good_dialogue_json: str,
) -> None:
    out = generate(scenario, 2, fake_generator([good_dialogue_json, "{oops"]), spec=_spec(), seed=0)
    path = write_jsonl(out, tmp_path / "synth.jsonl")
    assert read_jsonl(path) == out
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["kind"] == "row"


def test_unreadable_line_becomes_unparsed_row(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_text('{"template_id": "t9", "kind": "row"}\nnot json\n\n', encoding="utf-8")
    first, second = read_jsonl(path)
    assert isinstance(first, UnparsedRow) and first.template_id == "t9"
    assert isinstance(second, UnparsedRow) and second.template_id == "unknown"
    assert second.raw == "not json"
