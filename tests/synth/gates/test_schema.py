from collections.abc import Callable

from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Speaker
from codemix.domain.synth import SynthRow, UnparsedRow
from codemix.synth.gates.schema import SchemaGate

MakeRow = Callable[..., SynthRow]


def test_unparsed_row_is_rejected_as_schema(scenario: ScenarioConfig) -> None:
    raw = UnparsedRow(template_id="t", scenario="collections", raw="{not json", error="bad json")
    rejection = SchemaGate(scenario)(raw)
    assert rejection is not None
    assert rejection.reason == "schema"
    assert "bad json" in rejection.detail


def test_valid_row_passes(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    assert SchemaGate(scenario)(make_row()) is None


def test_action_outside_scenario_is_rejected(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    narrow = scenario.model_copy(update={"allowed_actions": (Action.CONTINUE,)})
    rejection = SchemaGate(narrow)(make_row(action=Action.END_CALL))
    assert rejection is not None and "end_call" in rejection.detail


def test_history_must_end_with_user(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    row = make_row(history=(Turn(speaker=Speaker.AGENT, text="Namaste ji"),))
    rejection = SchemaGate(scenario)(row)
    assert rejection is not None and rejection.reason == "schema"


def test_empty_history_is_rejected(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    rejection = SchemaGate(scenario)(make_row(history=()))
    assert rejection is not None and rejection.reason == "schema"
