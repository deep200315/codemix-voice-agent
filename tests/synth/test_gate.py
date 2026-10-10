from collections.abc import Callable

from codemix.config.scenario import ScenarioConfig
from codemix.domain.synth import SynthRow, UnparsedRow
from codemix.synth.gate import gate

MakeRow = Callable[..., SynthRow]


def test_gate_composes_all_gates(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    good = make_row()
    rows = [
        good,
        UnparsedRow(template_id="t", scenario="collections", raw="{", error="bad json"),
        make_row("Aap mujhe 98765 43210 pe call kijiye, main wait karungi", template_id="p"),
        make_row("Paisa nahi diya toh police aa jayegi aapke ghar", template_id="q"),
        make_row(
            "Please tell me when you can make the payment for this month",
            "I do not have the money right now because my salary is late",
            template_id="l",
        ),
        make_row(template_id="dup"),
    ]
    result = gate(rows, scenario)
    assert result.kept == (good,)
    assert [r.rejection.reason for r in result.rejected] == [
        "schema",
        "pii",
        "policy",
        "language_mix",
        "duplicate",
    ]
    stats = result.stats
    assert stats.total == 6 and stats.kept == 1
    assert stats.rejected_by_reason["pii"] == 1
    assert stats.rejection_rate_by_reason["schema"] == 1 / 6
    assert set(stats.rejected_by_reason) == {"schema", "language_mix", "pii", "policy", "duplicate"}


def test_first_failing_gate_wins(scenario: ScenarioConfig, make_row: MakeRow) -> None:
    # Both PII and a threat: only one rejection, from the earlier gate.
    row = make_row("Call 9876543210 warna police bhej denge")
    (rejected,) = gate([row], scenario).rejected
    assert rejected.rejection.reason == "pii"


def test_empty_input(scenario: ScenarioConfig) -> None:
    result = gate([], scenario)
    assert result.kept == () and result.stats.total == 0
    assert result.stats.rejection_rate_by_reason["pii"] == 0.0
