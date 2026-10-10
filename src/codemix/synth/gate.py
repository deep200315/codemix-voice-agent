"""Quality gate: compose the per-row gates; the first rejection wins (plan.md §3.1)."""

from collections.abc import Iterable

from codemix.config.scenario import ScenarioConfig
from codemix.domain.synth import GateResult, RejectedRow, SynthRow, UnparsedRow
from codemix.interfaces.judge import Judge
from codemix.synth.gates.base import Gate
from codemix.synth.gates.dedup import DedupGate
from codemix.synth.gates.language_mix import LanguageMixGate
from codemix.synth.gates.pii import pii_gate
from codemix.synth.gates.policy import PolicyGate
from codemix.synth.gates.schema import SchemaGate


def default_gates(scenario: ScenarioConfig, *, judge: Judge | None = None) -> list[Gate]:
    """Cheap checks first, the optional LLM judge late, stateful dedup last."""
    return [pii_gate, PolicyGate(scenario, judge=judge), LanguageMixGate(), DedupGate()]


def gate(
    rows: Iterable[SynthRow | UnparsedRow],
    scenario: ScenarioConfig,
    *,
    judge: Judge | None = None,
    gates: list[Gate] | None = None,
) -> GateResult:
    """Split rows into kept and rejected. `gates` overrides the content gates after schema."""
    schema = SchemaGate(scenario)
    content = gates if gates is not None else default_gates(scenario, judge=judge)
    kept: list[SynthRow] = []
    rejected: list[RejectedRow] = []
    for row in rows:
        rejection = schema(row)
        if rejection is None and isinstance(row, SynthRow):
            rejection = next((r for g in content if (r := g(row)) is not None), None)
        if rejection is None and isinstance(row, SynthRow):
            kept.append(row)
        elif rejection is not None:
            rejected.append(RejectedRow(row=row, rejection=rejection))
    return GateResult(kept=tuple(kept), rejected=tuple(rejected))
