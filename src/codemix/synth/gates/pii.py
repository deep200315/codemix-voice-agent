"""PII gate: synthetic data must not contain anything that looks like a real identifier."""

from codemix.domain.synth import Rejection, SynthRow
from codemix.synth.gates.base import all_turns
from codemix.text.pii import find_pii


def pii_gate(row: SynthRow) -> Rejection | None:
    """Reject on any PII match in any turn. The detail names kinds only, never the values."""
    kinds = sorted({m.kind.value for t in all_turns(row) for m in find_pii(t.text)})
    return Rejection(reason="pii", detail=", ".join(kinds)) if kinds else None
