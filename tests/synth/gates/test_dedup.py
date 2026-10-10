from collections.abc import Callable

from codemix.domain.synth import SynthRow
from codemix.synth.gates.dedup import DedupGate, jaccard, shingles

MakeRow = Callable[..., SynthRow]


def test_shingles_and_jaccard() -> None:
    a = shingles("aap kab tak payment karenge")
    assert ("aap", "kab", "tak") in a
    assert jaccard(a, a) == 1.0
    assert jaccard(a, shingles("bilkul alag baat hai yeh")) == 0.0
    assert shingles("ji") == {("ji",)}


def test_exact_duplicate_is_rejected(make_row: MakeRow) -> None:
    gate = DedupGate()
    assert gate(make_row(template_id="a")) is None
    rejection = gate(make_row(template_id="b"))
    assert rejection is not None
    assert rejection.reason == "duplicate"
    assert "a-0" in rejection.detail


def test_near_duplicate_differing_in_punctuation_and_case_is_rejected(make_row: MakeRow) -> None:
    gate = DedupGate()
    base = "Main samajh sakti hoon aap kab tak payment kar paayenge hum ek date fix kar lete hain"
    assert gate(make_row(base)) is None
    assert gate(make_row(base.upper() + "!!")) is not None


def test_distinct_rows_pass(make_row: MakeRow) -> None:
    gate = DedupGate()
    assert gate(make_row()) is None
    assert gate(make_row("Koi baat nahi, main kal subah aapko dobara call karungi")) is None
    assert gate(make_row(user="Maine pichle hafte hi poora payment kar diya tha")) is None


def test_rejected_rows_are_not_remembered(make_row: MakeRow) -> None:
    gate = DedupGate()
    row = make_row()
    gate.check(row)  # check() never records
    assert gate(row) is None
