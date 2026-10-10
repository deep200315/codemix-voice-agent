from collections.abc import Callable

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.synth import SynthRow
from codemix.synth.gates.pii import pii_gate

MakeRow = Callable[..., SynthRow]


def test_phone_number_in_reply_is_rejected(make_row: MakeRow) -> None:
    rejection = pii_gate(make_row("Aap 9876543210 pe call back kar lijiye"))
    assert rejection is not None
    assert rejection.reason == "pii"
    assert "phone" in rejection.detail
    assert "9876543210" not in rejection.detail  # never echo the PII itself


def test_pii_in_history_is_rejected(make_row: MakeRow) -> None:
    row = make_row(history=(Turn(speaker=Speaker.USER, text="mera PAN ABCDE1234F hai"),))
    rejection = pii_gate(row)
    assert rejection is not None and rejection.reason == "pii"


def test_clean_row_with_amounts_passes(make_row: MakeRow) -> None:
    assert pii_gate(make_row("Aapka 2000 ka EMI hai, total 1,50,000 baki hai")) is None
