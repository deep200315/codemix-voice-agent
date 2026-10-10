import pytest
from pydantic import TypeAdapter, ValidationError

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.synth import Candidate, Rejection, SynthPersona, SynthRow, UnparsedRow

PERSONA = SynthPersona(lang=Lang.HI_EN, english_share=0.4, mood="calm", age_band="26-40")


def _row() -> SynthRow:
    return SynthRow(
        template_id="t1",
        dialogue_id="t1-0",
        scenario="collections",
        persona=PERSONA,
        situation="salary_delay",
        history=(Turn(speaker=Speaker.USER, text="salary late hai"),),
        reply=AgentReply(text="Koi baat nahi"),
    )


def test_persona_bounds() -> None:
    with pytest.raises(ValidationError):
        SynthPersona(lang=Lang.HI_EN, english_share=1.5, mood="calm", age_band="26-40")


def test_candidate_union_round_trips_on_kind() -> None:
    adapter: TypeAdapter[Candidate] = TypeAdapter(Candidate)
    row = _row()
    raw = UnparsedRow(template_id="t1", scenario="collections", raw="{", error="eof")
    assert adapter.validate_json(row.model_dump_json()) == row
    assert adapter.validate_json(raw.model_dump_json()) == raw


def test_rejection_reason_is_closed() -> None:
    assert Rejection(reason="pii", detail="phone").reason == "pii"
    with pytest.raises(ValidationError):
        Rejection(reason="vibes", detail="")  # type: ignore[arg-type]
