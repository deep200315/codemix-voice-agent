import pytest
from pydantic import ValidationError

from codemix.config.synth import SynthSpec
from codemix.domain.synth import Situation

SITUATION = Situation(key="dispute", description="Disputes the amount")


def test_needs_a_situation() -> None:
    with pytest.raises(ValidationError):
        SynthSpec(situations=())


def test_turn_range_is_ordered() -> None:
    with pytest.raises(ValidationError):
        SynthSpec(situations=(SITUATION,), min_turns=6, max_turns=4)
