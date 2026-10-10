import pytest
from pydantic import ValidationError

from codemix.domain.enums import Lang
from codemix.domain.transcript import Transcript


@pytest.mark.parametrize("confidence", [-0.1, 1.01])
def test_confidence_is_bounded(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Transcript(text="kal", confidence=confidence, audio_ms=100)


def test_negative_audio_ms_rejected() -> None:
    with pytest.raises(ValidationError):
        Transcript(text="kal", confidence=0.9, audio_ms=-1)


def test_lang_tags_parse_from_strings() -> None:
    t = Transcript.model_validate(
        {"text": "kal pay karunga", "confidence": 0.8, "audio_ms": 900, "lang_tags": ["hi-en"]}
    )
    assert t.lang_tags == (Lang.HI_EN,)


def test_text_is_stripped() -> None:
    assert Transcript(text="  kal  ", confidence=1, audio_ms=0).text == "kal"
