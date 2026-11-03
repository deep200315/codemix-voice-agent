from pathlib import Path

import pytest
import yaml

from codemix.components.tts.say_prosody import (
    DEFAULT_PROSODY_PATH,
    FALLBACK_COMMANDS,
    Prosody,
    load_prosody,
)
from codemix.config.loader import ConfigError
from codemix.domain.enums import Emotion, Lang


def test_every_emotion_has_prosody_for_every_language() -> None:
    table = load_prosody()
    for emotion in Emotion:
        for lang in Lang:
            assert table.style(emotion, lang).rate > 0
    assert table.voices == {Lang.HI_EN: "Lekha", Lang.TE_EN: "Geeta", Lang.TA_EN: "Vani"}


def test_emotions_move_rate_and_pitch_the_intended_way() -> None:
    table = load_prosody()
    for lang in Lang:
        s = {emotion: table.style(emotion, lang) for emotion in Emotion}
        neutral = s[Emotion.NEUTRAL]
        assert neutral.pbas is None and neutral.volm is None  # plain: the voice's own pitch
        rates = [s[e].rate for e in (Emotion.APOLOGETIC, Emotion.EMPATHETIC, Emotion.NEUTRAL)]
        assert rates == sorted(set(rates)) and s[Emotion.CHEERFUL].rate > neutral.rate
        assert s[Emotion.EMPATHETIC].volm and s[Emotion.APOLOGETIC].volm  # softer
        firm, cheerful = s[Emotion.FIRM].pbas, s[Emotion.CHEERFUL].pbas
        assert firm is not None and cheerful is not None and firm < cheerful


def test_missing_entry_fails_with_a_clear_message(tmp_path: Path) -> None:
    data = yaml.safe_load(DEFAULT_PROSODY_PATH.read_text(encoding="utf-8"))
    del data["styles"]["firm"]["te-en"]
    del data["styles"]["cheerful"]
    del data["voices"]["hi-en"]
    path = tmp_path / "prosody.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(
        ConfigError, match=r"missing prosody entries: cheerful/hi-en, .*firm/te-en, voices/hi-en"
    ):
        load_prosody(path)


def test_only_honoured_commands_are_sent() -> None:
    table = load_prosody()
    style = Prosody(rate=140, pbas=43, pmod=30, volm=0.85)
    # pmod is ignored by every voice on macOS 27, so it is never sent
    assert table.commands(style, "Lekha") == "[[rate 140]] [[pbas 43]] [[volm 0.85]]"
    assert table.commands(style, "Tara") == "[[rate 140]] [[pbas 43]]"  # Tara ignores volm


def test_unknown_voices_fall_back_to_rate_only() -> None:
    table = load_prosody()
    assert table.honoured("Zarvox") == FALLBACK_COMMANDS
    assert table.commands(Prosody(rate=140, pbas=43, volm=0.85), "Zarvox") == "[[rate 140]]"


def test_voice_lookup_ignores_case_and_the_locale_suffix() -> None:
    table = load_prosody()
    assert table.honoured("lekha") == table.honoured("Lekha")
    assert table.honoured("Rishi (English (India))") == table.honoured("Rishi")
    assert "pbas" in table.honoured("Rishi")


def test_rate_scale_multiplies_words_per_minute() -> None:
    table = load_prosody()
    assert table.commands(Prosody(rate=150), "Lekha", rate_scale=0.9) == "[[rate 135]]"


@pytest.mark.parametrize("field", [{"rate": 0}, {"pbas": 200}, {"volm": 1.5}, {"volm": 0}])
def test_out_of_range_values_are_rejected(field: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Prosody.model_validate({"rate": 150, **field})
