from pathlib import Path

import pytest
import yaml

from codemix.components.tts.styles import DEFAULT_STYLES_PATH, EmotionStyles, load_styles
from codemix.config.loader import ConfigError
from codemix.domain.enums import Emotion, Lang


def test_every_emotion_has_a_style_for_hi_and_te() -> None:
    styles = load_styles()
    for emotion in Emotion:
        for lang in Lang:
            assert styles.describe(emotion, lang)
    assert set(styles.default) == set(Lang)


def test_styles_name_a_language_appropriate_speaker() -> None:
    styles = load_styles()
    assert all(styles.describe(e, Lang.HI_EN).startswith("Divya") for e in Emotion)
    assert all(styles.describe(e, Lang.TE_EN).startswith("Anju") for e in Emotion)
    assert "slow" in styles.describe(Emotion.EMPATHETIC, Lang.HI_EN)
    assert "never loud or angry" in styles.describe(Emotion.FIRM, Lang.HI_EN)


def test_missing_entry_fails_with_a_clear_message(tmp_path: Path) -> None:
    data = yaml.safe_load(DEFAULT_STYLES_PATH.read_text(encoding="utf-8"))
    del data["styles"]["firm"]["te-en"]
    del data["styles"]["apologetic"]
    path = tmp_path / "styles.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"missing style entries: apologetic/hi-en, .*firm/te-en"):
        load_styles(path)


def test_blank_description_is_rejected() -> None:
    raw = {
        "speakers": {lang.value: "V" for lang in Lang},
        "default": {lang.value: "x" for lang in Lang},
        "styles": {},
    }
    raw["styles"] = {e.value: {lang.value: "x" for lang in Lang} for e in Emotion}
    raw["styles"]["neutral"]["hi-en"] = "  "
    with pytest.raises(ValueError, match="at least 1 character"):
        EmotionStyles.model_validate(raw)


def test_baseline_description_ignores_emotion() -> None:
    styles = load_styles()
    assert styles.baseline(Lang.HI_EN) == styles.default[Lang.HI_EN].replace("{speaker}", "Divya")
    assert styles.baseline(Lang.HI_EN) != styles.describe(Emotion.CHEERFUL, Lang.HI_EN)


def test_speaker_is_a_parameter_with_the_table_as_default() -> None:
    styles = load_styles()
    assert styles.speakers == {Lang.HI_EN: "Divya", Lang.TE_EN: "Anju", Lang.TA_EN: "Jaya"}
    assert styles.describe(Emotion.FIRM, Lang.TE_EN, "Prakash").startswith("Prakash speaks")
    assert styles.baseline(Lang.TE_EN, "Kiran").startswith("Kiran speaks")  # any named speaker
    assert "{speaker}" not in styles.describe(Emotion.FIRM, Lang.TE_EN)
