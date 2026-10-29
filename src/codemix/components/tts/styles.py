"""Emotion x language -> Indic Parler-TTS style description (plan.md §2.2, Task 7)."""

from pathlib import Path
from typing import Annotated

from pydantic import StringConstraints, model_validator

from codemix.config.base import ConfigModel
from codemix.config.loader import load_yaml
from codemix.domain.enums import Emotion, Lang

DEFAULT_STYLES_PATH = Path(__file__).with_name("emotion_styles.yaml")

Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class EmotionStyles(ConfigModel):
    """`default` is the fixed baseline caption; `styles` must cover every Emotion x Lang.

    Captions name the voice as `{speaker}`, filled from `speakers` per language unless the
    caller passes one (ParlerTTSConfig.speakers), so switching voices is a config change.
    """

    speakers: dict[Lang, Description]
    default: dict[Lang, Description]
    styles: dict[Emotion, dict[Lang, Description]]

    @model_validator(mode="after")
    def _complete(self) -> "EmotionStyles":
        missing = [f"speakers/{lang}" for lang in Lang if lang not in self.speakers]
        missing += [f"default/{lang}" for lang in Lang if lang not in self.default]
        missing += [
            f"{emotion}/{lang}"
            for emotion in Emotion
            for lang in Lang
            if lang not in self.styles.get(emotion, {})
        ]
        if missing:
            raise ValueError(f"missing style entries: {', '.join(sorted(missing))}")
        return self

    def describe(self, emotion: Emotion, lang: Lang, speaker: str | None = None) -> str:
        """The improved, emotion-aware description."""
        return self._fill(self.styles[emotion][lang], lang, speaker)

    def baseline(self, lang: Lang, speaker: str | None = None) -> str:
        """The fixed description used when emotion control is off."""
        return self._fill(self.default[lang], lang, speaker)

    def _fill(self, caption: str, lang: Lang, speaker: str | None) -> str:
        return caption.replace("{speaker}", speaker or self.speakers[lang])


def load_styles(path: str | Path | None = None) -> EmotionStyles:
    """Load and validate a style table; defaults to the packaged emotion_styles.yaml."""
    return load_yaml(path or DEFAULT_STYLES_PATH, EmotionStyles)
