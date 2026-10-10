"""TTS MOS-study inputs and rendered-sample manifest rows (Task 7, rated in Task 12)."""

from pathlib import Path

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Emotion, Lang


class TtsLine(DomainModel):
    """One agent line to synthesize."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    emotion: Emotion
    lang: Lang


class TtsLineBank(DomainModel):
    """YAML layout: emotion -> lang -> list of lines. Ids are derived, e.g. `firm-hi-en-03`."""

    lines: dict[Emotion, dict[Lang, list[str]]]

    def to_lines(self) -> list[TtsLine]:
        return [
            TtsLine(id=f"{emotion}-{lang}-{i:02d}", text=text, emotion=emotion, lang=lang)
            for emotion, by_lang in self.lines.items()
            for lang, texts in by_lang.items()
            for i, text in enumerate(texts, start=1)
        ]


class TtsSampleRow(DomainModel):
    """One JSONL line of a rendered-sample manifest; `audio_path` is relative to it."""

    id: str
    system: str = Field(description="Config name, e.g. baseline / improved (blind to raters)")
    text: str
    emotion: Emotion
    lang: Lang
    audio_path: Path
    sample_rate: int = Field(gt=0)
    duration_s: float = Field(ge=0.0)
