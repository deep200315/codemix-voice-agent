"""Emotion x language -> macOS `say` voice and prosody, sent as embedded speech commands.

`[[rate N]]` is words per minute, `[[pbas N]]` / `[[pmod N]]` pitch base / modulation (0-127),
`[[volm N]]` volume (0-1). Only the commands a voice honours are sent (`honours` in the YAML);
a voice that is not listed gets FALLBACK_COMMANDS (rate, plus `[[slnc ms]]` between sentences).
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from codemix.components.tts.say_backend import voice_key
from codemix.config.base import ConfigModel
from codemix.config.loader import load_yaml
from codemix.domain.enums import Emotion, Lang

DEFAULT_PROSODY_PATH = Path(__file__).with_name("say_prosody.yaml")

Command = Literal["rate", "pbas", "pmod", "volm", "slnc"]
FALLBACK_COMMANDS: frozenset[Command] = frozenset({"rate", "slnc"})
VoiceName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Prosody(ConfigModel):
    """One style; None leaves the voice's own setting."""

    rate: int = Field(ge=50, le=500, description="Words per minute")
    pbas: float | None = Field(default=None, ge=0, le=127, description="Pitch base")
    pmod: float | None = Field(default=None, ge=0, le=127, description="Pitch modulation")
    volm: float | None = Field(default=None, gt=0, le=1, description="Volume")


class SayProsody(ConfigModel):
    """`voices` is the default voice per Lang; `styles` must cover every Emotion x Lang."""

    voices: dict[Lang, VoiceName]
    honours: dict[VoiceName, frozenset[Command]] = Field(default_factory=dict)
    styles: dict[Emotion, dict[Lang, Prosody]]

    @model_validator(mode="after")
    def _complete(self) -> "SayProsody":
        missing = [f"voices/{lang}" for lang in Lang if lang not in self.voices]
        missing += [
            f"{emotion}/{lang}"
            for emotion in Emotion
            for lang in Lang
            if lang not in self.styles.get(emotion, {})
        ]
        if missing:
            raise ValueError(f"missing prosody entries: {', '.join(sorted(missing))}")
        return self

    def style(self, emotion: Emotion, lang: Lang) -> Prosody:
        return self.styles[emotion][lang]

    def honoured(self, voice: str) -> frozenset[Command]:
        """The embedded commands `voice` responds to."""
        by_key = {voice_key(name): commands for name, commands in self.honours.items()}
        return by_key.get(voice_key(voice), FALLBACK_COMMANDS)

    def commands(self, style: Prosody, voice: str, *, rate_scale: float = 1.0) -> str:
        """Embedded commands for `style`, e.g. "[[rate 145]] [[pbas 43]]"; ignored ones dropped."""
        honoured = self.honoured(voice)
        values: dict[Command, float | None] = {
            "rate": round(style.rate * rate_scale),
            "pbas": style.pbas,
            "pmod": style.pmod,
            "volm": style.volm,
        }
        return " ".join(
            f"[[{cmd} {value:g}]]"
            for cmd, value in values.items()
            if value is not None and cmd in honoured
        )


def load_prosody(path: str | Path | None = None) -> SayProsody:
    """Load and validate a prosody table; defaults to the packaged say_prosody.yaml."""
    return load_yaml(path or DEFAULT_PROSODY_PATH, SayProsody)
