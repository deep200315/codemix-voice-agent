"""`scenarios/<name>/synth.yaml`: the axes the synthetic dialogue templates are built from."""

from pathlib import Path

from pydantic import Field, model_validator

from codemix.config.base import ConfigModel
from codemix.config.loader import load_yaml
from codemix.domain.enums import Lang
from codemix.domain.synth import Situation


class SynthSpec(ConfigModel):
    situations: tuple[Situation, ...] = Field(min_length=1)
    langs: tuple[Lang, ...] = (Lang.HI_EN,)
    english_shares: tuple[float, ...] = (0.3, 0.5, 0.7)
    moods: tuple[str, ...] = ("calm",)
    age_bands: tuple[str, ...] = ("26-40",)
    min_turns: int = Field(default=4, ge=2)
    max_turns: int = Field(default=8, ge=2)

    @model_validator(mode="after")
    def _turn_range(self) -> "SynthSpec":
        if self.min_turns > self.max_turns:
            raise ValueError("min_turns must be <= max_turns")
        return self


def load_synth_spec(name: str, scenarios_dir: str | Path = "scenarios") -> SynthSpec:
    return load_yaml(Path(scenarios_dir) / name / "synth.yaml", SynthSpec)
