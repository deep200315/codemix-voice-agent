from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Lang


class Transcript(DomainModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    audio_ms: int = Field(ge=0)
    lang_tags: tuple[Lang, ...] = ()
