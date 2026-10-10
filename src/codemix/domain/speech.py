from pydantic import Field, model_validator

from codemix.domain.base import DomainModel


class SpeechSegment(DomainModel):
    """A span of detected speech, in milliseconds from the start of the audio."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "SpeechSegment":
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be >= start_ms")
        return self
