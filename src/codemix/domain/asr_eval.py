"""ASR benchmark manifests and reports (Task 3)."""

from datetime import datetime
from pathlib import Path

from pydantic import Field, computed_field, model_validator

from codemix.domain.base import DomainModel


class AsrManifestRow(DomainModel):
    """One JSONL line of an ASR manifest. Times slice a long recording, if given."""

    id: str
    audio_path: Path
    text: str = Field(min_length=1)
    tags: tuple[str, ...] = ()
    start_s: float | None = Field(default=None, ge=0.0)
    end_s: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _ordered(self) -> "AsrManifestRow":
        if self.start_s is not None and self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("end_s must be > start_s")
        return self


class ErrorCounts(DomainModel):
    hits: int = Field(ge=0)
    substitutions: int = Field(ge=0)
    deletions: int = Field(ge=0)
    insertions: int = Field(ge=0)

    @property
    def ref_words(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def rate(self) -> float:
        errors = self.substitutions + self.deletions + self.insertions
        return errors / self.ref_words if self.ref_words else 0.0


class AsrUtterance(DomainModel):
    id: str
    tags: tuple[str, ...]
    audio_s: float
    ref_norm: str
    hyp_norm: str
    hyp_raw: str
    confidence: float


class AsrSliceMetrics(DomainModel):
    n_utterances: int
    audio_s: float
    wer: float = Field(description="Script-preserving WER on normalize(text)")
    wer_scoring: float = Field(description="WER on normalize(text, for_scoring=True)")
    cer: float
    errors: ErrorCounts = Field(description="Word-level breakdown behind `wer`")


class AsrReport(DomainModel):
    config_name: str
    model: str
    manifest: str
    created_at: datetime
    decode_s: float = Field(ge=0.0)
    overall: AsrSliceMetrics
    slices: dict[str, AsrSliceMetrics]
    utterances: tuple[AsrUtterance, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rtf(self) -> float:
        """Real-time factor: decode time / audio time (lower is faster)."""
        return self.decode_s / self.overall.audio_s if self.overall.audio_s else 0.0
