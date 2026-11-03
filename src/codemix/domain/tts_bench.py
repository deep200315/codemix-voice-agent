"""`codemix eval-tts` results: one protocol for every voice (latency, intelligibility, pitch)."""

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Emotion, Lang
from codemix.domain.latency_eval import LatencyStats


class TtsBenchRow(DomainModel):
    """One rendered line. The score fields are None until the Whisper round trip has run."""

    id: str
    emotion: Emotion
    lang: Lang
    english: bool = Field(description="No native-script word: an English line in an Indic voice")
    text: str = Field(description="The line as written (native script, English in Latin)")
    reference_native: str = Field(
        description="The line in the production front end's native-script spelling"
    )
    audio_path: Path = Field(description="Loudness-matched clip, relative to the run folder")
    sample_rate: int = Field(gt=0)
    duration_s: float = Field(ge=0.0)
    chunks: int = Field(ge=0, description="Chunks the voice streamed (one per sentence)")
    ttfa_ms: float = Field(ge=0.0, description="Call to first audio chunk")
    synth_ms: float = Field(ge=0.0, description="Call to last audio chunk")
    rtf: float | None = Field(default=None, ge=0.0, description="synth time / audio time")
    hyp: str | None = Field(default=None, description="Whisper's transcript, scoring-normalized")
    cer_latin: float | None = Field(default=None, ge=0.0, description="Against `text`")
    cer_native: float | None = Field(default=None, ge=0.0, description="Against `reference_native`")
    cer_best: float | None = Field(default=None, ge=0.0, description="The lower of the two")
    f0_median_hz: float | None = Field(default=None, gt=0.0)

    @property
    def scored(self) -> bool:
        return self.cer_best is not None


class TtsBenchSlice(DomainModel):
    """Means over a group of lines (all, one language, its code-mixed or English lines)."""

    name: str
    n: int = Field(ge=1)
    n_scored: int = Field(ge=0)
    cer_best: float | None = None
    cer_latin: float | None = None
    cer_native: float | None = None
    f0_median_hz: float | None = None
    ttfa: LatencyStats
    rtf_mean: float | None = None


class TtsBenchReport(DomainModel):
    config_name: str
    tts_kind: str
    tts_config: dict[str, Any] = Field(description="The voice's config as run (no secrets in it)")
    voice: str | None = Field(default=None, description="The voice override, if one was given")
    lines_path: str
    run_dir: str = Field(description="Clips + manifest.jsonl, e.g. for an external NISQA pass")
    whisper_model: str | None = Field(default=None, description="None = not scored")
    warmup: bool
    created_at: datetime
    slices: tuple[TtsBenchSlice, ...]
    rows: tuple[TtsBenchRow, ...]
