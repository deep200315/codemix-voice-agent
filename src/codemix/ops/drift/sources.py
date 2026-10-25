"""What drift features are computed from: logged traffic, synthetic eval rows or ASR eval rows.

Each source becomes a `TurnSample`; a field the source cannot provide (synthetic text has no
ASR confidence, ASR rows have no session language) stays None.
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from codemix.domain.asr_eval import AsrUtterance
from codemix.domain.enums import Lang, Route, Speaker
from codemix.domain.synth import SynthRow
from codemix.domain.traffic import TrafficRecord

TurnSource = TrafficRecord | SynthRow | AsrUtterance

_ADAPTER: TypeAdapter[TurnSource] = TypeAdapter(TurnSource)


@dataclass(frozen=True)
class TurnSample:
    text: str
    lang: Lang | None = None
    asr_confidence: float | None = None
    latency_ms: float | None = None
    route: Route | None = None


def to_sample(src: TurnSource) -> TurnSample:
    if isinstance(src, TrafficRecord):
        t = src.transcript
        return TurnSample(
            text=t.text if t else "",
            lang=src.lang,
            asr_confidence=t.confidence if t else None,
            latency_ms=None if src.cold else src.latency_ms,  # cold calls pay model loads
            route=src.route,
        )
    if isinstance(src, SynthRow):
        caller = next((t.text for t in reversed(src.history) if t.speaker is Speaker.USER), "")
        return TurnSample(text=caller, lang=src.persona.lang)
    return TurnSample(text=src.hyp_raw, asr_confidence=src.confidence)


def read_sources(path: str | Path) -> list[TurnSource]:
    """A JSONL file of any mix of the three row types (blank lines skipped)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [_ADAPTER.validate_json(line) for line in lines if line.strip()]
