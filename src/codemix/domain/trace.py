from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.enums import StageName

AttrValue = str | int | float | bool


class StageSpan(DomainModel):
    stage: StageName
    ms: float = Field(ge=0.0)
    cold: bool = False
    model_version: str | None = None
    attributes: dict[str, AttrValue] = Field(default_factory=dict)


class Trace(DomainModel):
    trace_id: str
    spans: tuple[StageSpan, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_ms(self) -> float:
        return sum(s.ms for s in self.spans)

    def span(self, stage: StageName) -> StageSpan | None:
        return next((s for s in self.spans if s.stage is stage), None)
