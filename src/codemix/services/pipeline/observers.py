"""Hook for code that watches finished turns (telemetry, shadow scoring) without touching them."""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from codemix.services.pipeline.pipeline import PipelineResult


@runtime_checkable
class PipelineObserver(Protocol):
    def on_result(self, result: "PipelineResult", *, session_id: str) -> None: ...
