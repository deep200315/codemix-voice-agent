"""The stage-timing hook the dialogue layer accepts, so it never imports the tracer."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol

from codemix.domain.enums import StageName
from codemix.domain.trace import AttrValue


class SpanLike(Protocol):
    def set(self, key: str, value: AttrValue) -> None: ...


StageTimer = Callable[[StageName], AbstractContextManager[SpanLike]]


class _NullSpan:
    def set(self, key: str, value: AttrValue) -> None:
        return None


def null_timer(stage: StageName) -> AbstractContextManager[SpanLike]:
    """A timer that records nothing (text-only callers, unit tests)."""
    return nullcontext(_NullSpan())
