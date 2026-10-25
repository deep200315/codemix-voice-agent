"""`traced_stage`: an ad-hoc OTel span, used as a decorator or as a context manager.

The pipeline's own stages are replayed from `Trace` (see tracing.py); this is for code that
wants a live span, e.g. a server handler or an offline job. Exceptions are recorded on the
span and re-raised.
"""

import functools
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from types import TracebackType
from typing import ParamSpec, TypeVar

from opentelemetry import trace as otel

from codemix.domain.trace import AttrValue

P = ParamSpec("P")
R = TypeVar("R")


class TracedStage:
    def __init__(
        self,
        name: str,
        *,
        tracer: otel.Tracer | None = None,
        attributes: Mapping[str, AttrValue] | None = None,
    ) -> None:
        self.name = str(name)
        self.tracer = tracer
        self.attributes: dict[str, AttrValue] = {"stage": self.name, **(attributes or {})}
        self._open: list[AbstractContextManager[otel.Span]] = []

    def _span(self) -> AbstractContextManager[otel.Span]:
        tracer = self.tracer or otel.get_tracer("codemix")  # global provider, resolved late
        return tracer.start_as_current_span(self.name, attributes=self.attributes)

    def __enter__(self) -> otel.Span:
        cm = self._span()
        self._open.append(cm)
        return cm.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        return self._open.pop().__exit__(exc_type, exc, tb)

    def __call__(self, fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with self._span():
                return fn(*args, **kwargs)

        return wrapper


def traced_stage(
    name: str,
    *,
    tracer: otel.Tracer | None = None,
    attributes: Mapping[str, AttrValue] | None = None,
) -> TracedStage:
    """`@traced_stage("lid")` or `with traced_stage("lid") as span: ...`."""
    return TracedStage(name, tracer=tracer, attributes=attributes)
