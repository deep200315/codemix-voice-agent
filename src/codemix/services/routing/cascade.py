"""Cascade fallback (plan.md §6.2): a small-model reply that breaks the schema goes to LARGE.

`ChatLLM.reply_with_status` reports whether the raw output met the reply schema. LLMs that
only implement `reply` (stubs, fakes) are trusted as schema-valid (`components/llm/status.py`).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from codemix.components.llm.status import reply_with_status
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Route
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.interfaces.llm import LLM


@dataclass(frozen=True)
class CascadeResult:
    reply: AgentReply
    route: Route  # the model that produced `reply`
    cascaded: bool
    ok: bool  # whether `reply` met the schema
    error: str | None  # the small model's schema error when it cascaded
    llm_calls: int
    finish_reason: str | None = None  # why generating `reply` stopped, if the backend says


def run_cascade(
    route: Route,
    small: LLM,
    large: LLM,
    history: Sequence[Turn],
    context: Sequence[Chunk],
    *,
    retries: int = 1,
) -> CascadeResult:
    """Answer on `route`; if SMALL breaks the schema, retry on LARGE (`retries` times, max)."""
    if route not in (Route.SMALL, Route.LARGE):
        raise ValueError(f"route {route} has no model to call")
    first = reply_with_status(large if route is Route.LARGE else small, history, context)
    if first.ok or route is Route.LARGE or retries < 1:
        return CascadeResult(
            first.reply, route, False, first.ok, first.error, 1, first.finish_reason
        )
    result, calls = first, 1
    for _ in range(retries):
        result = reply_with_status(large, history, context)
        calls += 1
        if result.ok:
            break
    return CascadeResult(
        result.reply, Route.LARGE, True, result.ok, first.error, calls, result.finish_reason
    )
