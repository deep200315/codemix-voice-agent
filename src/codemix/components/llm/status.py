"""Schema status for any `LLM`: `ChatLLM` reports it, plain LLMs (stubs, fakes) are trusted."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from codemix.components.llm.reply_parser import ParseResult
from codemix.domain.dialogue import Turn
from codemix.domain.retrieval import Chunk
from codemix.interfaces.llm import LLM


@runtime_checkable
class StatusLLM(Protocol):
    def reply_with_status(
        self, history: Sequence[Turn], context: Sequence[Chunk]
    ) -> ParseResult: ...


def reply_with_status(llm: LLM, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
    """The reply plus whether it met the schema; `ok=True` for LLMs that cannot report it."""
    if isinstance(llm, StatusLLM):
        return llm.reply_with_status(history, context)
    return ParseResult(reply=llm.reply(history, context), ok=True)
