from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from codemix.domain.dialogue import Turn
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk


@runtime_checkable
class LLM(Protocol):
    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply: ...
