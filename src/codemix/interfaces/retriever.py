from typing import Protocol, runtime_checkable

from codemix.domain.retrieval import Chunk


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int = 4) -> list[Chunk]: ...
