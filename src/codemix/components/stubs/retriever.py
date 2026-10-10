from codemix.config.stages import NoRetrieverConfig, StubRetrieverConfig
from codemix.domain.retrieval import Chunk


class NullRetriever:
    """Baseline 'no RAG' retriever."""

    def __init__(self, cfg: NoRetrieverConfig) -> None:
        self.cfg = cfg

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return []


class StubRetriever:
    def __init__(self, cfg: StubRetrieverConfig) -> None:
        self.cfg = cfg

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return list(self.cfg.chunks[:k])
