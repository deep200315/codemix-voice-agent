"""The knowledge base behind GET /v1/kb: a config's scenario chunks, listed or searched.

Listing chunks the scenario's markdown with `chunk_kb`, so it needs no index. Searching uses
the config's retriever: the loaded pipeline's when there is one, else one built on first use
and kept per config (the pipelines' lazy rule, without loading the other stages).
"""

from threading import Lock

from codemix.apps.pipeline_cache import PipelineCache
from codemix.components.factory import build_retriever
from codemix.components.rag.chunker import chunk_kb
from codemix.components.rag.index_builder import scenario_kb_dir
from codemix.domain.retrieval import Chunk
from codemix.interfaces.retriever import Retriever


class KnowledgeBase:
    def __init__(self, pipelines: PipelineCache) -> None:
        self.pipelines = pipelines
        self._retrievers: dict[str, Retriever] = {}
        self._lock = Lock()

    def scenario(self, name: str) -> str:
        return self.pipelines.configs[name].scenario

    def chunks(self, name: str) -> list[Chunk]:
        """Every chunk of the config's scenario, in KB order, unscored."""
        return chunk_kb(scenario_kb_dir(self.scenario(name), self.pipelines.scenarios_dir))

    def retriever(self, name: str) -> Retriever:
        """The config's retriever: the loaded pipeline's, else one built here on first use."""
        if self.pipelines.is_loaded(name):
            self._retrievers.pop(name, None)  # the pipeline's copy wins once it exists
            return self.pipelines.get(name).components.retriever
        if name not in self._retrievers:
            self._retrievers[name] = build_retriever(self.pipelines.configs[name].retriever)
        return self._retrievers[name]

    def search(self, name: str, query: str, k: int) -> list[Chunk]:
        """The retriever's top-k for `query`, scored; one at a time (local embedders)."""
        with self._lock:
            return self.retriever(name).search(query, k)
