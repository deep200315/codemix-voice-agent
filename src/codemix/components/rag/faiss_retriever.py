"""Dense retriever over an index built by `codemix build-index` (Task 6).

`cfg.index_dir` points at one built index, e.g. data/indexes/collections/bge_m3. Search
is exact inner product over L2-normalized vectors (= cosine): a FAISS `IndexFlatIP`
when `faiss` (the [rag] extra) is importable, otherwise the same computation in numpy.
At KB scale (tens to thousands of chunks) both are well under the 30 ms budget and
return the same ranking, up to ties.
"""

import warnings
from collections.abc import Callable
from typing import Literal

import numpy as np

from codemix.components.rag.embedder import embedder_name, make_embedder
from codemix.components.rag.index_builder import embedder_mismatch, load_index, stale_reasons
from codemix.config.stages import FaissRetrieverConfig
from codemix.domain.retrieval import Chunk
from codemix.interfaces.embedder import Embedder

Backend = Literal["auto", "faiss", "numpy"]
SearchFn = Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]


class IndexMismatchError(ValueError):
    """The index was built with a different embedder than the one querying it."""


class StaleIndexWarning(UserWarning):
    """The KB or chunker changed since the index was built."""


def _numpy_search(vectors: np.ndarray) -> SearchFn:
    def search(query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = vectors @ query
        top = np.argsort(-scores, kind="stable")[:k]
        return scores[top], top

    return search


def _faiss_search(vectors: np.ndarray) -> SearchFn:
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))

    def search(query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores, ids = index.search(np.ascontiguousarray(query[None, :]), k)
        return scores[0], ids[0]

    return search


def make_search(vectors: np.ndarray, backend: Backend = "auto") -> SearchFn:
    if backend == "numpy":
        return _numpy_search(vectors)
    try:
        return _faiss_search(vectors)
    except ImportError:
        if backend == "faiss":
            raise
        return _numpy_search(vectors)


class FaissRetriever:
    def __init__(
        self,
        cfg: FaissRetrieverConfig,
        embedder: Embedder | None = None,
        *,
        backend: Backend = "auto",
    ) -> None:
        index = load_index(cfg.index_dir)
        self.cfg = cfg
        self.embedder = embedder or make_embedder(cfg.embedder_kind, cfg.embedder)
        self.manifest = index.manifest
        if mismatch := embedder_mismatch(index.manifest, self.embedder):
            raise IndexMismatchError(f"{cfg.index_dir}: {mismatch}; rebuild the index")
        if reasons := stale_reasons(index.manifest):
            warnings.warn(f"{cfg.index_dir}: {'; '.join(reasons)}", StaleIndexWarning, stacklevel=2)
        self._chunks = index.chunks
        self._search = make_search(index.vectors, backend)

    @property
    def name(self) -> str:
        return f"faiss:{embedder_name(self.embedder)}"

    def search(self, query: str, k: int | None = None) -> list[Chunk]:
        """Top-k chunks with `score` = cosine similarity, best first."""
        k = min(self.cfg.k if k is None else k, len(self._chunks))
        if k <= 0 or not query.strip():
            return []
        vector = np.asarray(self.embedder.embed([query]), dtype=np.float32)[0]
        scores, ids = self._search(vector, k)
        return [
            self._chunks[i].model_copy(update={"score": float(s)})
            for s, i in zip(scores, ids, strict=True)
            if i >= 0
        ]
