"""Dense retriever over an index built by `codemix build-index` (Task 6).

`cfg.index_dir` points at one built index, e.g. data/indexes/collections/bge_m3. Search
is exact inner product over L2-normalized vectors (= cosine). `backend="auto"` uses
numpy below `FAISS_MIN_VECTORS` and a FAISS `IndexFlatIP` above it (when importable).
At KB scale numpy is microseconds and returns the same ranking, up to ties. It also
avoids loading faiss next to torch: on macOS both wheels bundle libomp, and importing
both aborts the process ("OMP: Error #15").

`search` takes the query as heard and searches the form `cfg.query_form` names: as heard,
romanized (`text.romanize`), or both in one embedding batch, merged by `fusion.fuse`. A
query with no native script is a single search under every form.
"""

import warnings
from collections.abc import Callable
from typing import Literal

import numpy as np

from codemix.components.rag.embedder import embedder_name, make_embedder
from codemix.components.rag.fusion import fuse
from codemix.components.rag.index_builder import embedder_mismatch, load_index, stale_reasons
from codemix.config.stages import FaissRetrieverConfig, QueryForm
from codemix.domain.retrieval import Chunk
from codemix.interfaces.embedder import Embedder
from codemix.text.romanize import romanize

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


FAISS_MIN_VECTORS = 50_000
FUSION_DEPTH = 20  # chunks taken from each form's ranking before fusing


def query_forms(query: str, form: QueryForm) -> tuple[str, ...]:
    """The distinct texts `form` searches for `query` (the query as heard)."""
    if form == "as_heard":
        return (query,)
    latin = romanize(query)
    if form == "romanized" or latin == query:
        return (latin,)
    return (query, latin)


def make_search(vectors: np.ndarray, backend: Backend = "auto") -> SearchFn:
    if backend == "numpy" or (backend == "auto" and len(vectors) < FAISS_MIN_VECTORS):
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

    @property
    def query_form(self) -> QueryForm:
        return self.cfg.query_form

    def search(self, query: str, k: int | None = None) -> list[Chunk]:
        """Top-k chunks for `query` as heard, in `cfg.query_form`; `score` = cosine similarity.

        One form comes back best first; fused forms are ordered by `cfg.fusion`, each chunk
        scored with its best cosine over the forms.
        """
        k = min(self.cfg.k if k is None else k, len(self._chunks))
        if k <= 0 or not query.strip():
            return []
        texts = query_forms(query, self.cfg.query_form)
        vectors = np.asarray(self.embedder.embed(list(texts)), dtype=np.float32)
        if len(texts) == 1:
            return self._top(vectors[0], k)
        depth = min(max(k, FUSION_DEPTH), len(self._chunks))
        return fuse([self._top(v, depth) for v in vectors], k, self.cfg.fusion)

    def _top(self, vector: np.ndarray, k: int) -> list[Chunk]:
        scores, ids = self._search(vector, k)
        return [
            self._chunks[i].model_copy(update={"score": float(s)})
            for s, i in zip(scores, ids, strict=True)
            if i >= 0
        ]
