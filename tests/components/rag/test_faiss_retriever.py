import importlib.util
from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.components.factory import build_retriever
from codemix.components.rag.faiss_retriever import (
    FaissRetriever,
    IndexMismatchError,
    StaleIndexWarning,
    make_search,
)
from codemix.components.rag.hashing_embedder import HashingEmbedder
from codemix.components.rag.index_builder import build_index
from codemix.config.stages import FaissRetrieverConfig
from codemix.interfaces.embedder import Embedder
from codemix.interfaces.retriever import Retriever

MakeScenario = Callable[..., Path]

HAS_FAISS = importlib.util.find_spec("faiss") is not None


@pytest.fixture
def index_dir(make_scenario: MakeScenario, keyword_embedder: Embedder, tmp_path: Path) -> Path:
    return build_index(
        "demo", keyword_embedder, scenarios_dir=make_scenario(), out_dir=tmp_path / "ix"
    )


def test_hinglish_query_returns_gold_chunk_first(
    index_dir: Path, keyword_embedder: Embedder
) -> None:
    retriever = FaissRetriever(FaissRetrieverConfig(index_dir=index_dir), embedder=keyword_embedder)
    assert isinstance(retriever, Retriever)
    hits = retriever.search("mera EMI kab tak extend ho sakta hai", k=3)
    assert hits[0].id == "policy#0"
    assert hits[0].source == "kb/policy.md"
    scores = [h.score for h in hits]
    assert scores[0] == pytest.approx(1.0) and scores == sorted(scores, reverse=True)  # type: ignore[type-var]


@pytest.mark.parametrize("backend", ["auto", "numpy"])
def test_k_and_empty_query(index_dir: Path, keyword_embedder: Embedder, backend: str) -> None:
    cfg = FaissRetrieverConfig(index_dir=index_dir, k=2)
    retriever = FaissRetriever(cfg, embedder=keyword_embedder, backend=backend)  # type: ignore[arg-type]
    hits = retriever.search("late fee jurmana kitna")
    assert len(hits) == 2 and hits[0].id == "policy#1"
    assert len(retriever.search("otp", k=10)) == 3
    assert retriever.search("   ") == []
    assert retriever.search("otp", k=0) == []


def test_embedder_mismatch_is_an_error(index_dir: Path) -> None:
    with pytest.raises(IndexMismatchError, match="rebuild"):
        FaissRetriever(FaissRetrieverConfig(index_dir=index_dir), embedder=HashingEmbedder())


def test_stale_kb_warns(index_dir: Path, keyword_embedder: Embedder, tmp_path: Path) -> None:
    (tmp_path / "scenarios" / "demo" / "kb" / "policy.md").write_text("# Changed\n\nx\n")
    with pytest.warns(StaleIndexWarning):
        FaissRetriever(FaissRetrieverConfig(index_dir=index_dir), embedder=keyword_embedder)


@pytest.mark.skipif(HAS_FAISS, reason="faiss is installed")
def test_forcing_faiss_without_it_raises(index_dir: Path) -> None:
    import numpy as np

    with pytest.raises(ImportError):
        make_search(np.eye(3, dtype=np.float32), "faiss")


def test_factory_builds_hashing_retriever(make_scenario: MakeScenario, tmp_path: Path) -> None:
    out = build_index(
        "demo", HashingEmbedder(), scenarios_dir=make_scenario(), out_dir=tmp_path / "h"
    )
    retriever = build_retriever(FaissRetrieverConfig(embedder_kind="hashing", index_dir=out))
    assert retriever.search("OTP PIN maang rahe hai", k=1)[0].id == "policy#2"


def test_auto_backend_uses_numpy_for_small_indexes(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    from codemix.components.rag import faiss_retriever as fr

    def no_faiss(vectors: np.ndarray) -> fr.SearchFn:
        raise AssertionError("faiss must not load for a small index")

    monkeypatch.setattr(fr, "_faiss_search", no_faiss)
    vectors = np.eye(3, dtype=np.float32)
    _scores, ids = fr.make_search(vectors, "auto")(vectors[1], 1)
    assert ids.tolist() == [1]
