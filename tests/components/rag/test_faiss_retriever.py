import importlib.util
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from codemix.components.factory import build_retriever
from codemix.components.rag.faiss_retriever import (
    FaissRetriever,
    IndexMismatchError,
    StaleIndexWarning,
    make_search,
    query_forms,
)
from codemix.components.rag.hashing_embedder import HashingEmbedder
from codemix.components.rag.index_builder import build_index
from codemix.config.stages import FaissRetrieverConfig
from codemix.interfaces.embedder import Embedder
from codemix.interfaces.retriever import Retriever
from codemix.text.romanize import romanize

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


class RecordingEmbedder:
    """Wraps the keyword embedder and records every batch it embeds."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", "keyword-fake")
        self.dim = inner.dim
        self.batches: list[list[str]] = []

    def embed(self, texts):  # type: ignore[no-untyped-def]
        self.batches.append(list(texts))
        return self.inner.embed(texts)


def test_query_forms() -> None:
    heard = "जुर्माना कितना"
    latin = romanize(heard)
    assert latin != heard
    assert query_forms(heard, "as_heard") == (heard,)
    assert query_forms(heard, "romanized") == (latin,)
    assert query_forms(heard, "fused") == (heard, latin)
    for form in ("as_heard", "romanized", "fused"):  # Latin: one search under every form
        assert query_forms("late fee kitna", form) == ("late fee kitna",)  # type: ignore[arg-type]


def test_config_defaults_to_the_query_as_heard() -> None:
    cfg = FaissRetrieverConfig()
    assert (cfg.query_form, cfg.fusion) == ("as_heard", "rrf")
    assert FaissRetrieverConfig(query_form="fused", fusion="max").fusion == "max"
    with pytest.raises(ValidationError):
        FaissRetrieverConfig(query_form="native")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        FaissRetrieverConfig(fusion="sum")  # type: ignore[arg-type]


@pytest.mark.parametrize("form", ["as_heard", "romanized", "fused"])
def test_each_form_embeds_its_texts_in_one_batch(
    index_dir: Path, keyword_embedder: Embedder, form: str
) -> None:
    heard = "जुर्माना कितना"
    emb = RecordingEmbedder(keyword_embedder)
    cfg = FaissRetrieverConfig(index_dir=index_dir, query_form=form)  # type: ignore[arg-type]
    retriever = FaissRetriever(cfg, embedder=emb)  # type: ignore[arg-type]
    assert retriever.query_form == form
    retriever.search(heard, k=2)
    assert emb.batches == [list(query_forms(heard, form))]  # type: ignore[arg-type]


@pytest.mark.parametrize("fusion", ["rrf", "max"])
def test_fusion_never_changes_a_latin_query(
    index_dir: Path, keyword_embedder: Embedder, fusion: str
) -> None:
    def search(form: str) -> list[tuple[str, float | None]]:
        cfg = FaissRetrieverConfig(index_dir=index_dir, query_form=form, fusion=fusion)  # type: ignore[arg-type]
        hits = FaissRetriever(cfg, embedder=keyword_embedder).search("late fee aur extension", 3)
        return [(h.id, h.score) for h in hits]

    assert search("fused") == search("romanized") == search("as_heard")


def test_fused_search_merges_both_forms(index_dir: Path, keyword_embedder: Embedder) -> None:
    # The keyword embedder knows "जुर्माना" (late fee) but not its romanization; "otp" is Latin
    # in both forms. As heard finds the late-fee chunk, romanized only the OTP chunk.
    heard = "जुर्माना otp"
    found = {}
    for form in ("as_heard", "romanized", "fused"):
        cfg = FaissRetrieverConfig(index_dir=index_dir, query_form=form)  # type: ignore[arg-type]
        hits = FaissRetriever(cfg, embedder=keyword_embedder).search(heard, k=2)
        found[form] = [h.id for h in hits if h.score]
    assert set(found["as_heard"]) == {"policy#1", "policy#2"}
    assert found["romanized"] == ["policy#2"]
    assert found["fused"] == ["policy#2", "policy#1"]  # top in one form, second in the other
