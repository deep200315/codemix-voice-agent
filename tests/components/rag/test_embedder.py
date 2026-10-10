import sys

import numpy as np
import pytest

from codemix.components.rag.embedder import BgeM3Embedder, embedder_name, make_embedder
from codemix.components.rag.hashing_embedder import HashingEmbedder
from codemix.interfaces.embedder import Embedder


def test_bge_m3_loads_lazily_and_normalizes() -> None:
    calls: list[list[str]] = []

    def encode(texts: list[str]) -> np.ndarray:
        calls.append(texts)
        return np.full((len(texts), 4), 2.0)

    emb = BgeM3Embedder(dim=4, encode_fn=encode)
    assert isinstance(emb, Embedder)
    assert calls == []
    out = emb.embed(["a", "b"])
    assert calls == [["a", "b"]]
    assert out.dtype == np.float32 and out.shape == (2, 4)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-6)
    assert emb.embed([]).shape == (0, 4)


def test_bge_m3_rejects_wrong_shape() -> None:
    emb = BgeM3Embedder(dim=4, encode_fn=lambda texts: np.ones((len(texts), 3)))
    with pytest.raises(ValueError, match="expected"):
        emb.embed(["a"])


def test_building_bge_m3_does_not_import_flagembedding() -> None:
    emb = make_embedder("bge_m3", "BAAI/bge-m3")
    assert embedder_name(emb) == "bge_m3:BAAI/bge-m3" and emb.dim == 1024
    assert "FlagEmbedding" not in sys.modules


def test_make_embedder_hashing() -> None:
    assert isinstance(make_embedder("hashing"), HashingEmbedder)
    with pytest.raises(ValueError):
        make_embedder("nope")  # type: ignore[arg-type]


def test_embedder_name_falls_back_to_class_name() -> None:
    class Anon:
        dim = 1

        def embed(self, texts: object) -> np.ndarray:
            return np.ones((1, 1))

    assert embedder_name(Anon()) == "Anon"
