import numpy as np
import pytest

from codemix.components.rag.hashing_embedder import HashingEmbedder
from codemix.interfaces.embedder import Embedder


def _cos(emb: HashingEmbedder, a: str, b: str) -> float:
    va, vb = emb.embed([a, b])
    return float(va @ vb)


def test_deterministic_normalized_float32() -> None:
    emb = HashingEmbedder(dim=256)
    assert isinstance(emb, Embedder)
    a, b = emb.embed(["late fee kitna hai", "late fee kitna hai"])
    assert a.dtype == np.float32 and a.shape == (256,)
    np.testing.assert_array_equal(a, b)
    assert np.linalg.norm(a) == pytest.approx(1.0, rel=1e-6)
    np.testing.assert_array_equal(HashingEmbedder(dim=256).embed(["late fee kitna hai"])[0], a)


def test_scripts_and_spellings_share_features() -> None:
    emb = HashingEmbedder()
    assert _cos(emb, "कल", "kal") == pytest.approx(1.0, rel=1e-5)
    assert _cos(emb, "late fee", "Late Fee!") == pytest.approx(1.0, rel=1e-5)
    assert _cos(emb, "extension policy", "extend the EMI") > _cos(emb, "extension", "otp pin")


def test_empty_text_is_zero_vector() -> None:
    assert not HashingEmbedder(dim=8).embed([""]).any()


def test_bad_ngram_range() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(ngrams=(4, 3))
