from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from codemix.components.rag.chunker import CHUNKER_VERSION
from codemix.components.rag.hashing_embedder import HashingEmbedder
from codemix.components.rag.index_builder import (
    build_index,
    default_index_dir,
    embedder_mismatch,
    is_fresh,
    load_index,
    stale_reasons,
)
from codemix.interfaces.embedder import Embedder

MakeScenario = Callable[..., Path]


def test_round_trip(
    make_scenario: MakeScenario, keyword_embedder: Embedder, tmp_path: Path
) -> None:
    scenarios = make_scenario()
    out = build_index("demo", keyword_embedder, scenarios_dir=scenarios, out_dir=tmp_path / "ix")
    index = load_index(out)
    assert [c.id for c in index.chunks] == ["policy#0", "policy#1", "policy#2"]
    assert index.chunks[0].source == "kb/policy.md"
    assert index.vectors.dtype == np.float32 and index.vectors.shape == (3, 3)
    np.testing.assert_allclose(
        index.vectors, keyword_embedder.embed([c.text for c in index.chunks])
    )
    m = index.manifest
    assert (m.scenario, m.embedder, m.dim, m.n_chunks) == ("demo", "keyword-fake", 3, 3)
    assert m.chunker_version == CHUNKER_VERSION and len(m.kb_hash) == 64
    assert stale_reasons(m) == [] and embedder_mismatch(m, keyword_embedder) is None
    assert is_fresh(out, keyword_embedder)


def test_kb_edit_makes_index_stale(
    make_scenario: MakeScenario, keyword_embedder: Embedder, tmp_path: Path
) -> None:
    scenarios = make_scenario()
    out = build_index("demo", keyword_embedder, scenarios_dir=scenarios, out_dir=tmp_path / "ix")
    (scenarios / "demo" / "kb" / "new.md").write_text("# New\n\nmore\n", encoding="utf-8")
    assert stale_reasons(load_index(out).manifest) != []
    assert not is_fresh(out, keyword_embedder)


def test_other_embedder_mismatches(
    make_scenario: MakeScenario, keyword_embedder: Embedder, tmp_path: Path
) -> None:
    out = build_index(
        "demo", keyword_embedder, scenarios_dir=make_scenario(), out_dir=tmp_path / "ix"
    )
    manifest = load_index(out).manifest
    assert embedder_mismatch(manifest, HashingEmbedder()) is not None
    assert not is_fresh(out, HashingEmbedder())


def test_missing_or_inconsistent_index(
    make_scenario: MakeScenario, keyword_embedder: Embedder, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError, match="build-index"):
        load_index(tmp_path / "nothing")
    assert not is_fresh(tmp_path / "nothing", keyword_embedder)
    out = build_index(
        "demo", keyword_embedder, scenarios_dir=make_scenario(), out_dir=tmp_path / "ix"
    )
    np.save(out / "embeddings.npy", np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="rebuild"):
        load_index(out)


def test_empty_kb_is_an_error(
    make_scenario: MakeScenario, keyword_embedder: Embedder, tmp_path: Path
) -> None:
    scenarios = make_scenario(docs={"empty": "<!-- nothing -->\n"})
    with pytest.raises(ValueError, match="no markdown"):
        build_index("demo", keyword_embedder, scenarios_dir=scenarios, out_dir=tmp_path / "ix")


def test_default_index_dir() -> None:
    assert default_index_dir("collections", "hashing") == Path("data/indexes/collections/hashing")
