"""Builds and loads a scenario's RAG index (Task 6).

An index is a folder with three files:
  chunks.jsonl     one `Chunk` per line (no score)
  embeddings.npy   float32 [n_chunks, dim], L2-normalized, row i = chunk i
  manifest.json    `IndexManifest`, written last, so a half-written index fails to load
Vectors are stored raw; the retriever builds an exact inner-product index at load time.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from codemix.components.rag.chunker import CHUNKER_VERSION, chunk_kb, kb_files
from codemix.components.rag.embedder import embedder_name
from codemix.config.loader import load_scenario
from codemix.domain.rag_index import IndexManifest
from codemix.domain.retrieval import Chunk
from codemix.interfaces.embedder import Embedder

MANIFEST = "manifest.json"
CHUNKS = "chunks.jsonl"
EMBEDDINGS = "embeddings.npy"


@dataclass(frozen=True)
class LoadedIndex:
    manifest: IndexManifest
    chunks: list[Chunk]
    vectors: np.ndarray


def kb_hash(kb_dir: str | Path) -> str:
    """Content hash of a KB folder; changes when any doc, path or the chunker changes."""
    kb_dir = Path(kb_dir)
    h = hashlib.sha256(f"chunker-v{CHUNKER_VERSION}\0".encode())
    for path in kb_files(kb_dir):
        h.update(path.relative_to(kb_dir).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def scenario_kb_dir(scenario: str, scenarios_dir: str | Path = "scenarios") -> Path:
    cfg = load_scenario(scenario, scenarios_dir)
    return Path(scenarios_dir) / scenario / cfg.kb_dir


def default_index_dir(scenario: str, embedder_kind: str, data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / "indexes" / scenario / embedder_kind


def build_index(
    scenario: str,
    embedder: Embedder,
    *,
    scenarios_dir: str | Path = "scenarios",
    out_dir: str | Path,
) -> Path:
    """Chunk and embed `scenarios/<scenario>/<kb_dir>/*.md` into out_dir; returns out_dir."""
    kb_dir = scenario_kb_dir(scenario, scenarios_dir)
    chunks = chunk_kb(kb_dir)
    if not chunks:
        raise ValueError(f"{kb_dir}: no markdown chunks to index")
    vectors = np.asarray(embedder.embed([c.text for c in chunks]), dtype=np.float32)
    if vectors.shape != (len(chunks), embedder.dim):
        raise ValueError(
            f"embedder returned {vectors.shape}, expected {(len(chunks), embedder.dim)}"
        )
    manifest = IndexManifest(
        scenario=scenario,
        embedder=embedder_name(embedder),
        dim=embedder.dim,
        n_chunks=len(chunks),
        kb_dir=kb_dir.as_posix(),
        kb_hash=kb_hash(kb_dir),
        chunker_version=CHUNKER_VERSION,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)
    lines = [c.model_dump_json(exclude_none=True) for c in chunks]
    (out / CHUNKS).write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.save(out / EMBEDDINGS, vectors)
    (out / MANIFEST).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_index(index_dir: str | Path) -> LoadedIndex:
    index_dir = Path(index_dir)
    if not (index_dir / MANIFEST).is_file():
        raise FileNotFoundError(f"{index_dir}: no {MANIFEST}; run `codemix build-index` first")
    manifest = IndexManifest.model_validate_json((index_dir / MANIFEST).read_text("utf-8"))
    text = (index_dir / CHUNKS).read_text(encoding="utf-8")
    chunks = [Chunk.model_validate_json(line) for line in text.splitlines() if line.strip()]
    vectors = np.load(index_dir / EMBEDDINGS).astype(np.float32, copy=False)
    if len(chunks) != manifest.n_chunks or vectors.shape != (manifest.n_chunks, manifest.dim):
        raise ValueError(f"{index_dir}: files disagree with {MANIFEST}; rebuild the index")
    return LoadedIndex(manifest, chunks, vectors)


def stale_reasons(manifest: IndexManifest) -> list[str]:
    """Why an index no longer matches its KB or the chunker (empty = fresh).

    A KB folder that can't be found from the current directory is not checked."""
    reasons = []
    if manifest.chunker_version != CHUNKER_VERSION:
        reasons.append(f"chunker v{manifest.chunker_version} != v{CHUNKER_VERSION}")
    kb_dir = Path(manifest.kb_dir)
    if kb_dir.is_dir() and kb_hash(kb_dir) != manifest.kb_hash:
        reasons.append(f"{kb_dir} changed since the index was built")
    return reasons


def embedder_mismatch(manifest: IndexManifest, embedder: Embedder) -> str | None:
    """Vectors from a different embedder (or dim) are not comparable with the index."""
    name = embedder_name(embedder)
    if name != manifest.embedder or embedder.dim != manifest.dim:
        return f"index built with {manifest.embedder!r} (dim {manifest.dim}), not {name!r}"
    return None


def is_fresh(index_dir: str | Path, embedder: Embedder) -> bool:
    """True if index_dir holds a loadable index matching the KB and this embedder."""
    try:
        manifest = IndexManifest.model_validate_json(
            (Path(index_dir) / MANIFEST).read_text("utf-8")
        )
    except (OSError, ValueError):
        return False
    return not stale_reasons(manifest) and embedder_mismatch(manifest, embedder) is None
