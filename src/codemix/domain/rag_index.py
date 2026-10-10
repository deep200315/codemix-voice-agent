"""Manifest of an on-disk RAG index, used to detect stale indexes (Task 6)."""

from pydantic import Field

from codemix.domain.base import DomainModel


class IndexManifest(DomainModel):
    scenario: str
    embedder: str = Field(description="Embedder name; queries must use the same one")
    dim: int = Field(gt=0)
    n_chunks: int = Field(ge=0)
    kb_dir: str = Field(description="KB folder the index was built from")
    kb_hash: str = Field(description="sha256 over KB file paths + contents + chunker version")
    chunker_version: int = Field(ge=1)
