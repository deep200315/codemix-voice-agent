from pydantic import Field

from codemix.domain.base import DomainModel


class Chunk(DomainModel):
    id: str
    text: str
    source: str = ""
    score: float | None = Field(default=None, description="Similarity score set by the retriever")
