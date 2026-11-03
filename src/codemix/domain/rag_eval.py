"""Retrieval eval queries and reports (Task 6, plan.md §4)."""

from datetime import datetime
from typing import Literal

from pydantic import Field

from codemix.domain.base import DomainModel

# Hand-labelled: romanized Hinglish and English share a script, so this can't be detected.
QueryMix = Literal["hinglish", "devanagari", "tenglish", "telugu", "tanglish", "tamil", "english"]


class RagQuery(DomainModel):
    """One JSONL line of a retrieval eval set."""

    id: str
    query: str = Field(min_length=1)
    gold: tuple[str, ...] = Field(min_length=1, description="Chunk ids that answer the query")
    mix: QueryMix


class QueryResult(DomainModel):
    id: str
    mix: QueryMix
    gold: tuple[str, ...]
    retrieved: tuple[str, ...]
    scores: tuple[float, ...]
    rank: int | None = Field(default=None, description="1-based rank of the first gold hit")


class RetrievalMetrics(DomainModel):
    n_queries: int = Field(ge=0)
    recall_at_k: float = Field(description="Mean share of gold chunks found in the top k")
    hit_rate_at_k: float = Field(description="Share of queries with any gold chunk in the top k")
    mrr: float = Field(description="Mean reciprocal rank of the first gold hit (0 if none in k)")


class RetrievalReport(DomainModel):
    scenario: str
    retriever: str
    queries: str
    k: int = Field(ge=1)
    query_form: str = Field(
        default="as_heard", description="FaissRetrieverConfig.query_form: the query as written"
    )
    fusion: str | None = Field(default=None, description="How 'fused' merged the forms")
    created_at: datetime
    overall: RetrievalMetrics
    slices: dict[str, RetrievalMetrics]
    results: tuple[QueryResult, ...] = ()


class QueryFormsReport(DomainModel):
    """One retrieval eval per query form (and fusion, and k) over the same queries."""

    scenario: str
    retriever: str
    queries: str
    created_at: datetime
    runs: tuple[RetrievalReport, ...] = Field(min_length=1)
