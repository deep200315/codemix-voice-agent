"""HTTP response bodies, route by route as in API.md (WebSocket events: domain/events.py)."""

import datetime as dt
from typing import Any, Literal

from codemix.domain.base import DomainModel
from codemix.domain.enums import Lang, Route
from codemix.domain.retrieval import Chunk
from codemix.domain.traffic import TrafficRecord


class Health(DomainModel):
    status: Literal["ok"] = "ok"


class ConfigInfo(DomainModel):
    name: str
    description: str = ""
    scenario: str
    agent: str | None = None  # the scenario persona's name; None if the pack does not load
    loaded: bool
    stages: dict[str, str]


class ConfigListing(DomainModel):
    default: str
    configs: tuple[ConfigInfo, ...]


# --- calls -------------------------------------------------------------------------------


class FlagCounts(DomainModel):
    """How many of a call's turns raised each `TurnFlags` flag."""

    low_confidence: int = 0
    guard_triggered: int = 0
    handoff: int = 0


class CallSummary(DomainModel):
    """One row of GET /v1/calls: a session's logged turns folded into counts."""

    session_id: str
    config_name: str
    started_at: dt.datetime
    last_at: dt.datetime
    turns: int
    lang: Lang | None = None  # the latest turn that settled on one
    total_ms: float  # sum of the turns' latencies
    routes: dict[Route, int]
    flags: FlagCounts = FlagCounts()
    first_caller_text: str = ""


class CallListing(DomainModel):
    calls: tuple[CallSummary, ...]


class CallDetail(DomainModel):
    session_id: str
    turns: tuple[TrafficRecord, ...]  # in log order


# --- knowledge base ----------------------------------------------------------------------


class KnowledgeListing(DomainModel):
    scenario: str
    chunks: tuple[Chunk, ...]  # `score` is None unless they came from the retriever


# --- results -----------------------------------------------------------------------------


class ResultEntry(DomainModel):
    """`results/<date>/<name>.json` with its JSON as is: the frontend knows the shapes."""

    name: str
    date: dt.date
    kind: str  # the name's first `_` token: asr, rag, dialogue, routing, latency, agent, ...
    path: str
    data: Any


class ResultListing(DomainModel):
    results: tuple[ResultEntry, ...]
