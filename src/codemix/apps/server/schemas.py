"""HTTP response bodies (the WebSocket events live in domain/events.py)."""

from typing import Literal

from codemix.domain.base import DomainModel


class Health(DomainModel):
    status: Literal["ok"] = "ok"


class ConfigInfo(DomainModel):
    name: str
    scenario: str
    loaded: bool
    stages: dict[str, str]


class ConfigListing(DomainModel):
    default: str
    configs: tuple[ConfigInfo, ...]
