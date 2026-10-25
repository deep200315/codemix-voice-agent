from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from codemix.apps.server.app import create_app, discover_configs
from codemix.apps.server.schemas import ConfigListing, Health
from codemix.config.loader import ConfigError


def test_healthz(make_client: Callable[..., TestClient]) -> None:
    response = make_client().get("/healthz")
    assert response.status_code == 200
    assert Health.model_validate(response.json()) == Health()


def test_configs_lists_repo_configs_and_load_state(
    make_client: Callable[..., TestClient],
    fixture_pcm: Callable[[float], bytes],
    send: Callable[..., None],
    receive: Callable[[Any], list[Any]],
) -> None:
    client = make_client()
    listing = ConfigListing.model_validate(client.get("/v1/configs").json())
    names = [c.name for c in listing.configs]
    assert listing.default == "stub" and names[0] == "stub"
    assert {"baseline", "improved", "stub"} <= set(names)
    assert not any(c.loaded for c in listing.configs)
    baseline = next(c for c in listing.configs if c.name == "baseline")
    assert baseline.scenario == "collections" and baseline.stages["asr"].startswith("mlx_whisper")

    with client.websocket_connect("/v1/ws") as ws:
        send(ws, fixture_pcm(0.5))
        receive(ws)
    listing = ConfigListing.model_validate(client.get("/v1/configs").json())
    assert [c.name for c in listing.configs if c.loaded] == ["stub"]


def test_default_config_must_load_but_broken_siblings_are_skipped(
    repo_root: Path, tmp_path: Path
) -> None:
    (tmp_path / "broken.yaml").write_text("name: broken\nvad: {kind: nope}\n", encoding="utf-8")
    (tmp_path / "stub.yaml").write_text(
        (repo_root / "configs" / "stub.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert list(discover_configs(tmp_path / "stub.yaml")) == ["stub"]
    with pytest.raises(ConfigError):
        create_app(tmp_path / "broken.yaml")
