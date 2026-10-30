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
    assert list(discover_configs([tmp_path / "stub.yaml"])) == ["stub"]
    with pytest.raises(ConfigError):
        create_app([tmp_path / "broken.yaml"])


def test_several_configs_expose_only_those_in_the_order_given(
    repo_root: Path, tmp_path: Path
) -> None:
    configs = repo_root / "configs"
    chosen = [configs / "improved.yaml", configs / "stub.yaml"]
    assert list(discover_configs(chosen)) == ["improved", "stub"]  # no siblings
    app = create_app(chosen, repo_root / "scenarios", web_dir=None)
    listing = ConfigListing.model_validate(TestClient(app).get("/v1/configs").json())
    assert listing.default == "improved"
    assert [c.name for c in listing.configs] == ["improved", "stub"]

    (tmp_path / "stub.yaml").write_text(
        (configs / "stub.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="already named 'stub'"):
        discover_configs([configs / "stub.yaml", tmp_path / "stub.yaml"])
    with pytest.raises(ValueError, match="at least one config"):
        create_app([])
