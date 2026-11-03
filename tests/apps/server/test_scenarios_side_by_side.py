"""One server, two scenario packs: each config's KB, retriever and agent name are its own."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import yaml
from fastapi.testclient import TestClient

from codemix.apps.server.app import create_app
from codemix.apps.server.schemas import ConfigListing, KnowledgeListing
from codemix.components.rag.chunker import chunk_kb
from codemix.components.rag.hashing_embedder import HashingEmbedder
from codemix.components.rag.index_builder import build_index


def _config(repo_root: Path, tmp_path: Path, scenario: str) -> Path:
    """The stub config on `scenario`, retrieving from a hashing index of its KB."""
    index = build_index(
        scenario,
        HashingEmbedder(),
        scenarios_dir=repo_root / "scenarios",
        out_dir=tmp_path / "indexes" / scenario,
    )
    data: dict[str, Any] = yaml.safe_load((repo_root / "configs" / "stub.yaml").read_text())
    data |= {
        "name": f"stub_{scenario}",
        "scenario": scenario,
        "retriever": {"kind": "faiss", "embedder_kind": "hashing", "index_dir": str(index)},
    }
    path = tmp_path / f"stub_{scenario}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def client(repo_root: Path, tmp_path: Path) -> TestClient:
    paths = [_config(repo_root, tmp_path, s) for s in ("collections", "delivery")]
    return TestClient(create_app(paths, repo_root / "scenarios", web_dir=None))


def test_configs_name_their_scenario_and_agent(client: TestClient) -> None:
    listing = ConfigListing.model_validate(client.get("/v1/configs").json())
    assert listing.default == "stub_collections"
    pairs = {c.name: (c.scenario, c.agent) for c in listing.configs}
    assert pairs == {
        "stub_collections": ("collections", "Priya"),
        "stub_delivery": ("delivery", "Asha"),
    }


def test_each_config_lists_its_own_kb(client: TestClient, repo_root: Path) -> None:
    for scenario in ("collections", "delivery"):
        body = client.get("/v1/kb", params={"config": f"stub_{scenario}"}).json()
        listing = KnowledgeListing.model_validate(body)
        assert listing.scenario == scenario
        assert list(listing.chunks) == chunk_kb(repo_root / "scenarios" / scenario / "kb")


def test_each_config_searches_its_own_index(client: TestClient, repo_root: Path) -> None:
    query = {"q": "delivery OTP sirf delivery partner ko door par", "k": 3}

    def ids(config: str) -> set[str]:
        body = client.get("/v1/kb", params={**query, "config": config}).json()
        return {c["id"].split("#")[0] for c in body["chunks"]}

    delivery_docs = {p.stem for p in (repo_root / "scenarios" / "delivery" / "kb").glob("*.md")}
    assert "otp_fraud_safety" in ids("stub_delivery")
    assert ids("stub_delivery") <= delivery_docs
    assert not ids("stub_collections") & delivery_docs


def test_discovered_configs_include_the_delivery_ones(
    make_client: Callable[..., TestClient],
) -> None:
    listing = ConfigListing.model_validate(make_client().get("/v1/configs").json())
    by_name = {c.name: c for c in listing.configs}
    assert by_name["local_best_delivery"].scenario == "delivery"
    assert by_name["local_best_delivery"].agent == "Asha"
    assert by_name["local_best"].agent == "Priya"
