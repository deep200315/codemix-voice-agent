"""docker-compose.yml, Prometheus rules and the Grafana dashboard agree with the code."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from codemix.config.routing import RouterConfig

Names = Callable[[str], set[str]]
OPS_SERVICES = {"langfuse-web", "langfuse-worker", "postgres", "prometheus", "grafana", "mlflow"}
ALERTS = {
    "StageLatencyP95OverBudget",
    "SchemaFailureRateHigh",
    "GuardTriggerSpike",
    "LargeRouteShareHigh",
}
PANELS = {
    "Stage latency p50 (ms)",
    "Stage latency p95 (ms)",
    "Route mix",
    "LARGE route share",
    "Schema-failure rate",
    "Guard triggers",
    "Escalations",
    "ASR confidence",
    "Language mix",
    "Cost per call (INR)",
}


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def compose(repo_root: Path) -> dict[str, Any]:
    data: dict[str, Any] = _yaml(repo_root / "docker-compose.yml")
    return data


def _mounts(service: dict[str, Any]) -> dict[str, str]:
    """Container path -> host source for every `src:dst[:mode]` volume."""
    out = {}
    for spec in service.get("volumes", []):
        src, dst = spec.split(":")[:2]
        out[dst] = src
    return out


def test_compose_profiles_and_pinned_images(compose: dict[str, Any]) -> None:
    services: dict[str, Any] = compose["services"]
    assert services["agent"]["profiles"] == ["agent"]
    assert "serve" in services["agent"]["command"]
    ops = {name for name, s in services.items() if "ops" in s.get("profiles", [])}
    assert OPS_SERVICES | {"argilla"} <= ops
    assert set(services) == ops | {"agent"}
    for name, svc in services.items():
        image = svc["image"]
        tag = image.rsplit("/", 1)[-1].partition(":")[2]
        assert tag and tag != "latest", f"{name} image {image!r} is not pinned"


def test_compose_volumes_exist(compose: dict[str, Any], repo_root: Path) -> None:
    declared = set(compose.get("volumes", {}))
    for svc in compose["services"].values():
        for src in _mounts(svc).values():
            if src.startswith("./"):
                assert (repo_root / src).exists(), src
            else:
                assert src in declared, src


def test_prometheus_scrapes_agent_metrics_and_loads_alerts(
    compose: dict[str, Any], repo_root: Path
) -> None:
    prom = _yaml(repo_root / "ops" / "prometheus" / "prometheus.yml")
    targets = [
        t for job in prom["scrape_configs"] for c in job["static_configs"] for t in c["targets"]
    ]
    assert "agent:9464" in targets
    mounts = _mounts(compose["services"]["prometheus"])
    for rule_file in prom["rule_files"]:
        assert mounts[rule_file] == "./ops/prometheus/alerts.yml"


def test_alert_rules_use_metrics_the_agent_exports(
    repo_root: Path, exposed_names: set[str], promql_names: Names
) -> None:
    alerts = _yaml(repo_root / "ops" / "prometheus" / "alerts.yml")
    rules = {r["alert"]: r for g in alerts["groups"] for r in g["rules"]}
    assert set(rules) == ALERTS
    for name, rule in rules.items():
        used = promql_names(rule["expr"])
        assert used and used <= exposed_names, (name, used - exposed_names)
    assert f"> {RouterConfig().max_large_ratio}" in rules["LargeRouteShareHigh"]["expr"]
    assert "> 0.02" in rules["SchemaFailureRateHigh"]["expr"]
    assert "stage_latency_budget_ms" in rules["StageLatencyP95OverBudget"]["expr"]


def test_dashboard_panels_and_queries(
    repo_root: Path, exposed_names: set[str], promql_names: Names
) -> None:
    dash = json.loads((repo_root / "ops" / "grafana" / "dashboard.json").read_text("utf-8"))
    panels = dash["panels"]
    assert {p["title"] for p in panels} == PANELS
    datasource = _yaml(repo_root / "ops/grafana/provisioning/datasources/prometheus.yml")
    uid = datasource["datasources"][0]["uid"]
    for panel in panels:
        assert panel["datasource"]["uid"] == uid
        for target in panel["targets"]:
            used = promql_names(target["expr"])
            assert used and used <= exposed_names, (panel["title"], used - exposed_names)


def test_grafana_provisioning_matches_compose(compose: dict[str, Any], repo_root: Path) -> None:
    provider = _yaml(repo_root / "ops/grafana/provisioning/dashboards/codemix.yml")
    path = provider["providers"][0]["options"]["path"]
    mounts = _mounts(compose["services"]["grafana"])
    dashboard_mounts = [dst for dst, src in mounts.items() if src == "./ops/grafana/dashboard.json"]
    assert len(dashboard_mounts) == 1 and dashboard_mounts[0].startswith(path + "/")
    assert mounts["/etc/grafana/provisioning"] == "./ops/grafana/provisioning"
