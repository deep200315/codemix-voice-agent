"""FastAPI wiring: /healthz, /v1/configs and the /v1/ws voice WebSocket (plan.md §5)."""

import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket

from codemix.apps.pipeline_cache import PipelineCache
from codemix.apps.server.schemas import ConfigInfo, ConfigListing, Health
from codemix.apps.server.session import DEFAULT_MAX_UTTERANCE_S
from codemix.apps.server.websocket import DEFAULT_FRAME_MS, StreamSettings, serve_connection
from codemix.config.loader import ConfigError, load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.services.pipeline.traffic_log import TrafficLog
from codemix.services.pipeline.versions import stage_versions

log = logging.getLogger(__name__)


def discover_configs(
    config_path: Path, configs_dir: Path | None = None
) -> dict[str, PipelineConfig]:
    """Selectable configs keyed by file stem, the default first.

    The rest are the valid pipeline YAMLs in `configs_dir` (default: beside the default
    config). The default must load; broken siblings are logged and skipped.
    """
    configs = {config_path.stem: load_pipeline_config(config_path)}
    for path in sorted((configs_dir or config_path.parent).glob("*.yaml")):
        if path.stem in configs:
            continue
        try:
            configs[path.stem] = load_pipeline_config(path)
        except ConfigError as e:
            log.warning("skipping config: %s", e)
    return configs


def create_app(
    config_path: str | Path,
    scenarios_dir: str | Path = "scenarios",
    *,
    configs_dir: str | Path | None = None,
    max_utterance_s: float = DEFAULT_MAX_UTTERANCE_S,
    frame_ms: int = DEFAULT_FRAME_MS,
    traffic_log: str | Path | None = None,
) -> FastAPI:
    """Configs are validated now; each pipeline (and its models) loads on first use.

    With `traffic_log`, every served turn is appended there for drift checks and shadow replay.
    """
    config_path = Path(config_path)
    found = discover_configs(config_path, Path(configs_dir) if configs_dir else None)
    log = TrafficLog(traffic_log) if traffic_log is not None else None
    pipelines = PipelineCache(found, scenarios_dir, traffic_log=log)
    stream = StreamSettings(config_path.stem, max_utterance_s=max_utterance_s, frame_ms=frame_ms)

    app = FastAPI(title="codemix voice agent", summary="Code-mixed Hinglish/Tenglish voice agent")
    app.state.pipelines = pipelines

    @app.get("/healthz")
    def healthz() -> Health:
        return Health()

    @app.get("/v1/configs")
    def list_configs() -> ConfigListing:
        infos = (
            ConfigInfo(
                name=name,
                scenario=cfg.scenario,
                loaded=pipelines.is_loaded(name),
                stages={str(stage): v for stage, v in stage_versions(cfg).items()},
            )
            for name, cfg in pipelines.configs.items()
        )
        return ConfigListing(default=stream.default_config, configs=tuple(infos))

    @app.websocket("/v1/ws")
    async def voice(websocket: WebSocket) -> None:
        await serve_connection(websocket, pipelines, stream)

    return app
