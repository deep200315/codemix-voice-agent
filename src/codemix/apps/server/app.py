"""FastAPI wiring: the console API (API.md), the /v1/ws voice WebSocket and the built console."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from codemix.apps.pipeline_cache import PipelineCache
from codemix.apps.server.calls import list_calls
from codemix.apps.server.knowledge import KnowledgeBase
from codemix.apps.server.results import latest_results
from codemix.apps.server.schemas import (
    CallDetail,
    CallListing,
    ConfigInfo,
    ConfigListing,
    Health,
    KnowledgeListing,
    ResultListing,
)
from codemix.apps.server.session import DEFAULT_MAX_UTTERANCE_S
from codemix.apps.server.websocket import DEFAULT_FRAME_MS, StreamSettings, serve_connection
from codemix.apps.turn_log import Clip, TurnLog
from codemix.config.loader import ConfigError, load_pipeline_config, load_scenario
from codemix.config.pipeline import PipelineConfig
from codemix.domain.traffic import TrafficRecord
from codemix.services.pipeline.versions import stage_versions

log = logging.getLogger(__name__)

API_ROOTS = ("v1", "healthz")  # never handed to the console's SPA fallback


def discover_configs(
    config_paths: Sequence[Path], configs_dir: Path | None = None
) -> dict[str, PipelineConfig]:
    """Selectable configs keyed by file stem, the default (the first path) first.

    Every path given must load. With exactly one, the valid pipeline YAMLs in `configs_dir`
    (default: beside it) are selectable too; broken siblings are logged and skipped. With
    more than one, only those are exposed.
    """
    if not config_paths:
        raise ValueError("at least one config is needed")
    configs: dict[str, PipelineConfig] = {}
    for path in config_paths:
        if path.stem in configs:
            raise ConfigError(f"{path}: another config is already named {path.stem!r}")
        configs[path.stem] = load_pipeline_config(path)
    if len(config_paths) > 1:
        return configs
    for path in sorted((configs_dir or config_paths[0].parent).glob("*.yaml")):
        if path.stem in configs:
            continue
        try:
            configs[path.stem] = load_pipeline_config(path)
        except ConfigError as e:
            log.warning("skipping config: %s", e)
    return configs


def console_file(web_dir: Path, path: str) -> Path:
    """The built file `path` names, else index.html (the console routes client-side)."""
    root = web_dir.resolve()
    file = (root / path).resolve()
    if path and file.is_file() and file.is_relative_to(root):
        return file
    return root / "index.html"


def _agent_name(scenario: str, scenarios_dir: str | Path) -> str | None:
    """The persona name of a config's scenario pack, for the console's call thread."""
    try:
        return load_scenario(scenario, scenarios_dir).persona.name
    except ConfigError as e:
        log.warning("scenario %r of a config does not load: %s", scenario, e)
        return None


def create_app(
    config_paths: Sequence[str | Path],
    scenarios_dir: str | Path = "scenarios",
    *,
    configs_dir: str | Path | None = None,
    max_utterance_s: float = DEFAULT_MAX_UTTERANCE_S,
    frame_ms: int = DEFAULT_FRAME_MS,
    log_dir: str | Path | None = None,
    results_dir: str | Path = "results",
    web_dir: str | Path | None = Path("web/dist"),
) -> FastAPI:
    """Configs are validated now; each pipeline (and its models) loads on first use.

    `config_paths[0]` is the default config (`discover_configs` has the rest of the rule).
    With `log_dir`, every turn is logged there in full (`TurnLog`), which is what `/v1/calls`
    reads back. The console under `web_dir` is served once it has been built.
    """
    paths = [Path(p) for p in config_paths]
    configs = discover_configs(paths, Path(configs_dir) if configs_dir else None)
    pipelines = PipelineCache(configs, scenarios_dir)
    turn_log = TurnLog(log_dir) if log_dir is not None else None
    knowledge = KnowledgeBase(pipelines)
    agents = {name: _agent_name(cfg.scenario, scenarios_dir) for name, cfg in configs.items()}
    stream = StreamSettings(paths[0].stem, max_utterance_s=max_utterance_s, frame_ms=frame_ms)

    app = FastAPI(
        title="codemix voice agent", summary="Code-mixed Hinglish/Tenglish/Tanglish voice agent"
    )
    app.state.pipelines = pipelines
    app.state.turn_log = turn_log
    app.state.knowledge = knowledge

    def known(name: str) -> str:
        if name not in pipelines:
            raise HTTPException(404, detail=f"unknown config {name!r}; known: {pipelines.names}")
        return name

    def turns() -> list[TrafficRecord]:
        return turn_log.log.read() if turn_log is not None else []

    @app.get("/healthz")
    def healthz() -> Health:
        return Health()

    @app.get("/v1/configs")
    def list_configs() -> ConfigListing:
        infos = (
            ConfigInfo(
                name=name,
                description=cfg.description,
                scenario=cfg.scenario,
                agent=agents[name],
                loaded=pipelines.is_loaded(name),
                stages={str(stage): v for stage, v in stage_versions(cfg).items()},
            )
            for name, cfg in pipelines.configs.items()
        )
        return ConfigListing(default=stream.default_config, configs=tuple(infos))

    @app.websocket("/v1/ws")
    async def voice(websocket: WebSocket) -> None:
        await serve_connection(websocket, pipelines, stream, turn_log)

    @app.get("/v1/calls")
    def calls(
        limit: Annotated[int, Query(ge=1, le=1000)] = 50, config: str | None = None
    ) -> CallListing:
        if config is not None:
            known(config)
        return CallListing(calls=tuple(list_calls(turns(), limit=limit, config=config)))

    @app.get("/v1/calls/{session_id}")
    def call(session_id: str) -> CallDetail:
        logged = [r for r in turns() if r.session_id == session_id]
        if not logged:
            raise HTTPException(404, detail=f"unknown call {session_id!r}")
        return CallDetail(session_id=session_id, turns=tuple(logged))

    @app.get("/v1/calls/{session_id}/audio/{trace_id}/{who}")
    def clip(session_id: str, trace_id: str, who: Clip) -> FileResponse:
        rec = next(
            (r for r in turns() if r.session_id == session_id and r.trace_id == trace_id), None
        )
        path = turn_log.clip(rec, who) if turn_log is not None and rec is not None else None
        if path is None or not path.is_file():
            raise HTTPException(
                404, detail=f"no {who} clip for turn {trace_id!r} of {session_id!r}"
            )
        return FileResponse(path, media_type="audio/wav")

    @app.get("/v1/kb")
    def kb(
        config: str | None = None,
        q: str | None = None,
        k: Annotated[int, Query(ge=1, le=100)] = 6,
        ids: Annotated[str | None, Query(description="Comma-separated chunk ids")] = None,
    ) -> KnowledgeListing:
        name = known(config or stream.default_config)
        if q:
            try:
                chunks = knowledge.search(name, q, k)
            except Exception as e:  # a missing extra or index, named instead of a bare 500
                detail = f"retriever of {name!r} unavailable: {type(e).__name__}: {e}"
                raise HTTPException(503, detail=detail) from e
        else:
            chunks = knowledge.chunks(name)
        if ids is not None:
            wanted = {i.strip() for i in ids.split(",")}
            chunks = [c for c in chunks if c.id in wanted]
        return KnowledgeListing(scenario=knowledge.scenario(name), chunks=tuple(chunks))

    @app.get("/v1/results")
    def results() -> ResultListing:
        return ResultListing(results=tuple(latest_results(results_dir)))

    if web_dir is not None and (Path(web_dir) / "index.html").is_file():
        dist = Path(web_dir)
        app.mount("/assets", StaticFiles(directory=dist / "assets", check_dir=False), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def console(path: str) -> FileResponse:
            if path.split("/", 1)[0] in API_ROOTS:
                raise HTTPException(404, detail=f"no route /{path}")
            return FileResponse(console_file(dist, path))

    else:

        @app.get("/")
        def root() -> dict[str, str]:
            return {
                "status": "ok",
                "api": "/v1/configs, /v1/calls, /v1/kb, /v1/results and the WebSocket /v1/ws",
                "docs": "/docs",
                "console": "not built: `pnpm build` in web/ puts it in web/dist, served here",
            }

    return app
