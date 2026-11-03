"""The `codemix` Typer app: every command, registered in `codemix --help` order.

Command modules define plain functions and import only light modules at the top; anything
heavy (models, servers, ML libraries) is imported inside the command body, so `--help`
stays fast and needs no extras.
"""

from collections.abc import Callable
from typing import Any

import typer

from codemix.cli import (
    agent_eval_cmds,
    apps_cmds,
    asr_cmds,
    bench_cmds,
    config_cmds,
    drift_cmds,
    fetch_cmds,
    latency_cmds,
    llm_cmds,
    ops_cmds,
    promote_cmds,
    rag_cmds,
    registry,
    router_label_cmds,
    routing_cmds,
    sft_cmds,
    synth_cmds,
    train_asr_cmds,
    train_llm_cmds,
    tts_cmds,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)

COMMANDS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("validate-config", config_cmds.validate_config),
    ("validate-scenario", config_cmds.validate_scenario),
    ("fetch", fetch_cmds.fetch),
    ("prep-mucs", asr_cmds.prep_mucs),
    ("eval-asr", asr_cmds.eval_asr),
    ("asr-summary", asr_cmds.asr_summary),
    ("render-tts", tts_cmds.render_tts),
    ("tts-serve", tts_cmds.tts_serve),
    ("eval-tts", tts_cmds.eval_tts),
    ("eval-latency", latency_cmds.eval_latency),
    ("build-index", rag_cmds.build_index_cmd),
    ("eval-rag", rag_cmds.eval_rag),
    ("router-pairs", router_label_cmds.router_pairs),
    ("router-jobs", router_label_cmds.router_jobs),
    ("router-ingest", router_label_cmds.router_ingest),
    ("train-router", routing_cmds.train_router_cmd),
    ("eval-routing", routing_cmds.eval_routing),
    ("dashboard", apps_cmds.dashboard),
    ("metrics-serve", ops_cmds.metrics_serve),
    ("synth-gate", synth_cmds.synth_gate),
    ("synth-export", synth_cmds.synth_export),
    ("synth-ingest", synth_cmds.synth_ingest),
    ("chat", llm_cmds.chat),
    ("build-reference", drift_cmds.build_reference_cmd),
    ("drift", drift_cmds.drift_cmd),
    ("shadow", ops_cmds.shadow_cmd),
    ("serve", apps_cmds.serve),
    ("demo", apps_cmds.demo),
    ("mos", apps_cmds.mos),
    ("mos-report", apps_cmds.mos_report),
    ("register", registry.register_cmd),
    ("promote", promote_cmds.promote_cmd),
    ("registry-list", registry.registry_list_cmd),
    ("prep-sft", sft_cmds.prep_sft),
    ("train-llm", train_llm_cmds.train_llm),
    ("train-asr", train_asr_cmds.train_asr),
    ("merge-asr", train_asr_cmds.merge_asr),
    ("eval-dialogue", llm_cmds.eval_dialogue),
    ("bench-llm", bench_cmds.bench_llm),
    ("eval-agent", agent_eval_cmds.eval_agent),
)

for _name, _command in COMMANDS:
    app.command(_name)(_command)
