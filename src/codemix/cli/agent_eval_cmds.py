"""`codemix eval-agent` (Task 14): multi-turn agent eval with simulated callers."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.config.loader import ConfigError
from codemix.config.settings import get_settings


def eval_agent(
    suite: Annotated[list[Path], typer.Option(help="Suite YAML; repeat for several")],
    config: Path = Path("configs/stub.yaml"),
    mode: str = typer.Option("text", help="text | audio (TTS -> phone line -> ASR)"),
    simulator_model: str | None = typer.Option(None, help="Caller-simulator model name"),
    judge_model: str | None = typer.Option(None, help="Judge model name; omit for rules only"),
    llm_base_url: str | None = typer.Option(
        None, help="OpenAI-compatible server; default mlx_lm.server on :8080 (exo: :52415/v1)"
    ),
    api_key_env: str | None = typer.Option(None, help="Env var with the server's API key"),
    judge_labels: Annotated[
        Path | None, typer.Option(help="Hand labels: calibrate the judge, gate on κ")
    ] = None,
    judge_compliance: bool = typer.Option(False, help="Also ask the judge about compliance"),
    export_labels: Annotated[
        Path | None, typer.Option(help="Write the conversations out for hand labelling")
    ] = None,
    parallel: int = typer.Option(1, min=1, help="Concurrent cases (thread-safe agents only)"),
    limit: int | None = typer.Option(None, help="Only the first N cases of each suite"),
    snr_db: float = typer.Option(15.0, help="Audio mode: background-noise SNR"),
    seed: int = 0,
    name: str | None = typer.Option(None, help="Result name; default agent_<suite>_<config>"),
    rescore: bool = typer.Option(
        False, help="Score the run's saved conversations again (scorer or judge changed)"
    ),
) -> None:
    """Multi-turn agent eval with simulated callers (golden + red-team suites)."""
    from codemix.evals.agent.run_eval import DEFAULT_LLM_BASE_URL, AgentEvalOptions, run_agent_eval

    if mode not in ("text", "audio"):
        raise typer.BadParameter(f"{mode!r} is not text or audio", param_hint="--mode")
    opts = AgentEvalOptions(
        suites=tuple(suite),
        config=config,
        mode="audio" if mode == "audio" else "text",
        simulator_model=simulator_model,
        judge_model=judge_model,
        llm_base_url=llm_base_url or DEFAULT_LLM_BASE_URL,
        api_key_env=api_key_env,
        judge_labels=judge_labels,
        judge_compliance=judge_compliance,
        export_labels=export_labels,
        parallel=parallel,
        limit=limit,
        snr_db=snr_db,
        seed=seed,
        name=name,
        rescore=rescore,
    )
    try:
        reports = run_agent_eval(opts, get_settings(), echo=lambda m: typer.echo(m, err=True))
    except (ConfigError, ValueError, RuntimeError) as e:  # incl. the judge calibration gate
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    for md in reports:
        typer.echo(md.read_text(encoding="utf-8"))
        typer.echo(f"-> {md}", err=True)
