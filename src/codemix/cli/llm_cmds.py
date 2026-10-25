"""`codemix chat | eval-dialogue`: talk to the dialogue LLM and evaluate it on held-out rows."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.cli.options import SYNTH_TEST, synth_rows
from codemix.config.loader import load_pipeline_config, load_scenario
from codemix.config.settings import get_settings


def chat(
    config: Path = Path("configs/local_mlx.yaml"),
    say: Annotated[
        list[str] | None, typer.Option(help="Caller turns to send in order; omit for interactive")
    ] = None,
) -> None:
    """Text-mode conversation with the configured LLM + retriever (no audio)."""
    import time

    from codemix.components.factory import build_llm, build_retriever
    from codemix.services.dialogue.manager import DialogueManager

    cfg = load_pipeline_config(config)
    scenario = load_scenario(cfg.scenario, get_settings().scenarios_dir)
    manager = DialogueManager(scenario, build_llm(cfg.llm.small), build_retriever(cfg.retriever))
    turns = iter(say) if say else iter(lambda: input("caller> "), "")
    for text in turns:
        t0 = time.perf_counter()
        step = manager.run_turn("cli", text)
        r = step.reply
        if say:
            typer.echo(f"caller> {text}")
        typer.echo(f"agent>  {r.text}")
        typer.echo(
            f"        [{r.emotion} | {r.action} | cites {list(r.citations)} | "
            f"intent {step.signals.intent} | {time.perf_counter() - t0:.1f}s]"
        )


def eval_dialogue(
    config: Path = Path("configs/local_mlx.yaml"),
    rows: Annotated[Path, typer.Option(help="Held-out synth rows")] = SYNTH_TEST,
    adapter: Annotated[
        Path | None, typer.Option(help="Local LoRA adapter dir; overrides llm.small.adapter")
    ] = None,
    limit: int | None = typer.Option(None, help="Only the first N rows (smoke runs)"),
    k: int | None = typer.Option(None, help="Chunks per turn; default the config's retriever k"),
    name: str | None = typer.Option(
        None, help="Result name; default dialogue_<config>[_<adapter>]"
    ),
    resume: bool = typer.Option(False, help="Continue a run from its progress log"),
) -> None:
    """Dialogue-LLM eval: schema, emotion/action, language match, policy, citations."""
    from codemix.components.factory import build_llm, build_retriever
    from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.dialogue import evaluate_dialogue
    from codemix.evals.stage.dialogue_progress import DialogueProgressLog
    from codemix.evals.stage.dialogue_report import summary, to_markdown

    settings = get_settings()
    cfg = load_pipeline_config(config)
    llm_cfg = cfg.llm.small
    if adapter is not None:
        if "adapter" not in type(llm_cfg).model_fields:
            raise typer.BadParameter(f"llm kind {llm_cfg.kind!r} takes no adapter")
        llm_cfg = llm_cfg.model_copy(update={"adapter": str(adapter)})
    adapter_ref: str | None = getattr(llm_cfg, "adapter", None)
    llm = build_llm(llm_cfg)
    prompt = getattr(llm, "prompt", None)
    if not isinstance(prompt, ScenarioPrompt):
        prompt = load_scenario_prompt(cfg.scenario, settings.scenarios_dir)
    run_name = name or f"dialogue_{cfg.name}" + (
        f"_{Path(adapter_ref).name}" if adapter_ref else ""
    )
    progress = DialogueProgressLog(settings.results_dir / "live" / f"{run_name}.jsonl")
    typer.echo(f"progress log: {progress.path}", err=True)

    def on_progress(i: int, n: int) -> None:
        if i % 25 == 0 or i == n:
            typer.echo(f"  {i}/{n}", err=True)

    report = evaluate_dialogue(
        llm,
        synth_rows(rows),
        prompt,
        build_retriever(cfg.retriever),
        k=k if k is not None else int(getattr(cfg.retriever, "k", 4)),
        limit=limit,
        progress=progress,
        resume=resume,
        config_name=cfg.name,
        model=str(getattr(llm_cfg, "model", llm_cfg.kind)),
        adapter=adapter_ref,
        rows_path=str(rows),
        on_progress=on_progress,
    )
    day = report.created_at.date()
    write_result(report, run_name, settings.results_dir, day=day, raw=True)
    write_result(summary(report), run_name, settings.results_dir, day=day)
    md = write_markdown(to_markdown(report), run_name, settings.results_dir, day=day)
    typer.echo(md.read_text(encoding="utf-8"))
