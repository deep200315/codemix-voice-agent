"""`codemix bench-llm`: MLX dialogue-LLM latency with the prefix KV cache off vs on.

`off` and `on` share the two-chunk prefill (static prefix, then the rest); `one-pass` is
mlx-lm's plain single-pass prefill, the schedule MLX used before the prefix cache.
"""

from pathlib import Path
from typing import Annotated

import typer

from codemix.cli.options import SYNTH_TEST, synth_rows
from codemix.config.loader import load_pipeline_config
from codemix.config.settings import get_settings


def bench_llm(
    config: Path = Path("configs/local_mlx.yaml"),
    rows: Annotated[Path, typer.Option(help="Synth rows to build prompts from")] = SYNTH_TEST,
    adapter: Annotated[
        Path | None, typer.Option(help="Local LoRA adapter dir; overrides llm.small.adapter")
    ] = None,
    limit: int = typer.Option(30, min=1, help="Prompts to time (the first N rows)"),
    k: int | None = typer.Option(None, help="Chunks per turn; default the config's retriever k"),
    max_tokens: int | None = typer.Option(
        None, min=1, help="Default: the config's llm.small.max_new_tokens"
    ),
    temperature: float = typer.Option(0.0, min=0.0, help="0 = greedy: both modes must agree"),
    name: str | None = typer.Option(None, help="Result name; default bench_llm_<config>"),
) -> None:
    """Time the MLX dialogue LLM with prefix KV-cache reuse off vs on (and one-pass prefill)."""
    from codemix.components.factory import build_retriever
    from codemix.components.llm.mlx import load_mlx_runner
    from codemix.components.llm.scenario_prompt import load_scenario_prompt
    from codemix.config.stages import MlxLLMConfig
    from codemix.evals.report import write_markdown, write_result
    from codemix.evals.stage.llm_bench import bench_llm as run_bench
    from codemix.evals.stage.llm_bench import to_markdown
    from codemix.services.dialogue.retrieval_query import retrieval_query

    settings = get_settings()
    cfg = load_pipeline_config(config)
    llm_cfg = cfg.llm.small
    if not isinstance(llm_cfg, MlxLLMConfig):
        raise typer.BadParameter(f"times the mlx backend; llm.small is {llm_cfg.kind!r}")
    if adapter is not None:
        llm_cfg = llm_cfg.model_copy(update={"adapter": str(adapter)})
    prompt = load_scenario_prompt(cfg.scenario, settings.scenarios_dir)
    retriever = build_retriever(cfg.retriever)
    top_k = k if k is not None else int(getattr(cfg.retriever, "k", 4))
    prompts = [
        prompt.messages(r.history, retriever.search(retrieval_query(r.history), k=top_k)[:top_k])
        for r in synth_rows(rows)[:limit]
    ]
    if not prompts:
        raise typer.BadParameter(f"no rows in {rows}")
    del retriever  # free the embedder before anything is timed

    cached = load_mlx_runner(llm_cfg.model_copy(update={"prefix_cache": True}), prompt)
    uncached = cached.with_prefix_cache(False)
    one_pass = cached.with_prefix_cache(False, anchor=())
    modes = {"off": uncached, "on": cached, "one-pass": one_pass}
    n_tokens = max_tokens or llm_cfg.max_new_tokens
    for runner in modes.values():  # warm-up: Metal kernels compile on first use
        runner.generate(prompts[0], n_tokens, temperature)

    def on_progress(i: int, n: int) -> None:
        if i % 10 == 0 or i == n:
            typer.echo(f"  {i}/{n}", err=True)

    report = run_bench(
        modes,
        prompts,
        max_tokens=n_tokens,
        temperature=temperature,
        config_name=cfg.name,
        model=llm_cfg.model,
        adapter=llm_cfg.adapter,
        rows_path=str(rows),
        on_progress=on_progress,
    )
    run_name = name or f"bench_llm_{cfg.name}"
    day = report.created_at.date()
    out = write_result(report, run_name, settings.results_dir, day=day)
    write_markdown(to_markdown(report), run_name, settings.results_dir, day=day)
    typer.echo(to_markdown(report))
    typer.echo(f"-> {out}", err=True)
