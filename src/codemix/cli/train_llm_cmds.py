"""`codemix train-llm` (Task 11): QLoRA fine-tune of the dialogue LLM on prep-sft data."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.cli.options import SFT_DIR
from codemix.config.loader import ConfigError
from codemix.config.settings import get_settings


def train_llm(
    config: Path = Path("configs/train/llm_lora_mlx.yaml"),
    data: Annotated[Path, typer.Option(help="Output of `codemix prep-sft`")] = SFT_DIR,
    dry_run: bool = typer.Option(False, help="Write mlx-lm's YAML and print the command only"),
    resume: bool = typer.Option(
        False, help="Continue from the latest numbered checkpoint in the adapter path"
    ),
) -> None:
    """QLoRA fine-tune of the dialogue LLM with mlx-lm (Apple Silicon)."""
    from codemix.config.loader import load_yaml
    from codemix.evals.report import write_result
    from codemix.training.llm_lora_mlx import (
        LoraTrainConfig,
        run_training,
        train_command,
        write_mlx_lora_yaml,
    )
    from codemix.training.sft_export import MANIFEST, read_manifest

    try:
        cfg = load_yaml(config, LoraTrainConfig)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    if not (data / "train.jsonl").is_file():
        typer.echo(f"{data}: no train.jsonl; run `codemix prep-sft` first", err=True)
        raise typer.Exit(1)
    if (data / MANIFEST).is_file():
        manifest = read_manifest(data)
        if manifest.max_tokens > cfg.max_seq_length:
            typer.echo(
                f"WARNING: longest example is {manifest.max_tokens} tokens "
                f"({manifest.token_counter}) > max_seq_length {cfg.max_seq_length}; "
                "mlx-lm truncates from the end, cutting off the reply being trained on",
                err=True,
            )
    main_dir, resume_from = cfg.adapter_path, None
    if resume:
        from codemix.training.llm_lora_mlx import count_examples, total_iters
        from codemix.training.lora_resume import latest_checkpoint, resume_config

        ckpt = latest_checkpoint(main_dir)
        if ckpt is None:
            typer.echo(f"{main_dir}: no NNNNNNN_adapters.safetensors to resume from", err=True)
            raise typer.Exit(1)
        total = total_iters(cfg, count_examples(data / "train.jsonl"))
        try:
            cfg = resume_config(cfg, total=total, start=ckpt.iteration, checkpoint=ckpt.path)
        except ValueError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from e
        resume_from = ckpt.iteration
        typer.echo(
            f"resuming from {ckpt.path.name}: {cfg.iters} of {total} steps left, "
            f"lr {cfg.learning_rate:.3g} -> {cfg.min_learning_rate:.3g}, seed {cfg.seed}",
            err=True,
        )
    path = write_mlx_lora_yaml(cfg, data)
    typer.echo(path.read_text(encoding="utf-8"))
    typer.echo(" ".join(train_command(cfg, data)))
    if dry_run:
        return
    log_path = main_dir / "train.log"
    typer.echo(f"training; log -> {log_path} (tail -f to follow)", err=True)
    log = run_training(cfg, data, log_path=log_path, resume_from=resume_from)
    if resume_from is not None and log.returncode == 0:
        from codemix.training.lora_resume import finalize_resume

        finalize_resume(cfg.adapter_path, main_dir)
    (main_dir / "training_log.json").write_text(log.model_dump_json(indent=2), "utf-8")
    out = write_result(log, f"train_{cfg.name}", get_settings().results_dir)
    best = log.best_val
    typer.echo(
        f"exit {log.returncode}; final train loss {log.final_train_loss}; best val "
        f"{best.loss if best else None} @ {best.iteration if best else None}; test loss "
        f"{log.test_loss}; truncated batches {log.truncation_warnings} -> {out}"
    )
    if log.returncode != 0:
        raise typer.Exit(log.returncode or 1)
