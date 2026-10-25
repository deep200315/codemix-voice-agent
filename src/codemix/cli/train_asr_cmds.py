"""`codemix train-asr | merge-asr` (Task 10): LoRA fine-tune of Whisper and its merge."""

import os
import signal
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Annotated

import typer

from codemix.config.loader import ConfigError
from codemix.config.settings import get_settings

if TYPE_CHECKING:
    from codemix.domain.asr_training import AsrTrainStep, AsrValidPoint

MUCS_TRAIN = Path("data/manifests/mucs_hi-en_train.jsonl")
MUCS_TEST = Path("data/manifests/mucs_hi-en_test.jsonl")


def _echo_line(line: "AsrTrainStep | AsrValidPoint") -> None:
    if line.kind == "train":
        typer.echo(
            f"step {line.step} epoch {line.epoch:.2f} loss {line.loss:.4f} lr {line.lr:.2e} "
            f"{line.sec_per_step:.2f} s/step",
            err=True,
        )
    else:
        wer = "n/a" if line.wer is None else f"{line.wer:.1%}"
        typer.echo(f"valid @ {line.step}: loss {line.loss:.4f} WER {wer} ({line.seconds:.0f} s)")


def train_asr(
    config: Path = Path("configs/train/asr_lora_whisper_small.yaml"),
    train: Annotated[Path, typer.Option(help="ASR manifest from `codemix prep-mucs`")] = MUCS_TRAIN,
    valid: Annotated[
        Path | None, typer.Option(help="Validation manifest; default: held-out recordings")
    ] = None,
    test_manifest: Annotated[
        Path, typer.Option(help="Must share no recording with --train; skipped if missing")
    ] = MUCS_TEST,
    max_steps: int | None = typer.Option(None, help="Override max_steps (smoke runs)"),
    output_dir: Annotated[Path | None, typer.Option(help="Override output_dir")] = None,
    resume: bool = typer.Option(False, help="Continue from the latest checkpoint in output_dir"),
) -> None:
    """LoRA fine-tune of Whisper on an ASR manifest (PyTorch on MPS, CUDA or CPU)."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch is imported
    from pydantic import ValidationError

    from codemix.config.loader import load_yaml
    from codemix.evals.metrics.wer import wer
    from codemix.evals.report import write_result
    from codemix.evals.stage.asr import read_manifest
    from codemix.training.asr_config import AsrTrainConfig
    from codemix.training.asr_lora import train_asr_lora

    overrides = {"max_steps": max_steps, "output_dir": output_dir}
    try:
        cfg = load_yaml(config, AsrTrainConfig)
        cfg = AsrTrainConfig.model_validate(
            cfg.model_dump() | {k: v for k, v in overrides.items() if v is not None}
        )
    except (ConfigError, ValidationError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    if not train.is_file():
        typer.echo(f"{train}: no manifest; run `codemix prep-mucs <train dir> --out {train}`")
        raise typer.Exit(1)
    test_rows = read_manifest(test_manifest) if test_manifest.is_file() else None
    if test_rows is None:
        typer.echo(f"WARNING: {test_manifest} missing: train/test leakage NOT checked", err=True)

    interrupted = False

    def on_sigint(signum: int, frame: FrameType | None) -> None:
        nonlocal interrupted
        interrupted = True
        signal.signal(signal.SIGINT, signal.default_int_handler)  # a second Ctrl-C aborts
        typer.echo("Ctrl-C: stopping after this step (checkpoint, then --resume)", err=True)

    signal.signal(signal.SIGINT, on_sigint)
    typer.echo(
        f"training -> {cfg.output_dir} (log: {cfg.output_dir / 'train_log.jsonl'})", err=True
    )
    try:
        run = train_asr_lora(
            cfg,
            read_manifest(train),
            valid_rows=read_manifest(valid) if valid else None,
            test_rows=test_rows,
            wer_fn=wer,
            resume=resume,
            stop=lambda step: interrupted,
            on_log=_echo_line,
        )
    except ValueError as e:  # leakage, a mismatched resume, too few rows
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    best, data = run.best_valid, run.data
    rate = "n/a" if data.tokens_per_s_p99 is None else f"{data.tokens_per_s_p99:.1f}"
    typer.echo(
        f"{run.stop_reason} at step {run.steps}/{run.total_steps}; {data.kept} rows "
        f"({data.audio_hours:.1f} h; dropped {data.empty_text} empty, {data.too_long} too long, "
        f"{data.too_many_tokens} over the token limit); label tokens/s p99 {rate} (calibrates "
        f"hf_whisper tokens_per_s); best valid WER "
        f"{'n/a' if best is None or best.wer is None else f'{best.wer:.1%} @ {best.step}'}; "
        f"adapter {run.adapter_dir or '(none: resume to finish)'}"
    )
    if max_steps is None and run.stop_reason != "stopped":
        typer.echo(f"-> {write_result(run, f'train_{cfg.name}', get_settings().results_dir)}")


def merge_asr(
    adapter_dir: Path,
    out_dir: Path,
    base_model: str | None = typer.Option(None, help="Default: the adapter's base model"),
) -> None:
    """Merge a Whisper LoRA adapter into its base model as a full HF checkpoint."""
    from codemix.training.asr_merge import merge_and_save

    if not (adapter_dir / "adapter_config.json").is_file():
        typer.echo(f"{adapter_dir}: no adapter_config.json", err=True)
        raise typer.Exit(1)
    typer.echo(f"merged -> {merge_and_save(adapter_dir, out_dir, base_model=base_model)}")
