"""Options, defaults and value helpers shared by several command modules."""

from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from codemix.config.stages import EmbedderKind
    from codemix.domain.synth import SynthRow

# Index options (build-index, eval-rag, prep-sft; drift reuses MODEL_OPT) and --registry-dir.
EMBEDDER_OPT = typer.Option("bge_m3", help="bge_m3 (needs the [rag] extra) or hashing (CI)")
MODEL_OPT = typer.Option("BAAI/bge-m3", help="Embedding model for bge_m3")
INDEX_OPT = typer.Option(None, help="Default: <data_dir>/indexes/<scenario>/<embedder>")
REGISTRY_OPT = typer.Option(None, help="Default: CODEMIX_REGISTRY_DIR (data/registry)")

# Default synth splits and SFT folder (prep-sft, train-llm, eval-dialogue).
SYNTH_TRAIN = Path("data/synth/train.jsonl")
SYNTH_TEST = Path("data/synth/test.jsonl")
SFT_DIR = Path("data/sft")


def embedder_kind(value: str) -> "EmbedderKind":
    from typing import get_args

    from codemix.config.stages import EmbedderKind

    kinds = get_args(EmbedderKind)
    if value not in kinds:
        raise typer.BadParameter(f"{value!r} is not one of {', '.join(kinds)}")
    return value  # type: ignore[return-value]


def synth_rows(path: Path) -> "list[SynthRow]":
    from codemix.domain.synth import SynthRow
    from codemix.synth.jsonl import read_jsonl

    candidates = read_jsonl(path)
    rows = [r for r in candidates if isinstance(r, SynthRow)]
    if len(rows) != len(candidates):
        typer.echo(f"{path}: skipped {len(candidates) - len(rows)} unparseable lines", err=True)
    return rows
