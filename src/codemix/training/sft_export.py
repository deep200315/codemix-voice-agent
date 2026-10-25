"""Writes SFT examples in mlx-lm's chat format: {train,valid,test}.jsonl + manifest.json.

`valid` is carved from train *by template* (Review Focus #2): validation loss is measured
on persona x situation templates the adapter never trained on, and a test template can
never reach train or valid.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from codemix.domain.sft import (
    SFT_SPLITS,
    SftExample,
    SftManifest,
    SftSource,
    SftSplit,
    SftSplitStats,
)
from codemix.synth.split import split_by_template
from codemix.synth.stats import file_sha256
from codemix.training.sft_data import gold_context_stats
from codemix.training.token_count import APPROX_COUNTER, TokenCounter, approx_tokens

MANIFEST = "manifest.json"


def assign_splits(
    train: Sequence[SftExample],
    test: Sequence[SftExample],
    *,
    valid_frac: float = 0.1,
    seed: int = 0,
) -> dict[SftSplit, list[SftExample]]:
    shared = {e.template_id for e in train} & {e.template_id for e in test}
    if shared:
        raise ValueError(f"{len(shared)} templates are in both train and test, e.g. {min(shared)}")
    fit, valid = split_by_template(train, test_frac=valid_frac, seed=seed)
    return {"train": fit, "valid": valid, "test": list(test)}


def shared_templates(splits: Mapping[SftSplit, Sequence[SftExample]]) -> int:
    """Templates that occur in more than one split (0 unless something leaked)."""
    seen: dict[str, set[SftSplit]] = {}
    for name, examples in splits.items():
        for e in examples:
            seen.setdefault(e.template_id, set()).add(name)
    return sum(len(names) > 1 for names in seen.values())


def split_stats(
    examples: Sequence[SftExample], counter: TokenCounter, *, sha256: str = ""
) -> SftSplitStats:
    chars = [sum(len(m.content) for m in e.messages) for e in examples]
    tokens = [counter(e.messages) for e in examples]
    n = len(examples)
    return SftSplitStats(
        rows=n,
        templates=len({e.template_id for e in examples}),
        dialogues=len({e.dialogue_id for e in examples}),
        max_chars=max(chars, default=0),
        mean_chars=sum(chars) / n if n else 0.0,
        max_tokens=max(tokens, default=0),
        mean_tokens=sum(tokens) / n if n else 0.0,
        sha256=sha256,
    )


def write_mlx_chat_jsonl(
    train: Sequence[SftExample],
    test: Sequence[SftExample],
    out_dir: str | Path,
    *,
    source: SftSource,
    valid_frac: float = 0.1,
    seed: int = 0,
    token_counter: TokenCounter = approx_tokens,
    token_counter_name: str = APPROX_COUNTER,
) -> SftManifest:
    """Write the three splits; the manifest is written last, so its presence means complete."""
    splits = assign_splits(train, test, valid_frac=valid_frac, seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)
    stats: dict[SftSplit, SftSplitStats] = {}
    for name in SFT_SPLITS:
        path = out / f"{name}.jsonl"
        path.write_text("".join(e.mlx_line() + "\n" for e in splits[name]), encoding="utf-8")
        stats[name] = split_stats(splits[name], token_counter, sha256=file_sha256(path))
    manifest = SftManifest(
        created_at=datetime.now(UTC),
        source=source,
        valid_frac=valid_frac,
        seed=seed,
        token_counter=token_counter_name,
        splits=stats,
        gold_context={name: gold_context_stats(splits[name]) for name in SFT_SPLITS},
        shared_templates=shared_templates(splits),
    )
    (out / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def read_manifest(data_dir: str | Path) -> SftManifest:
    return SftManifest.model_validate_json((Path(data_dir) / MANIFEST).read_text("utf-8"))
