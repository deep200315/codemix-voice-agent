"""Writes ASR manifests as JSONL with audio paths relative to the manifest."""

import os
from collections.abc import Iterable
from pathlib import Path

from codemix.domain.asr_eval import AsrManifestRow


def write_manifest(rows: Iterable[AsrManifestRow], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            rel = Path(os.path.relpath(row.audio_path.resolve(), path.parent.resolve()))
            f.write(row.model_copy(update={"audio_path": rel}).model_dump_json() + "\n")
    return path
