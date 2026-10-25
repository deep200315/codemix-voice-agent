"""Corrected review items -> next fine-tuning round's data, under a new manifest hash (§8.5).

An export writes `relabelled.jsonl` (every corrected item, with its call history, for LLM SFT)
and `asr_manifest.jsonl` (corrected transcripts that have audio, readable by the ASR eval and
LoRA trainer), then `manifest.json`. `manifest_hash` covers the file hashes and the parent
manifest, so any relabel produces a new hash and a model logged with it traces back to exactly
this data.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from codemix.domain.asr_eval import AsrManifestRow
from codemix.domain.review import RelabelManifest, ReviewItem
from codemix.synth.stats import file_sha256

RELABELLED = "relabelled.jsonl"
ASR_MANIFEST = "asr_manifest.jsonl"


def _write_lines(path: Path, lines: Iterable[str]) -> Path:
    path.write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")
    return path


def manifest_hash(files: dict[str, str], parent: str | None) -> str:
    payload = json.dumps({"files": files, "parent": parent}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def export_relabelled(
    items: Iterable[ReviewItem], out_dir: str | Path, *, parent: str | None = None
) -> RelabelManifest:
    """`parent` is the manifest hash of the data the current model was trained on."""
    labelled = sorted((i for i in items if i.labelled), key=lambda i: i.id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    asr_rows = [
        AsrManifestRow(id=i.id, audio_path=Path(i.audio_ref), text=i.corrected_text)
        for i in labelled
        if i.corrected_text and i.audio_ref
    ]
    paths = (
        _write_lines(out / RELABELLED, (i.model_dump_json() for i in labelled)),
        _write_lines(out / ASR_MANIFEST, (r.model_dump_json() for r in asr_rows)),
    )
    files = {p.name: file_sha256(p) for p in paths}
    manifest = RelabelManifest(
        created_at=datetime.now(UTC),
        parent=parent,
        n_items=len(labelled),
        by_reason=dict(sorted(Counter(r for i in labelled for r in i.reasons).items())),
        files=files,
        manifest_hash=manifest_hash(files, parent),
    )
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", "utf-8")
    return manifest
