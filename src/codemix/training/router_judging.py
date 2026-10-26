"""Blind A/B judging of small-vs-large pairs: export jobs for the judges, ingest their scores.

`export_jobs` writes `jobs_XX.jsonl` with each pair's two replies as A and B in a seeded
random order (half the jobs have the small reply as A), the judges' `RUBRIC.md`, and a
private `key.json` (job_id -> the slot holding the small reply) that judges must not see.
`ingest_scores` un-blinds the judges' `JudgeScore` lines into `RouterLabel` rows.
"""

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import TypeAdapter

from codemix.domain.router_pairs import JobChunk, JudgeJob, JudgeScore, RouterPair, Slot
from codemix.domain.routing_eval import RouterLabel
from codemix.training.model_jsonl import read_models, write_models
from codemix.training.router_rubric import rubric_markdown

KEY_FILE = "key.json"
RUBRIC_FILE = "RUBRIC.md"
_KEY: TypeAdapter[dict[str, Slot]] = TypeAdapter(dict[str, Slot])


class ScoreIngestError(ValueError):
    """The score files do not cover the exported jobs exactly once each."""

    def __init__(self, missing: Sequence[str], duplicates: Sequence[str], unknown: Sequence[str]):
        self.missing, self.duplicates, self.unknown = list(missing), list(duplicates), list(unknown)
        parts = [
            f"{len(ids)} {what} ({_preview(ids)})"
            for what, ids in (("missing", missing), ("duplicate", duplicates), ("unknown", unknown))
            if ids
        ]
        super().__init__("judge scores do not match the jobs: " + "; ".join(parts))


def _preview(ids: Sequence[str], n: int = 10) -> str:
    return ", ".join(ids[:n]) + (f", ... {len(ids) - n} more" if len(ids) > n else "")


def to_job(pair: RouterPair, small_slot: Slot) -> JudgeJob:
    a, b = (pair.small, pair.large) if small_slot == "A" else (pair.large, pair.small)
    context = tuple(
        JobChunk(id=i, text=t) for i, t in zip(pair.context_ids, pair.context_texts, strict=True)
    )
    return JudgeJob(job_id=pair.id, history=pair.history, context=context, a=a, b=b)


def export_jobs(
    pairs: Sequence[RouterPair],
    out_dir: str | Path,
    *,
    n_files: int = 4,
    seed: int = 0,
    key_path: str | Path | None = None,
    force: bool = False,
) -> list[Path]:
    """Write the job files, RUBRIC.md and the key (default `<out_dir>/key.json`).

    Refuses to replace an existing key with a different one unless `force`: scores already
    written against the old A/B order would be un-blinded wrongly.
    """
    if not pairs:
        raise ValueError("no pairs to export")
    if len({p.id for p in pairs}) != len(pairs):
        raise ValueError("duplicate pair ids")
    rng = random.Random(seed)
    order = list(pairs)
    rng.shuffle(order)
    half = (len(order) + 1) // 2
    slots: list[Slot] = ["A" if i < half else "B" for i in range(len(order))]
    rng.shuffle(slots)
    key = {p.id: s for p, s in zip(order, slots, strict=True)}
    out_dir = Path(out_dir)
    key_file = Path(key_path) if key_path is not None else out_dir / KEY_FILE
    if key_file.exists() and not force and read_key(key_file) != key:
        raise ValueError(f"{key_file} holds a different A/B key; pass force to replace it")
    jobs = [to_job(p, s) for p, s in zip(order, slots, strict=True)]
    n = max(1, min(n_files, len(jobs)))
    paths = [write_models(jobs[i::n], out_dir / f"jobs_{i:02d}.jsonl") for i in range(n)]
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    (out_dir / RUBRIC_FILE).write_text(rubric_markdown(), encoding="utf-8")
    return paths


def read_key(path: str | Path) -> dict[str, Slot]:
    return _KEY.validate_json(Path(path).read_bytes())


def read_scores(paths: Sequence[str | Path]) -> list[JudgeScore]:
    """Every score line of every file; a malformed or out-of-range line fails with file:line."""
    return [s for path in paths for s in read_models(path, JudgeScore)]


def ingest_scores(
    pairs: Sequence[RouterPair],
    key: Mapping[str, Slot],
    score_files: Sequence[str | Path],
    *,
    allow_missing: bool = False,
) -> list[RouterLabel]:
    """Un-blind the judges' scores into `RouterLabel`s, in pair order.

    Raises `ScoreIngestError` for a job scored twice, a score for a job not in the key, or
    (unless `allow_missing`, which skips them) jobs nobody scored.
    """
    by_id = {p.id: p for p in pairs}
    if absent := [j for j in key if j not in by_id]:
        raise ValueError(f"{len(absent)} jobs in the key are not in the pairs: {_preview(absent)}")
    scores = read_scores(score_files)
    counts = Counter(s.job_id for s in scores)
    duplicates = sorted(j for j, n in counts.items() if n > 1)
    unknown = sorted(j for j in counts if j not in key)
    missing = [j for j in key if j not in counts]
    if duplicates or unknown or (missing and not allow_missing):
        raise ScoreIngestError(missing, duplicates, unknown)
    by_job = {s.job_id: s for s in scores}
    return [_label(p, key[p.id], by_job[p.id]) for p in pairs if p.id in by_job]


def _label(pair: RouterPair, small_slot: Slot, score: JudgeScore) -> RouterLabel:
    small, large = score.score_a, score.score_b
    if small_slot == "B":
        small, large = large, small
    return RouterLabel(
        id=pair.id,
        call_id=pair.call_id,
        features=pair.features,
        small_score=small,
        large_score=large,
    )
