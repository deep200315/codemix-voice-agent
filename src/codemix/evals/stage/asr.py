"""ASR stage eval: WER/CER overall and per slice tag (Task 3)."""

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from codemix.audio.io import TARGET_SR, load_audio
from codemix.domain.asr_eval import AsrManifestRow, AsrReport, AsrRunMeta, AsrUtterance
from codemix.evals.metrics.asr_slices import aggregate, by_tag
from codemix.evals.metrics.wer import utterance_counts
from codemix.evals.stage.progress import ProgressLog
from codemix.interfaces.asr import ASR
from codemix.text.normalize import normalize

AudioLoader = Callable[[Path, float | None, float | None], np.ndarray]


def read_manifest(path: str | Path) -> list[AsrManifestRow]:
    """Parse a JSONL manifest; relative audio paths resolve against its folder."""
    path = Path(path)
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = AsrManifestRow.model_validate_json(line)
        except ValidationError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
        if not row.audio_path.is_absolute():
            row = row.model_copy(update={"audio_path": path.parent / row.audio_path})
        rows.append(row)
    return rows


def decode_row(asr: ASR, row: AsrManifestRow, loader: AudioLoader) -> AsrUtterance:
    audio = loader(row.audio_path, row.start_s, row.end_s)
    t0 = time.perf_counter()
    transcript = asr.transcribe(audio, TARGET_SR)
    decode_s = time.perf_counter() - t0
    ref, hyp = normalize(row.text), normalize(transcript.text)
    return AsrUtterance(
        id=row.id,
        tags=row.tags,
        audio_s=audio.size / TARGET_SR,
        ref_norm=ref,
        hyp_norm=hyp,
        hyp_raw=transcript.text,
        confidence=transcript.confidence,
        words=utterance_counts(ref, hyp),
        words_scoring=utterance_counts(
            normalize(ref, for_scoring=True), normalize(hyp, for_scoring=True)
        ),
        chars=utterance_counts(ref, hyp, chars=True),
        decode_s=decode_s,
        finished_at=datetime.now(UTC),
    )


def _prior_results(
    progress: ProgressLog | None, meta: AsrRunMeta, resume: bool
) -> list[AsrUtterance]:
    if progress is None:
        return []
    if resume:
        old_meta, done = progress.read()
        if old_meta is not None:
            if not old_meta.same_run(meta):
                raise ValueError(f"{progress.path} belongs to a different run: {old_meta}")
            return done
    progress.start(meta)
    return []


def evaluate_asr(
    asr: ASR,
    manifest_path: str | Path,
    *,
    config_name: str,
    model: str = "",
    loader: AudioLoader = load_audio,
    limit: int | None = None,
    progress: ProgressLog | None = None,
    resume: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> AsrReport:
    rows = read_manifest(manifest_path)[:limit]
    meta = AsrRunMeta(
        config_name=config_name,
        model=model,
        manifest=str(manifest_path),
        total=len(rows),
        started_at=datetime.now(UTC),
    )
    results = {u.id: u for u in _prior_results(progress, meta, resume)}
    for row in rows:
        if row.id in results:
            continue
        utt = decode_row(asr, row, loader)
        results[row.id] = utt
        if progress is not None:
            progress.append(utt)
        if on_progress:
            on_progress(len(results), len(rows))

    utts = [results[r.id] for r in rows]
    return AsrReport(
        config_name=config_name,
        model=model,
        manifest=str(manifest_path),
        created_at=datetime.now(UTC),
        decode_s=sum(u.decode_s for u in utts),
        overall=aggregate(utts),
        slices=by_tag(utts),
        utterances=tuple(utts),
    )
