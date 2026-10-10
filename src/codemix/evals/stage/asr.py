"""ASR stage eval: WER/CER overall and per slice tag (Task 3)."""

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from codemix.audio.io import TARGET_SR, load_audio
from codemix.domain.asr_eval import AsrManifestRow, AsrReport, AsrSliceMetrics, AsrUtterance
from codemix.evals.metrics.wer import cer, error_counts, wer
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


def slice_metrics(utts: Sequence[AsrUtterance]) -> AsrSliceMetrics:
    refs = [u.ref_norm for u in utts]
    hyps = [u.hyp_norm for u in utts]
    errors = error_counts(refs, hyps)
    return AsrSliceMetrics(
        n_utterances=len(utts),
        audio_s=sum(u.audio_s for u in utts),
        wer=errors.rate,
        errors=errors,
        wer_scoring=wer(
            [normalize(r, for_scoring=True) for r in refs],
            [normalize(h, for_scoring=True) for h in hyps],
        ),
        cer=cer(refs, hyps),
    )


def evaluate_asr(
    asr: ASR,
    manifest_path: str | Path,
    *,
    config_name: str,
    model: str = "",
    loader: AudioLoader = load_audio,
    limit: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> AsrReport:
    rows = read_manifest(manifest_path)[:limit]
    utts: list[AsrUtterance] = []
    decode_s = 0.0
    for i, row in enumerate(rows, start=1):
        audio = loader(row.audio_path, row.start_s, row.end_s)
        t0 = time.perf_counter()
        transcript = asr.transcribe(audio, TARGET_SR)
        decode_s += time.perf_counter() - t0
        utts.append(
            AsrUtterance(
                id=row.id,
                tags=row.tags,
                audio_s=audio.size / TARGET_SR,
                ref_norm=normalize(row.text),
                hyp_norm=normalize(transcript.text),
                hyp_raw=transcript.text,
                confidence=transcript.confidence,
            )
        )
        if on_progress:
            on_progress(i, len(rows))

    tags = sorted({t for u in utts for t in u.tags})
    return AsrReport(
        config_name=config_name,
        model=model,
        manifest=str(manifest_path),
        created_at=datetime.now(UTC),
        decode_s=decode_s,
        overall=slice_metrics(utts),
        slices={t: slice_metrics([u for u in utts if t in u.tags]) for t in tags},
        utterances=tuple(utts),
    )
