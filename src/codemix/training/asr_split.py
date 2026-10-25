"""Recording-level validation splits and the train/test leakage guard for ASR rows (Task 10).

MUCS cuts each recording into many segments that share a speaker, a topic and a microphone,
so a recording is either in training or held out, never both. A recording is the stem of its
audio file (MUCS wav.scp keys), so the same file name in another folder counts as the same
recording.
"""

import random
from collections.abc import Iterable, Sequence

from codemix.domain.asr_eval import AsrManifestRow


class LeakageError(ValueError):
    """Training rows share recordings with a held-out set."""


def recording_id(row: AsrManifestRow) -> str:
    return row.audio_path.stem


def recordings(rows: Iterable[AsrManifestRow]) -> set[str]:
    return {recording_id(r) for r in rows}


def split_by_recording(
    rows: Sequence[AsrManifestRow], valid_fraction: float, *, seed: int = 0
) -> tuple[list[AsrManifestRow], list[AsrManifestRow]]:
    """(train, valid): about `valid_fraction` of the recordings, at least one, chosen by seed."""
    if not 0.0 <= valid_fraction < 1.0:
        raise ValueError(f"valid_fraction must be in [0, 1), got {valid_fraction}")
    recs = sorted(recordings(rows))
    n_valid = round(len(recs) * valid_fraction)
    if valid_fraction > 0 and len(recs) > 1:
        n_valid = min(max(n_valid, 1), len(recs) - 1)
    held = set(random.Random(seed).sample(recs, n_valid))
    train = [r for r in rows if recording_id(r) not in held]
    return train, [r for r in rows if recording_id(r) in held]


def shared_recordings(a: Iterable[AsrManifestRow], b: Iterable[AsrManifestRow]) -> set[str]:
    return recordings(a) & recordings(b)


def check_disjoint(
    train: Iterable[AsrManifestRow], other: Iterable[AsrManifestRow], *, what: str
) -> None:
    shared = sorted(shared_recordings(train, other))
    if shared:
        raise LeakageError(
            f"{len(shared)} recordings are in both the training rows and the {what} rows "
            f"(e.g. {', '.join(shared[:5])}); remove them from the training manifest"
        )


def train_and_valid(
    train: Sequence[AsrManifestRow],
    valid: Sequence[AsrManifestRow] | None,
    test: Sequence[AsrManifestRow] | None,
    *,
    valid_fraction: float,
    seed: int = 0,
) -> tuple[Sequence[AsrManifestRow], Sequence[AsrManifestRow]]:
    """(train, valid) rows, once training shares no recording with `test` or `valid`.

    Without `valid`, whole recordings of `train` are held out for validation.
    """
    if test is not None:
        check_disjoint(train, test, what="test")
    if valid is None:
        return split_by_recording(train, valid_fraction, seed=seed)
    check_disjoint(train, valid, what="validation")
    return train, valid
