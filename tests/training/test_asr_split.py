from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.asr_eval import AsrManifestRow
from codemix.training.asr_split import (
    LeakageError,
    check_disjoint,
    recording_id,
    shared_recordings,
    split_by_recording,
)


def _rows(recordings: int, segments: int, folder: str = "train") -> list[AsrManifestRow]:
    return [
        AsrManifestRow(
            id=f"{folder}-{r}-{s}",
            audio_path=Path(folder) / "Audio" / f"{1000 + r}.wav",
            text="कल pay करूँगा",
            start_s=float(s),
            end_s=float(s + 1),
        )
        for r in range(recordings)
        for s in range(segments)
    ]


def test_recording_is_the_wav_stem() -> None:
    assert recording_id(_rows(1, 1)[0]) == "1000"


def test_split_holds_out_whole_recordings() -> None:
    rows = _rows(50, 6)
    train, valid = split_by_recording(rows, 0.1, seed=3)
    assert len({recording_id(r) for r in valid}) == 5
    assert len(valid) == 5 * 6  # every segment of a held-out recording
    assert len(train) + len(valid) == len(rows)
    assert not shared_recordings(train, valid)


def test_split_is_deterministic_per_seed() -> None:
    rows = _rows(50, 2)
    assert split_by_recording(rows, 0.1, seed=1) == split_by_recording(rows, 0.1, seed=1)
    assert split_by_recording(rows, 0.1, seed=1)[1] != split_by_recording(rows, 0.1, seed=2)[1]


def test_split_keeps_at_least_one_recording_each_side() -> None:
    train, valid = split_by_recording(_rows(3, 2), 0.01)
    assert len({recording_id(r) for r in valid}) == 1 and len(train) == 4
    assert split_by_recording(_rows(3, 2), 0.0) == (_rows(3, 2), [])
    with pytest.raises(ValueError, match="valid_fraction"):
        split_by_recording(_rows(3, 2), 1.0)


def test_leakage_guard_compares_recordings_not_segments() -> None:
    train = _rows(10, 3, "train")
    test = [r.model_copy(update={"id": "t" + r.id}) for r in _rows(12, 1, "test")[10:]]
    check_disjoint(train, test, what="test")  # 1010.wav, 1011.wav: unseen recordings
    leaked = _rows(12, 1, "test")[8:]  # 1008.wav is a train recording, different segment
    with pytest.raises(LeakageError, match=r"2 recordings .* test .*1008"):
        check_disjoint(train, leaked, what="test")


def test_mucs_style_manifests_do_not_leak(asr_clips: Callable[..., list[Any]]) -> None:
    train = asr_clips(4, folder="train/Audio")
    test = [r.model_copy(update={"id": f"test-{r.id}"}) for r in asr_clips(4, folder="test/Audio")]
    with pytest.raises(LeakageError):
        check_disjoint(train, test, what="test")  # same file names in both splits
    check_disjoint(train[:4], test[4:], what="test")
