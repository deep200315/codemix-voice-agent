from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from codemix.domain.enums import Emotion, Lang
from codemix.domain.tts_eval import TtsSampleRow

SYSTEMS = ("baseline", "improved")
N_PER_EMOTION = 2  # 5 emotions x 2 = 10 clips per system


def write_manifest(folder: Path, system: str) -> Path:
    """A rendered-sample manifest (audio files are not written; tests fake the loader)."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        TtsSampleRow(
            id=f"{emotion}-hi-en-{i:02d}",
            system=system,
            text="aapki EMI kal due hai",
            emotion=emotion,
            lang=Lang.HI_EN,
            audio_path=Path("wavs") / f"{emotion}-hi-en-{i:02d}.wav",
            sample_rate=8_000,
            duration_s=0.1,
        )
        for emotion in Emotion
        for i in range(1, N_PER_EMOTION + 1)
    ]
    path = folder / "manifest.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def manifests(tmp_path: Path) -> list[Path]:
    return [write_manifest(tmp_path / "samples" / s, s) for s in SYSTEMS]


class FakeLoader:
    def __init__(self) -> None:
        self.paths: list[Path] = []

    def __call__(self, path: Path, sr: int) -> np.ndarray:
        self.paths.append(path)
        return np.full(sr // 10, 0.25, dtype=np.float32)


@pytest.fixture
def make_loader() -> Callable[[], FakeLoader]:
    return FakeLoader
