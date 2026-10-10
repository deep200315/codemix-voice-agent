from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

from codemix.audio.io import load_audio  # noqa: E402


def test_load_resamples_downmixes_and_slices(tmp_path: Path) -> None:
    sr = 8_000
    stereo = np.stack([np.ones(2 * sr), np.zeros(2 * sr)], axis=1).astype(np.float32) * 0.5
    path = tmp_path / "x.wav"
    sf.write(path, stereo, sr)

    audio = load_audio(path)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert audio.size == 2 * 16_000
    assert np.isclose(audio[1000:-1000].mean(), 0.25, atol=1e-3)

    clip = load_audio(path, start_s=0.5, end_s=1.0)
    assert clip.size == 8_000
