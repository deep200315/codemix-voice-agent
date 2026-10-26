from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")

from codemix.audio.io import load_audio, write_wav  # noqa: E402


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


def test_write_wav_round_trips_and_creates_folders(tmp_path: Path) -> None:
    audio = np.linspace(-0.5, 0.5, 2_400, dtype=np.float32)
    path = write_wav(tmp_path / "a" / "b.wav", audio, 24_000)
    back, sr = sf.read(path, dtype="float32")
    assert sr == 24_000 and back.shape == audio.shape
    assert np.allclose(back, audio, atol=1e-4)


def test_audio_duration_reads_the_header(tmp_path: Path) -> None:
    from codemix.audio.io import audio_duration_s, write_wav

    path = write_wav(tmp_path / "a.wav", np.zeros(24_000, dtype=np.float32), 16_000)
    assert audio_duration_s(path) == 1.5
