import numpy as np
import pytest

from codemix.audio.io import float_to_pcm16, pcm16_to_float, resample


def test_pcm16_round_trip_and_clipping() -> None:
    audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0], dtype=np.float32)
    pcm = float_to_pcm16(audio)
    assert len(pcm) == 2 * audio.size
    ints = np.frombuffer(pcm, dtype="<i2").tolist()
    assert ints == [0, 16384, -16384, 32767, -32767, 32767, -32767]
    back = pcm16_to_float(pcm)
    assert back.dtype == np.float32
    assert np.allclose(back, np.clip(audio, -1, 1), atol=1e-4)


def test_pcm16_rejects_odd_byte_count() -> None:
    with pytest.raises(ValueError, match="even"):
        pcm16_to_float(b"\x00\x01\x02")


def test_resample_is_a_noop_at_the_same_rate() -> None:
    audio = np.ones(10, dtype=np.float64)
    out = resample(audio, 16_000, 16_000)
    assert out.dtype == np.float32 and out.size == 10


def test_resample_changes_length() -> None:
    pytest.importorskip("soxr")
    out = resample(np.zeros(48_000, dtype=np.float32), 48_000, 16_000)
    assert out.dtype == np.float32 and out.size == 16_000
