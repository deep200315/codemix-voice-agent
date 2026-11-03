import io
import wave

import numpy as np
import pytest

from codemix.audio.wav import decode_wav, encode_wav, is_wav


def test_round_trip_keeps_rate_and_samples_to_pcm16_precision() -> None:
    t = np.arange(1600) / 16_000
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    data = encode_wav(audio, 16_000)
    assert is_wav(data)
    back, sr = decode_wav(data)
    assert sr == 16_000 and back.dtype == np.float32 and back.shape == audio.shape
    assert np.max(np.abs(back - audio)) < 1 / 16_000


def test_encoding_clips_out_of_range_samples() -> None:
    back, _ = decode_wav(encode_wav(np.array([2.0, -2.0], dtype=np.float32), 8_000))
    assert back[0] == pytest.approx(32767 / 32768) and back[1] == pytest.approx(-32767 / 32768)


def test_stereo_is_averaged_to_mono() -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(24_000)
        w.writeframes(np.array([16384, 0, 16384, 0], dtype="<i2").tobytes())
    audio, sr = decode_wav(buf.getvalue())
    assert sr == 24_000 and audio.tolist() == [0.25, 0.25]


def test_rejects_what_it_cannot_read() -> None:
    assert not is_wav(b"\x00\x01" * 10)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8_000)
        w.writeframes(b"\x80\x80")
    with pytest.raises(ValueError, match="16-bit"):
        decode_wav(buf.getvalue())
    with pytest.raises(ValueError, match="sample rate"):
        encode_wav(np.zeros(4, dtype=np.float32), 0)
