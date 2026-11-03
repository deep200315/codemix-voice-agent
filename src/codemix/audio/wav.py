"""In-memory 16-bit PCM WAV, with the standard library only (no soundfile).

Cloud speech APIs take and return audio as bytes: the caller's turn goes up as a WAV body, and
a voice may come back as raw PCM or wrapped in a WAV container. Encoding in memory keeps the
caller's audio off the disk, and the stdlib keeps the cloud stages free of the [asr] extra.
"""

import io
import wave

import numpy as np

from codemix.audio.io import float_to_pcm16, pcm16_to_float


def encode_wav(audio: np.ndarray, sr: int) -> bytes:
    """Mono float audio in [-1, 1] -> a 16-bit PCM WAV file's bytes (clipped, not scaled)."""
    if sr <= 0:
        raise ValueError(f"sample rate must be positive, got {sr}")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(float_to_pcm16(audio))
    return buf.getvalue()


def is_wav(data: bytes) -> bool:
    return data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """A 16-bit PCM WAV file's bytes -> (mono float32, sample rate); channels are averaged."""
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"expected 16-bit PCM WAV, got {8 * w.getsampwidth()}-bit")
        channels, sr = w.getnchannels(), w.getframerate()
        frames = w.readframes(w.getnframes())
    audio = pcm16_to_float(frames)
    if channels > 1:
        audio = audio[: audio.size // channels * channels].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), sr
