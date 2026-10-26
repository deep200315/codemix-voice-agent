"""Audio loading and resampling (need the [asr] extra: soundfile, soxr); PCM16 conversion."""

from pathlib import Path

import numpy as np

TARGET_SR = 16_000


def load_audio(
    path: str | Path,
    start_s: float | None = None,
    end_s: float | None = None,
    *,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Read a (slice of a) file as mono float32 at `sr` Hz."""
    import soundfile as sf
    import soxr

    info = sf.info(str(path))
    start = round((start_s or 0.0) * info.samplerate)
    stop = round(end_s * info.samplerate) if end_s is not None else None
    audio, file_sr = sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if file_sr != sr:
        mono = soxr.resample(mono, file_sr, sr)
    return np.ascontiguousarray(mono, dtype=np.float32)


def audio_duration_s(path: str | Path) -> float:
    """Length of an audio file from its header, without decoding it."""
    import soundfile as sf

    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> Path:
    """Write mono float audio as 16-bit PCM WAV, creating parent folders."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32).reshape(-1), sr, subtype="PCM_16")
    return path


def pcm16_to_float(data: bytes) -> np.ndarray:
    """Little-endian 16-bit PCM bytes -> float32 in [-1, 1). No extra needed."""
    if len(data) % 2:
        raise ValueError(f"PCM16 needs an even byte count, got {len(data)}")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    """Mono float audio -> little-endian 16-bit PCM bytes, clipping to [-1, 1]."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


def resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    """Mono float32 resampling with soxr ([asr] extra); a no-op when the rates match."""
    audio = np.asarray(audio, dtype=np.float32)
    if from_sr == to_sr:
        return audio
    import soxr

    return np.ascontiguousarray(soxr.resample(audio, from_sr, to_sr), dtype=np.float32)
