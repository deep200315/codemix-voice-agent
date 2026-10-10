"""Audio loading. Needs the [asr] extra (soundfile, soxr)."""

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


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> Path:
    """Write mono float audio as 16-bit PCM WAV, creating parent folders."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32).reshape(-1), sr, subtype="PCM_16")
    return path
