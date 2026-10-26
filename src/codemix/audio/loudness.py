"""Loudness matching for listening tests: every system's clips at the same speech level.

Raters judge louder clips as better, so MOS clips are scaled to one RMS level, measured over
speech frames only (a gate skips silence, so pauses don't make a clip "quieter"), with a peak
ceiling against clipping. Indic Parler-TTS output peaks near -19 dBFS; macOS voices near -3.
"""

import numpy as np

FRAME_S = 0.02
GATE_DBFS = -50.0  # frames quieter than this are silence


def dbfs(x: float) -> float:
    return 20.0 * float(np.log10(max(x, 1e-12)))


def speech_rms(audio: np.ndarray, sr: int, *, gate_dbfs: float = GATE_DBFS) -> float | None:
    """RMS over the frames above the gate; None for silence."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    n = max(1, int(sr * FRAME_S))
    frames = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else x.reshape(1, -1)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    loud = rms[rms > 10 ** (gate_dbfs / 20)]
    return float(np.sqrt(np.mean(loud**2))) if loud.size else None


def match_loudness(
    audio: np.ndarray, sr: int, *, target_dbfs: float = -20.0, peak_dbfs: float = -1.0
) -> np.ndarray:
    """Scale to `target_dbfs` speech RMS, then down if the peak would pass `peak_dbfs`."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    level = speech_rms(x, sr)
    if level is None:
        return x
    gain = 10 ** (target_dbfs / 20) / level
    peak = float(np.max(np.abs(x))) * gain
    if peak > 10 ** (peak_dbfs / 20):
        gain *= 10 ** (peak_dbfs / 20) / peak
    return (x * gain).astype(np.float32)
