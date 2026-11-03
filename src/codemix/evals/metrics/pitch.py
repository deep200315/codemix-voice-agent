"""Median speaking pitch of a clip: a voice's apparent gender, measured rather than assumed.

The Telugu voice "Priya" spoke for weeks with a male speaker (median f0 166 Hz) because nobody
had listened for gender (results/2026-10-30/tts_female_screen.md); the voice benchmark records
this number for every voice so that cannot happen silently again. Adult female speech sits
around 165-255 Hz, male around 85-180 Hz.
"""

import numpy as np

FRAME_S = 0.04
HOP_S = 0.02
F0_MIN_HZ = 70.0
F0_MAX_HZ = 400.0
VOICING = 0.5  # normalized autocorrelation peak a frame needs to count as voiced


def f0_median(audio: np.ndarray, sr: int) -> float | None:
    """Median f0 over voiced frames by autocorrelation (70-400 Hz); None if nothing is voiced.

    Frames quieter than half the clip's RMS are skipped (silence, breaths, unvoiced
    consonants), as are frames whose autocorrelation peak is below `VOICING`.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    frame, hop = int(FRAME_S * sr), int(HOP_S * sr)
    lag_min, lag_max = int(sr / F0_MAX_HZ), int(sr / F0_MIN_HZ)
    if frame <= lag_max or x.size < frame:
        return None
    level = float(np.sqrt(np.mean(x**2))) or 1.0
    f0s: list[float] = []
    for start in range(0, x.size - frame, hop):
        seg = x[start : start + frame]
        if float(np.sqrt(np.mean(seg**2))) < 0.5 * level:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[frame - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lag = lag_min + int(np.argmax(ac[lag_min:lag_max]))
        if ac[lag] < VOICING:
            continue
        f0s.append(sr / lag)
    return round(float(np.median(f0s)), 1) if f0s else None
