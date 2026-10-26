import numpy as np

from codemix.audio.loudness import dbfs, match_loudness, speech_rms

SR = 16_000


def _speech(amplitude: float, pause_s: float = 0.0) -> np.ndarray:
    t = np.arange(SR) / SR
    tone = (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.concatenate([tone, np.zeros(int(pause_s * SR), np.float32)])


def test_quiet_and_loud_clips_end_at_the_same_speech_level() -> None:
    quiet, loud = match_loudness(_speech(0.02), SR), match_loudness(_speech(0.6), SR)
    for x in (quiet, loud):
        level = speech_rms(x, SR)
        assert level is not None and abs(dbfs(level) - -20.0) < 0.1


def test_pauses_do_not_change_the_level() -> None:
    a = speech_rms(_speech(0.1), SR)
    b = speech_rms(_speech(0.1, pause_s=2.0), SR)
    assert a is not None and b is not None and abs(dbfs(a) - dbfs(b)) < 0.1


def test_peak_ceiling_and_silence() -> None:
    spiky = _speech(0.01)
    spiky[100] = 0.9  # one click: matching the RMS alone would clip it
    out = match_loudness(spiky, SR, target_dbfs=-6.0)
    assert dbfs(float(np.max(np.abs(out)))) <= -1.0 + 1e-6
    silent = np.zeros(SR, np.float32)
    assert speech_rms(silent, SR) is None and np.array_equal(match_loudness(silent, SR), silent)
