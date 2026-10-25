"""Telephone-channel augmentation for audio-mode agent evals (plan.md §7.1).

Background noise at a target SNR -> 8 kHz narrowband (300-3400 Hz) -> G.711-style μ-law
codec -> back to the ASR rate. Everything is seeded, so a run is reproducible. Resampling
needs soxr (the [asr] extra).
"""

import numpy as np

PHONE_SR = 8_000
PHONE_BAND = (300.0, 3400.0)
MU = 255


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr_in == sr_out:
        return x
    import soxr

    return np.asarray(soxr.resample(x, sr_in, sr_out), dtype=np.float32)


def bandpass(
    audio: np.ndarray, sr: int, low_hz: float, high_hz: float, *, edge_hz: float = 50.0
) -> np.ndarray:
    """Zero-phase FFT band-pass with raised-cosine edges `edge_hz` wide (less ringing)."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x.astype(np.float32)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    gain = np.ones_like(freqs)
    lo = np.clip((freqs - (low_hz - edge_hz)) / edge_hz, 0.0, 1.0)
    hi = np.clip(((high_hz + edge_hz) - freqs) / edge_hz, 0.0, 1.0)
    gain *= 0.5 - 0.5 * np.cos(np.pi * lo)
    gain *= 0.5 - 0.5 * np.cos(np.pi * hi)
    return np.fft.irfft(np.fft.rfft(x) * gain, n=x.size).astype(np.float32)


def phone_band(audio: np.ndarray, sr: int, *, band: tuple[float, float] = PHONE_BAND) -> np.ndarray:
    """Narrowband telephone audio at 8 kHz."""
    return bandpass(resample(audio, sr, PHONE_SR), PHONE_SR, *band)


def add_noise(
    audio: np.ndarray, snr_db: float, *, seed: int = 0, noise: np.ndarray | None = None
) -> np.ndarray:
    """Mix in noise at `snr_db` (white noise, or a looped clip such as background chatter).

    Silent input stays silent: SNR is undefined without signal power.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    p_signal = float(np.mean(x**2)) if x.size else 0.0
    if p_signal == 0.0:
        return x.astype(np.float32)
    rng = np.random.default_rng(seed)
    if noise is None:
        n = rng.standard_normal(x.size)
    else:
        clip = np.asarray(noise, dtype=np.float64).reshape(-1)
        offset = int(rng.integers(clip.size))
        n = np.resize(np.roll(clip, -offset), x.size)
    p_noise = float(np.mean(n**2))
    if p_noise == 0.0:
        return x.astype(np.float32)
    scale = float(np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10))))
    return (x + scale * n).astype(np.float32)


def noise_only(n: int, *, level_dbfs: float = -30.0, seed: int = 0) -> np.ndarray:
    """White noise at an RMS level in dBFS (a line with no speech on it)."""
    rng = np.random.default_rng(seed)
    return (10 ** (level_dbfs / 20) * rng.standard_normal(n)).astype(np.float32)


def mu_law_encode(audio: np.ndarray, mu: int = MU) -> np.ndarray:
    """Float in [-1, 1] -> 8-bit μ-law codes (uint8)."""
    x = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    y: np.ndarray = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return np.round((y + 1.0) / 2.0 * mu).astype(np.uint8)


def mu_law_decode(codes: np.ndarray, mu: int = MU) -> np.ndarray:
    y = 2.0 * np.asarray(codes, dtype=np.float64) / mu - 1.0
    return (np.sign(y) * ((1.0 + mu) ** np.abs(y) - 1.0) / mu).astype(np.float32)


def mu_law(audio: np.ndarray, mu: int = MU) -> np.ndarray:
    """Encode + decode: the quantization a G.711 phone codec adds."""
    return mu_law_decode(mu_law_encode(audio, mu), mu)


def phone_line(
    audio: np.ndarray,
    sr: int,
    *,
    snr_db: float | None = 15.0,
    seed: int = 0,
    noise: np.ndarray | None = None,
    codec: bool = True,
    out_sr: int | None = None,
) -> np.ndarray:
    """Noise at the caller's end, then the narrowband line and codec. Returns `out_sr` audio
    (default: the 8 kHz line rate). `noise`, if given, is at `sr`."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if snr_db is not None:
        x = add_noise(x, snr_db, seed=seed, noise=noise)
    x = phone_band(x, sr)
    if codec:
        x = mu_law(x)
    return resample(x, PHONE_SR, out_sr or PHONE_SR)
