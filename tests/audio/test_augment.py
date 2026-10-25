import numpy as np
import pytest

from codemix.audio.augment import (
    PHONE_SR,
    add_noise,
    bandpass,
    mu_law,
    mu_law_decode,
    mu_law_encode,
    noise_only,
    phone_band,
    phone_line,
)

SR = 16_000


def tone(hz: float, *, sr: int = SR, seconds: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2)))


def test_phone_band_is_8khz_and_narrowband() -> None:
    out = phone_band(tone(1000), SR)
    assert out.dtype == np.float32
    assert abs(out.size - PHONE_SR) <= 1
    assert rms_db(out) == pytest.approx(rms_db(tone(1000)), abs=0.5)
    assert rms_db(phone_band(tone(100), SR)) < rms_db(tone(100)) - 40


def test_bandpass_cuts_above_the_band() -> None:
    hi = bandpass(tone(3800, sr=PHONE_SR), PHONE_SR, 300, 3400)
    mid = bandpass(tone(2000, sr=PHONE_SR), PHONE_SR, 300, 3400)
    assert rms_db(hi) < rms_db(tone(3800, sr=PHONE_SR)) - 40
    assert rms_db(mid) == pytest.approx(rms_db(tone(2000, sr=PHONE_SR)), abs=0.1)


def test_add_noise_hits_the_snr_and_is_seeded() -> None:
    clean = tone(440)
    noisy = add_noise(clean, 10.0, seed=3)
    snr = rms_db(clean) - rms_db(noisy - clean)
    assert snr == pytest.approx(10.0, abs=1e-3)
    assert np.array_equal(noisy, add_noise(clean, 10.0, seed=3))
    assert not np.array_equal(noisy, add_noise(clean, 10.0, seed=4))


def test_add_noise_with_a_background_clip() -> None:
    clean = tone(440)
    chatter = tone(700, seconds=0.3)  # shorter than the speech: looped
    noisy = add_noise(clean, 5.0, seed=0, noise=chatter)
    assert rms_db(clean) - rms_db(noisy - clean) == pytest.approx(5.0, abs=0.05)
    silent = np.zeros(100, np.float32)
    assert np.array_equal(add_noise(silent, 5.0), silent)  # SNR undefined without signal


def test_mu_law_codec() -> None:
    x = np.linspace(-1, 1, 2001, dtype=np.float32)
    codes = mu_law_encode(x)
    assert codes.dtype == np.uint8 and codes.min() == 0 and codes.max() == 255
    assert np.max(np.abs(mu_law_decode(codes) - x)) < 0.025
    speech_like = tone(440, amp=0.3)
    err = mu_law(speech_like) - speech_like
    assert rms_db(speech_like) - rms_db(err) > 30  # 8-bit μ-law SQNR is ~38 dB


def test_phone_line_is_reproducible_and_resamples_back() -> None:
    a = phone_line(tone(800), SR, snr_db=15, seed=7, out_sr=SR)
    b = phone_line(tone(800), SR, snr_db=15, seed=7, out_sr=SR)
    assert np.array_equal(a, b)
    assert abs(a.size - SR) <= 2
    assert phone_line(tone(800), SR, snr_db=None, codec=False).size == pytest.approx(
        PHONE_SR, abs=1
    )


def test_noise_only_level() -> None:
    assert rms_db(noise_only(16_000, level_dbfs=-30, seed=1)) == pytest.approx(-30, abs=0.2)
