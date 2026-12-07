"""Checks for the "I'm not sure" option.

Run from the repo root with:  pytest
"""
import numpy as np

from cardiosense.reliability import beat_quality, is_reliable, rr_span

FS = 360
beats = np.arange(1, 20) * FS                     # one beat per second
k = np.arange(21 * FS)
clean = sum(np.exp(-((k - b) / 4) ** 2) for b in beats)
noisy = clean + 0.3 * np.random.default_rng(0).standard_normal(len(k))


def test_noise_lowers_quality():
    q_clean = np.nanmedian(beat_quality(clean + 0.01 * np.sin(k), FS, beats))
    q_noisy = np.nanmedian(beat_quality(noisy, FS, beats))
    assert q_clean > q_noisy + 10


def test_fake_beat_splits_one_interval():
    peaks = np.sort(np.append(beats, 5.5 * FS))   # a fake beat between two real ones
    rr = np.diff(peaks) / FS
    pre = np.append(np.nan, rr)
    post = np.append(rr, np.nan)
    span = rr_span(pre, post)
    fake = np.flatnonzero(peaks == 5.5 * FS)[0]
    assert span[fake] < 1.25
    assert np.nanmedian(span) > 1.8


def test_all_three_checks_must_pass():
    t = {"min_quality_db": 15, "min_confidence": 0.6}
    q = np.array([20, 10, 20, 20])
    span = np.array([2.0, 2.0, 1.0, 2.0])
    conf = np.array([0.9, 0.9, 0.9, 0.5])
    assert list(is_reliable(q, span, conf, t)) == [True, False, False, False]
