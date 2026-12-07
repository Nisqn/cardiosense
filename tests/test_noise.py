"""Checks that noise is added at the requested signal-to-noise ratio.

Run from the repo root with:  pytest
"""
import numpy as np

from cardiosense.filters import bandpass
from cardiosense.noise import add_noise

FS = 360
t = np.arange(0, 60, 1 / FS)
ecg = np.sin(2 * np.pi * 5 * t)
noise = np.random.default_rng(0).standard_normal(len(t) // 2)   # shorter: must wrap


def measured_snr(noisy):
    added = noisy - ecg
    return 10 * np.log10(np.var(bandpass(ecg, FS)) / np.var(added))


def test_snr_is_what_was_asked():
    for snr in (24, 6, 0, -6):
        assert abs(measured_snr(add_noise(ecg, noise, snr, FS)) - snr) < 0.1


def test_same_length_and_reproducible():
    a = add_noise(ecg, noise, 6, FS, seed=3)
    b = add_noise(ecg, noise, 6, FS, seed=3)
    assert len(a) == len(ecg) and np.array_equal(a, b)
