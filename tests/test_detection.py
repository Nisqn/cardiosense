"""Checks for the beat detector and the scoring function, on a synthetic ECG
where we know exactly where every beat is.

Run from the repo root with:  pytest
"""
import numpy as np

from cardiosense.detection import pan_tompkins
from cardiosense.evaluation import match_beats
from cardiosense.filters import bandpass

FS = 360


def synthetic_ecg(n_beats=60, seed=0):
    """Narrow QRS spikes + T waves, irregular rhythm, baseline drift and noise."""
    rng = np.random.default_rng(seed)
    rr = rng.uniform(0.6, 1.1, n_beats) * FS          # irregular intervals
    beats = (FS + np.cumsum(rr)).astype(int)
    n = beats[-1] + FS
    k = np.arange(n)
    x = np.zeros(n)
    for b in beats:
        x += 1.2 * np.exp(-((k - b) / 3.5) ** 2)          # QRS (~20 ms wide)
        x += 0.3 * np.exp(-((k - b - 0.25 * FS) / 18) ** 2)   # T wave 250 ms later
    x += 0.4 * np.sin(2 * np.pi * 0.25 * k / FS)          # breathing drift
    x += 0.03 * rng.standard_normal(n)                    # noise
    return x, beats


def test_finds_every_beat():
    x, beats = synthetic_ecg()
    detected = pan_tompkins(bandpass(x, FS), FS)
    m = match_beats(detected, beats, FS)
    assert m.fn == 0 and m.fp == 0


def test_r_peaks_are_accurate():
    """Detected R peaks should be within 10 ms of the true position."""
    x, beats = synthetic_ecg(seed=1)
    detected = pan_tompkins(bandpass(x, FS), FS)
    errors_ms = [1000 * np.min(np.abs(detected - b)) / FS for b in beats]
    assert max(errors_ms) <= 10


def test_t_waves_not_counted():
    """Tall T waves must not be detected as extra beats."""
    x, beats = synthetic_ecg(seed=2)
    assert len(pan_tompkins(bandpass(x, FS), FS)) == len(beats)


def test_match_beats_counts():
    reference = np.array([100, 500, 900, 1300])
    detected = np.array([105, 498, 1600])   # 2 correct, 1 false, 2 missed
    m = match_beats(detected, reference, FS)
    assert (m.tp, m.fp, m.fn) == (2, 1, 2)
    assert m.sensitivity == 0.5
    assert np.isclose(m.ppv, 2 / 3)


def test_match_respects_tolerance():
    reference = np.array([1000])
    just_inside = np.array([1000 + int(0.15 * FS)])
    just_outside = np.array([1000 + int(0.15 * FS) + 1])
    assert match_beats(just_inside, reference, FS).tp == 1
    assert match_beats(just_outside, reference, FS).tp == 0
