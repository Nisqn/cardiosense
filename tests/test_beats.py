"""Checks for the beat features, the labels and the patient split.

Run from the repo root with:  pytest
"""
import numpy as np

from cardiosense.beats import AAMI, DS1, DS2, PACED, extract_features

FS = 360


def ecg_with_beats(beats, widths):
    """Gaussian 'QRS' spikes of the given widths (in samples) at the given positions."""
    k = np.arange(beats[-1] + FS)
    x = np.zeros(len(k))
    for b, w in zip(beats, widths):
        x += np.exp(-((k - b) / w) ** 2)
    return x


def test_aami_mapping():
    assert AAMI["N"] == "N" and AAMI["L"] == "N"
    assert AAMI["A"] == "S"
    assert AAMI["V"] == "V"
    assert "+" not in AAMI and "~" not in AAMI     # not beats


def test_split_has_no_shared_patients():
    assert len(DS1) == 22 and len(DS2) == 22
    assert not set(DS1) & set(DS2)
    assert not (set(DS1) | set(DS2)) & set(PACED)


def test_early_beat_has_short_rr_and_pause_after():
    beats = np.array([360, 648, 936, 1224, 1440, 1800, 2088, 2376])  # beat 4 is early
    f = extract_features(ecg_with_beats(beats, [3] * 8), FS, beats)
    early = f.iloc[4]
    normal = f.iloc[3]
    assert early.pre_rr < normal.pre_rr
    assert early.pre_rr_vs_local < 0.9           # came early
    assert early.post_vs_pre_rr > 1.3            # followed by a pause
    assert abs(normal.pre_rr_vs_local - 1) < 0.01


def test_wide_beat_has_larger_qrs_width_and_area():
    beats = np.array([360, 720, 1080, 1440, 1800])
    widths = [3, 3, 12, 3, 3]                    # beat 2 is wide
    f = extract_features(ecg_with_beats(beats, widths), FS, beats)
    assert f.qrs_width[2] > 2 * f.qrs_width[1]
    assert f.qrs_area[2] > 2 * f.qrs_area[1]


def test_edge_beats_get_missing_values():
    beats = np.array([30, 360, 720, 1080])       # first beat too close to the start
    f = extract_features(ecg_with_beats(beats, [3] * 4), FS, beats)
    assert np.isnan(f.qrs_width[0])
    assert np.isnan(f.post_rr.iloc[-1])          # last beat has no next beat
