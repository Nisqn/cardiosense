"""Checks for the classifier helpers.

Run from the repo root with:  pytest
"""
import numpy as np
import pandas as pd

from cardiosense.model import META, feature_columns, make_model, normalize_per_record, predict


def fake_beats(n=600, seed=0):
    """N beats are on time and narrow, S beats early, V beats early and wide."""
    rng = np.random.default_rng(seed)
    label = rng.choice(["N", "S", "V"], n, p=[0.8, 0.1, 0.1])
    early = np.where(label == "N", 1.0, 0.7) + 0.05 * rng.standard_normal(n)
    width = np.where(label == "V", 0.15, 0.04) + 0.01 * rng.standard_normal(n)
    return pd.DataFrame({"record": "x", "split": "DS1", "sample": np.arange(n),
                         "symbol": label, "aami": label,
                         "pre_rr_vs_local": early, "qrs_width": width})


def test_meta_columns_are_not_features():
    f = feature_columns(fake_beats())
    assert f == ["pre_rr_vs_local", "qrs_width"]
    assert not set(f) & set(META)


def test_model_learns_simple_rules():
    train, test = fake_beats(seed=0), fake_beats(seed=1)
    features = feature_columns(train)
    model = make_model().fit(train[features], train.aami)
    pred, proba = predict(model, features, test)
    assert (pred == test.aami).mean() > 0.95
    assert np.allclose(proba.sum(axis=1), 1)        # probabilities add up to 1


def test_normalisation_is_per_patient_and_skips_rr():
    df = pd.DataFrame({"record": ["a", "a", "a", "b", "b", "b"],
                       "qrs_width": [0.10, 0.10, 0.20, 0.04, 0.04, 0.08],
                       "pre_rr_vs_local": [1.0, 1.0, 0.7, 1.0, 1.0, 0.7]})
    out = normalize_per_record(df, ["qrs_width", "pre_rr_vs_local"])
    assert np.allclose(out.qrs_width, [0, 0, 0.10, 0, 0, 0.04])
    assert out.pre_rr_vs_local.equals(df.pre_rr_vs_local)
