"""Checks for the plain-word explanations.

Run from the repo root with:  pytest
"""
import numpy as np
import pandas as pd

from cardiosense.explain import describe, explain_beat, make_explainer, shap_values
from cardiosense.model import make_model


def test_sentences():
    assert "early" in describe("pre_rr_vs_local", 0.7)
    assert "on time" in describe("pre_rr_vs_local", 1.0)
    assert "late" in describe("pre_rr_vs_local", 1.8)
    assert "pause" in describe("post_vs_pre_rr", 1.6)
    assert "wider" in describe("qrs_width", 0.04)
    assert "as usual" in describe("qrs_+20ms", 0.01)
    assert "below" in describe("qrs_+20ms", -0.4)


def test_reasons_point_at_the_feature_that_matters():
    rng = np.random.default_rng(0)
    n = 600
    label = rng.choice(["N", "S", "V"], n, p=[0.8, 0.1, 0.1])
    X = pd.DataFrame({"pre_rr_vs_local": np.where(label == "S", 0.7, 1.0) + 0.03 * rng.standard_normal(n),
                      "qrs_width": np.where(label == "V", 0.05, 0.0) + 0.005 * rng.standard_normal(n),
                      "noise": rng.standard_normal(n)})
    features = list(X.columns)
    model = make_model().fit(X, label)
    values = shap_values(make_explainer(model), model, X)
    s_beat = np.flatnonzero(label == "S")[0]
    v_beat = np.flatnonzero(label == "V")[0]
    assert "early" in explain_beat(values[s_beat], X.iloc[s_beat], features, "S")[0][0]
    assert "wider" in explain_beat(values[v_beat], X.iloc[v_beat], features, "V")[0][0]
