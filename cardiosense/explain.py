"""Explaining each answer in plain words, with SHAP.

SHAP splits one prediction into a contribution per feature: how much each
measurement pushed the model towards (positive) or away from (negative) the
class it chose. The features with the largest positive push are the reasons.

explain_beat() turns the top reasons into sentences such as
"came early: 68% of the usual gap after the previous beat".
With per-patient normalisation (step 5), shape features are differences from
this patient's usual beat, so the sentences say "than usual".
"""
import numpy as np
import pandas as pd
import shap

from cardiosense.model import CLASSES


def make_explainer(model) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def shap_values(explainer, model, X: pd.DataFrame) -> np.ndarray:
    """Array of shape (beats, features, classes), classes in CLASSES order."""
    v = explainer.shap_values(X)
    if isinstance(v, list):
        v = np.stack(v, axis=-1)
    return v[..., [list(model.classes_).index(c) for c in CLASSES]]


def describe(feature: str, value: float) -> str:
    """One feature value as a short sentence."""
    ms = 1000 * value
    if feature == "pre_rr_vs_local":
        if value < 0.9:
            return f"came early: {value:.0%} of the usual gap after the previous beat"
        if value > 1.15:
            return f"came late: {value:.0%} of the usual gap after the previous beat"
        return f"came on time ({value:.0%} of the usual gap)"
    if feature == "pre_rr_vs_record":
        if value < 0.9:
            return f"came early for this patient ({value:.0%} of their typical gap)"
        if value > 1.15:
            return f"came late for this patient ({value:.0%} of their typical gap)"
        return f"normal timing for this patient ({value:.0%} of their typical gap)"
    if feature == "post_vs_pre_rr":
        return (f"followed by a pause ({value:.1f}x the gap before it)"
                if value > 1.2 else "no pause after the beat")
    if feature in ("pre_rr", "post_rr", "local_rr"):
        name = {"pre_rr": "since the previous beat", "post_rr": "until the next beat",
                "local_rr": "average gap between recent beats"}[feature]
        return f"{value:.2f} s {name}"
    if feature == "qrs_width":
        return (f"QRS {abs(ms):.0f} ms wider than usual" if ms > 5 else
                f"QRS {abs(ms):.0f} ms narrower than usual" if ms < -5 else "QRS width as usual")
    if feature == "qrs_area":
        return "QRS bigger than usual" if value > 0.01 else \
               "QRS smaller than usual" if value < -0.01 else "QRS size as usual"
    small = abs(value) < 0.05
    if feature in ("r_amp", "qrs_max"):
        return "R peak height as usual" if small else \
            f"R peak {abs(value):.2f} mV {'taller' if value > 0 else 'lower'} than usual"
    if feature == "qrs_min":
        return "downward dip as usual" if small else \
            f"downward dip {abs(value):.2f} mV {'deeper' if value < 0 else 'shallower'} than usual"
    if feature == "t_amp":
        return "T wave as usual" if small else \
            f"T wave {abs(value):.2f} mV {'higher' if value > 0 else 'lower or inverted'} than usual"
    if feature.startswith(("qrs_", "t_")):
        part, offset = ("QRS", feature[4:]) if feature.startswith("qrs_") else ("T wave", feature[2:])
        return f"{part} shape as usual at {offset}" if small else \
            f"{part} {abs(value):.2f} mV {'above' if value > 0 else 'below'} usual at {offset}"
    return f"{feature} = {value:.3g}"


def explain_beat(values: np.ndarray, row: pd.Series, features: list[str],
                 predicted: str, top: int = 3) -> list[tuple[str, float]]:
    """Top reasons for one beat: [(sentence, contribution), ...], strongest first.
    `values` is this beat's SHAP array of shape (features, classes)."""
    contrib = values[:, CLASSES.index(predicted)]
    best = np.argsort(contrib)[::-1][:top]
    return [(describe(features[i], row[features[i]]), float(contrib[i]))
            for i in best if contrib[i] > 0]
