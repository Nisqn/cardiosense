"""The full CardioSense pipeline on one recording, in one function.

    raw ECG -> filter -> detect beats -> features -> model -> reliability checks

analyze() returns one row per detected beat with the model's answer, its
confidence, the signal quality and whether the answer can be trusted. The
noise experiments and the dashboard both use it.
"""
import numpy as np
import pandas as pd

from cardiosense.beats import extract_features
from cardiosense.detection import pan_tompkins
from cardiosense.filters import bandpass
from cardiosense.model import CLASSES, normalize_per_record
from cardiosense.reliability import beat_quality, is_reliable, rr_span


def analyze(raw: np.ndarray, fs: float, model, features: list[str], normalized: bool,
            thresholds: dict, record_id: str = "x") -> tuple[np.ndarray, pd.DataFrame]:
    """Returns (filtered ECG, one row per detected beat)."""
    ecg = bandpass(raw, fs)
    peaks = pan_tompkins(ecg, fs)
    beats = extract_features(ecg, fs, peaks)
    beats.insert(0, "sample", peaks)
    beats["record"] = record_id
    if normalized:
        beats = normalize_per_record(beats, features)

    ok = beats[features].notna().all(axis=1).to_numpy()
    proba = np.full((len(beats), len(CLASSES)), np.nan)
    if ok.any():
        proba[ok] = model.predict_proba(beats.loc[ok, features])
    order = [list(model.classes_).index(c) for c in CLASSES]
    proba = proba[:, order]

    beats["pred"] = np.where(ok, np.array(CLASSES)[np.nan_to_num(proba).argmax(axis=1)], None)
    beats["confidence"] = np.nanmax(np.where(ok[:, None], proba, -1), axis=1)
    for k, c in enumerate(CLASSES):
        beats[f"p_{c}"] = proba[:, k]
    beats["quality_db"] = beat_quality(ecg, fs, peaks)
    beats["rr_span"] = rr_span(beats.pre_rr.to_numpy(), beats.post_rr.to_numpy())
    beats["reliable"] = ok & is_reliable(beats.quality_db.to_numpy(), beats.rr_span.to_numpy(),
                                         beats.confidence.to_numpy(), thresholds)
    return ecg, beats
