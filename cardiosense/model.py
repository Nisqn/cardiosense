"""The heartbeat classifier: LightGBM on the per-beat features.

LightGBM builds many small decision trees one after another. Each new tree
tries to fix the mistakes of the trees before it ("gradient boosting").
It works very well on tables of features like ours, trains in seconds, and
works with SHAP explanations later.

Settings: 300 small trees with a low learning rate, each seeing a random 80% of
the beats and features (both limit memorising). class_weight="balanced" makes
rare classes (S, V) count more, so the model can't just answer "N". The settings
are fixed in advance, never tuned on the test set.

Per-patient normalisation (optional): every patient's "normal" beat looks a bit
different, so a shape feature is more useful as "how different is this beat from
this patient's typical beat" than as an absolute value. normalize_per_record()
subtracts each record's median from the shape features. It uses no labels, only
the recording itself, so it is allowed on test patients too.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

CLASSES = ["N", "S", "V"]
META = ["record", "split", "sample", "symbol", "aami"]
MODEL_PATH = Path("models/lgbm.joblib")
RR_FEATURES = ["pre_rr", "post_rr", "local_rr", "pre_rr_vs_local",
               "pre_rr_vs_record", "post_vs_pre_rr"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column that is not information about where the beat came from."""
    return [c for c in df.columns if c not in META]


def load_beats(path: str | Path = "data/beats.csv") -> pd.DataFrame:
    """Read the dataset and keep only the classes we classify."""
    df = pd.read_csv(path, dtype={"record": str})
    return df[df.aami.isin(CLASSES)].reset_index(drop=True)


def normalize_per_record(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    shape = [f for f in features if f not in RR_FEATURES]
    out = df.copy()
    out[shape] = df[shape] - df.groupby("record")[shape].transform("median")
    return out


def make_model(seed: int = 0) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=seed,
        verbose=-1,
    )


def save_model(model, features: list[str], normalized: bool,
               path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features, "normalized": normalized}, path)


def load_model(path: Path = MODEL_PATH):
    """Returns (model, features, normalized)."""
    saved = joblib.load(path)
    return saved["model"], saved["features"], saved.get("normalized", False)


def predict(model, features: list[str], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted class, probability of each class) for every row."""
    proba = model.predict_proba(df[features])
    return model.classes_[np.argmax(proba, axis=1)], proba
