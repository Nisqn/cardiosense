"""The heartbeat classifier: LightGBM on the per-beat features.

LightGBM builds many small decision trees one after another. Each new tree
tries to fix the mistakes of the trees before it ("gradient boosting").
It works very well on tables of features like ours, trains in seconds, and
works with SHAP explanations later.

Settings: 300 small trees with a low learning rate, each seeing a random 80% of
the beats and features (both limit memorising). class_weight="balanced" makes
rare classes (S, V) count more, so the model can't just answer "N". The settings
are fixed in advance, never tuned on the test set.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

CLASSES = ["N", "S", "V"]
META = ["record", "split", "sample", "symbol", "aami"]
MODEL_PATH = Path("models/lgbm.joblib")


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column that is not information about where the beat came from."""
    return [c for c in df.columns if c not in META]


def load_beats(path: str | Path = "data/beats.csv") -> pd.DataFrame:
    """Read the dataset and keep only the classes we classify."""
    df = pd.read_csv(path, dtype={"record": str})
    return df[df.aami.isin(CLASSES)].reset_index(drop=True)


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


def save_model(model, features: list[str], path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features}, path)


def load_model(path: Path = MODEL_PATH):
    saved = joblib.load(path)
    return saved["model"], saved["features"]


def predict(model, features: list[str], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted class, probability of each class) for every row."""
    proba = model.predict_proba(df[features])
    return model.classes_[np.argmax(proba, axis=1)], proba
