"""CardioSense - Step 5: train the classifier on DS1, test it on DS2.

Run from the repo root (after scripts.build_dataset):
    python -m scripts.train_model              (features as they are)
    python -m scripts.train_model --normalize  (shape features relative to each patient)

Output:
    terminal                          per-class results, the "always N" baseline,
                                      and S results per test patient
    models/lgbm.joblib                the trained model
    results/classification_ds2.csv    the per-class results, to open in Excel
    figures/confusion_matrix.png      what each class was predicted as
    figures/feature_importance.png    which features the model relies on most
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from cardiosense.model import (CLASSES, feature_columns, load_beats, make_model,
                               normalize_per_record, predict, save_model)

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# ------------------------------------------------------------------ data
NORMALIZE = "--normalize" in sys.argv
df = load_beats()
features = feature_columns(df)
if NORMALIZE:
    df = normalize_per_record(df, features)
train, test = df[df.split == "DS1"], df[df.split == "DS2"]
print(f"Training on DS1: {len(train)} beats from {train.record.nunique()} patients")
print(f"Testing on DS2:  {len(test)} beats from {test.record.nunique()} other patients")
print(f"{len(features)} features, per-patient normalisation: {'on' if NORMALIZE else 'off'}\n")

# ------------------------------------------------------------------ train
model = make_model()
model.fit(train[features], train.aami)
save_model(model, features, NORMALIZE)
pred, proba = predict(model, features, test)

# ------------------------------------------------------------------ results
def report(y_true, y_pred, title):
    print(f"=== {title} ===")
    print(classification_report(y_true, y_pred, labels=CLASSES, digits=3,
                                zero_division=0))

# baseline: shows why accuracy alone is misleading
report(test.aami, np.full(len(test), "N"), 'Baseline: always answer "N"')
report(test.aami, pred, "LightGBM on DS2 (patients never seen in training)")

rep = classification_report(test.aami, pred, labels=CLASSES, output_dict=True,
                            zero_division=0)
pd.DataFrame({c: {"sensitivity (recall)": rep[c]["recall"],
                  "positive predictivity (precision)": rep[c]["precision"],
                  "F1": rep[c]["f1-score"], "beats": rep[c]["support"]}
              for c in CLASSES}).T.round(3).to_csv("results/classification_ds2.csv")
print("Saved models/lgbm.joblib and results/classification_ds2.csv")

per_rec = (test.assign(pred=pred)[test.aami == "S"]
           .groupby("record")
           .agg(S_beats=("aami", "size"),
                found_as_S=("pred", lambda p: (p == "S").sum()),
                called_N=("pred", lambda p: (p == "N").sum())))
per_rec["S_recall_%"] = (100 * per_rec.found_as_S / per_rec.S_beats).round(1)
print("\nS beats per test patient (patients with 10+ S beats):")
print(per_rec[per_rec.S_beats >= 10].sort_values("S_beats", ascending=False).to_string())

# ------------------------------------------------- figure 1: confusion matrix
cm = confusion_matrix(test.aami, pred, labels=CLASSES)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center",
                color="white" if cm_pct[i, j] > 60 else "black", fontsize=10)
ax.set_xticks(range(3), CLASSES)
ax.set_yticks(range(3), CLASSES)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class (cardiologists)")
ax.set_title("DS2 confusion matrix\n(% of each true class)")
fig.tight_layout()
fig.savefig("figures/confusion_matrix.png", dpi=150)

# ------------------------------------------------ figure 2: feature importance
gain = pd.Series(model.booster_.feature_importance("gain"), index=features)
top = (gain / gain.sum() * 100).sort_values().tail(15)
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top.index, top.values, color="tab:blue")
ax.set_xlabel("Share of the model's total improvement (%)")
ax.set_title("Top 15 features the model relies on")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/feature_importance.png", dpi=150)
print("Saved figures/confusion_matrix.png and figures/feature_importance.png")
plt.show()
