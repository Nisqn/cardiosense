"""CardioSense - Step 8: why does the model choose N, S or V?

Uses SHAP on test patients (DS2) to show:
  1. which measurements matter most for each class, over many beats
  2. for one example beat of each class: the beat itself and its top 3 reasons

Run from the repo root (after scripts.train_model):
    python -m scripts.explain_model

Output:
    terminal                          the example explanations in words
    figures/explain_by_class.png      the 10 most important features per class
    figures/explain_examples.png      one N, S and V beat with their reasons
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cardiosense.beats import AFTER_S, BEFORE_S
from cardiosense.data import load_record
from cardiosense.explain import explain_beat, make_explainer, shap_values
from cardiosense.filters import bandpass
from cardiosense.model import CLASSES, load_beats, load_model, normalize_per_record, predict

Path("figures").mkdir(exist_ok=True)
COLORS = {"N": "tab:blue", "S": "tab:orange", "V": "tab:red"}

model, features, normalized = load_model()
df = load_beats()
if normalized:
    df = normalize_per_record(df, features)
test = df[df.split == "DS2"].copy()
test["pred"], _ = predict(model, features, test)

# a sample of correctly classified test beats: up to 600 per class
rng = np.random.default_rng(0)
sample = pd.concat([g.sample(min(len(g), 600), random_state=0)
                    for _, g in test[test.pred == test.aami].groupby("aami")])
explainer = make_explainer(model)
values = shap_values(explainer, model, sample[features])
print(f"Explained {len(sample)} correctly classified test beats\n")

# ---------------------------------------- figure 1: importance per class
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for k, c in enumerate(CLASSES):
    rows = (sample.aami == c).to_numpy()
    if not rows.any():
        continue
    push = pd.Series(values[rows, :, k].mean(axis=0), index=features)
    top = push.sort_values().tail(10)
    ax[k].barh(top.index, top.values, color=COLORS[c])
    ax[k].set_title(f"What makes the model say {c}")
    ax[k].set_xlabel(f"Average push towards {c}")
    ax[k].grid(axis="x", alpha=0.3)
fig.suptitle("SHAP: the measurements that support each answer (test patients)")
fig.tight_layout()
fig.savefig("figures/explain_by_class.png", dpi=150)

# ---------------------------------------- figure 2: one example per class
fig, ax = plt.subplots(1, 3, figsize=(16, 6))
signals = {}
for k, c in enumerate(CLASSES):
    rows = np.flatnonzero((sample.aami == c).to_numpy())
    if len(rows) == 0:
        continue
    i = rows[np.argmax(values[rows, :, k].sum(axis=1))]       # the clearest example
    beat = sample.iloc[i]
    reasons = explain_beat(values[i], beat, features, c)

    rid = beat.record
    if rid not in signals:
        rec = load_record(rid)
        signals[rid] = (bandpass(rec.signal, rec.fs), rec.fs)
    ecg, fs = signals[rid]
    p = int(beat["sample"])
    a, b = int(BEFORE_S * fs), int(AFTER_S * fs)
    window = int(1.5 * fs)
    t = (np.arange(p - window, p + window) - p) / fs * 1000
    ax[k].plot(t, ecg[p - window: p + window], color="tab:gray", lw=0.8)
    ax[k].plot(t[window - a: window + b], ecg[p - a: p + b], color=COLORS[c], lw=1.5)
    ax[k].set_title(f"Record {rid}: model says {c} ({beat.symbol} by cardiologists)")
    ax[k].set_xlabel("Time from this beat (ms)")
    ax[k].grid(alpha=0.3)
    text = "Why:\n" + "\n".join(f"{n + 1}. {r}" for n, (r, _) in enumerate(reasons))
    ax[k].text(0, -0.2, text, transform=ax[k].transAxes, fontsize=10, va="top")

    print(f"{c} beat, record {rid}, sample {p}:")
    for n, (r, v) in enumerate(reasons):
        print(f"   {n + 1}. {r}   (push {v:+.2f})")
    print()
fig.suptitle("One beat of each class (coloured) with its neighbours, and the model's reasons")
fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.32, wspace=0.2)
fig.savefig("figures/explain_examples.png", dpi=150)
print("Saved figures/explain_by_class.png and figures/explain_examples.png")
plt.show()
