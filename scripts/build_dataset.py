"""CardioSense - Step 4: build the beat dataset (one row per heartbeat).

Run from the repo root:
    python -m scripts.build_dataset
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cardiosense.beats import AAMI, BEFORE_S, AFTER_S, DS1, DS2, extract_features
from cardiosense.data import DATA_DIR, load_record
from cardiosense.evaluation import BEAT_SYMBOLS
from cardiosense.filters import bandpass

OUT = Path("data/beats.csv")
Path("figures").mkdir(exist_ok=True)
CLASSES = ["N", "S", "V"]
COLORS = {"N": "tab:blue", "S": "tab:orange", "V": "tab:red"}

available = {p.stem for p in DATA_DIR.glob("*.hea")}
tables = []
shape_examples = {c: [] for c in CLASSES}          # a few beats per class to plot
rng = np.random.default_rng(0)

for split, records in (("DS1", DS1), ("DS2", DS2)):
    for rid in records:
        if rid not in available:
            print(f"  {rid}: not found, skipped")
            continue
        rec = load_record(rid)
        ecg = bandpass(rec.signal, rec.fs)

        # Use ALL beats for the timing features, so RR intervals are right...
        is_beat = np.array([s in BEAT_SYMBOLS for s in rec.ann_symbols])
        samples, symbols = rec.ann_samples[is_beat], rec.ann_symbols[is_beat]
        feats = extract_features(ecg, rec.fs, samples)
        feats.insert(0, "aami", [AAMI.get(s) for s in symbols])
        feats.insert(0, "symbol", symbols)
        feats.insert(0, "sample", samples)
        feats.insert(0, "split", split)
        feats.insert(0, "record", rid)
        feats = feats.dropna(subset=["aami"]).dropna()
        tables.append(feats)

        
        if split == "DS1":
            a, b = int(BEFORE_S * rec.fs), int(AFTER_S * rec.fs)
            for c in CLASSES:
                pos = feats.loc[feats.aami == c, "sample"].to_numpy()
                for p in rng.choice(pos, min(30, len(pos)), replace=False):
                    seg = ecg[p - a: p + b]
                    shape_examples[c].append(seg - np.median(seg[: a // 2]))
        print(f"  {rid} ({split}): {len(feats)} beats")

df = pd.concat(tables, ignore_index=True)
df.to_csv(OUT, index=False)
print(f"\nSaved {OUT}: {len(df)} beats x {df.shape[1]} columns")

# ------------------------------------------------------------ class counts
counts = pd.crosstab(df.aami, df.split, margins=True, margins_name="total")
print("\nBeats per class (rows) and split (columns):")
print(counts.to_string())
print("\nShare of each class in the training set (DS1):")
print((df[df.split == "DS1"].aami.value_counts(normalize=True) * 100).round(2).to_string())

# ------------------------------------------------------------ figure 1: shapes
fs = 360
t = (np.arange(-int(BEFORE_S * fs), int(AFTER_S * fs)) / fs) * 1000
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for k, c in enumerate(CLASSES):
    beats = np.array(shape_examples[c])
    if len(beats) == 0:
        ax[k].set_title(f"{c}: no beats")
        continue
    for b in beats:
        ax[k].plot(t, b, color=COLORS[c], alpha=0.08, lw=0.8)
    ax[k].plot(t, np.median(beats, axis=0), color="black", lw=2, label="median")
    ax[k].set_title(f"{c} beats ({len(beats)} examples, training set)")
    ax[k].set_xlabel("Time from R peak (ms)")
    ax[k].axvline(0, color="gray", lw=0.5)
    ax[k].grid(alpha=0.3)
ax[0].set_ylabel("mV (relative to baseline)")
ax[0].legend()
fig.tight_layout()
fig.savefig("figures/class_shapes.png", dpi=150)

# ------------------------------------------------------------ figure 2: features
train = df[(df.split == "DS1") & df.aami.isin(CLASSES)]
show = [("pre_rr_vs_local", "Pre-RR / local average RR\n(< 1 = beat came early)"),
        ("post_vs_pre_rr", "Post-RR / pre-RR\n(> 1 = pause after the beat)"),
        ("qrs_width", "QRS width (s)"),
        ("qrs_area", "QRS area (mV·s)")]
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for k, (col, label) in enumerate(show):
    data = [train.loc[train.aami == c, col] for c in CLASSES]
    box = ax[k].boxplot(data, tick_labels=CLASSES, showfliers=False, patch_artist=True)
    for patch, c in zip(box["boxes"], CLASSES):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.5)
    ax[k].set_title(label, fontsize=10)
    ax[k].grid(alpha=0.3)
fig.suptitle("Key features per class, training set (boxes = middle 50% of beats)")
fig.tight_layout()
fig.savefig("figures/feature_by_class.png", dpi=150)
print("\nSaved figures/class_shapes.png and figures/feature_by_class.png")
plt.show()
