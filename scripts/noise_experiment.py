"""CardioSense - Step 6: how does noise affect detection and classification?

For every test patient (DS2), every noise type and every noise level:
    clean ECG + noise -> filter -> detect beats -> features -> model -> compare
    with the cardiologists' labels.
The model is the one trained in step 5, on clean training patients only.

Run from the repo root (after scripts.train_model):
    python -m scripts.noise_experiment            (all 22 test patients, ~5 min)
    python -m scripts.noise_experiment --quick    (5 patients, ~1 min, for trying out)

Output:
    results/noise_results.csv        every combination, to open in Excel
    figures/noise_curves.png         performance vs noise level, per noise type
    figures/noise_examples.png       what the noise levels look like
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from cardiosense.beats import AAMI, DS2, extract_features
from cardiosense.data import DATA_DIR, load_record
from cardiosense.detection import pan_tompkins
from cardiosense.evaluation import (BEAT_SYMBOLS, beat_annotations, label_detections,
                                    match_beats)
from cardiosense.filters import bandpass
from cardiosense.model import CLASSES, load_model, normalize_per_record, predict
from cardiosense.noise import NOISE_TYPES, add_noise, download_noise, load_noise

SNRS = [24, 18, 12, 6, 0, -6]
QUICK = "--quick" in sys.argv
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

download_noise()
noises = {k: load_noise(k) for k in NOISE_TYPES}
model, features, normalized = load_model()
available = {p.stem for p in DATA_DIR.glob("*.hea")}
records = [r for r in DS2 if r in available][: 5 if QUICK else None]


def run(rec, raw):
    """Full pipeline on one signal. Returns detection scores and (true, predicted) labels."""
    ecg = bandpass(raw, rec.fs)
    detected = pan_tompkins(ecg, rec.fs)
    reference = beat_annotations(rec.ann_samples, rec.ann_symbols)
    m = match_beats(detected, reference, rec.fs)

    is_beat = np.array([s in BEAT_SYMBOLS for s in rec.ann_symbols])
    symbols = label_detections(detected, rec.ann_samples[is_beat],
                               rec.ann_symbols[is_beat], rec.fs)
    feats = extract_features(ecg, rec.fs, detected)
    feats["record"] = rec.record_id
    feats["aami"] = [AAMI.get(s) if s is not None else None for s in symbols]
    if normalized:
        feats = normalize_per_record(feats, features)
    feats = feats[feats.aami.isin(CLASSES)].dropna(subset=features)
    pred, _ = predict(model, features, feats)
    return m, feats.aami.to_numpy(), pred


rows = []
for rid in records:
    rec = load_record(rid)
    conditions = [("clean", np.inf)] + [(k, s) for k in NOISE_TYPES for s in SNRS]
    for kind, snr in conditions:
        raw = rec.signal if kind == "clean" else add_noise(rec.signal, noises[kind], snr, rec.fs)
        m, y, pred = run(rec, raw)
        rows.append({"record": rid, "noise": kind, "snr_db": snr,
                     "tp": m.tp, "fp": m.fp, "fn": m.fn,
                     "y": list(y), "pred": list(pred)})
    print(f"  {rid} done")

# ------------------------------------------------------- combine all patients
res = pd.DataFrame(rows)
summary = []
for (kind, snr), g in res.groupby(["noise", "snr_db"]):
    tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
    y = np.concatenate(g.y.to_numpy())
    p = np.concatenate(g.pred.to_numpy())
    f1 = f1_score(y, p, labels=CLASSES, average=None, zero_division=0)
    summary.append({"noise": kind, "snr_db": snr,
                    "detection_Se_%": 100 * tp / (tp + fn),
                    "detection_PPV_%": 100 * tp / (tp + fp),
                    **{f"F1_{c}": v for c, v in zip(CLASSES, f1)}})
summary = pd.DataFrame(summary).round(3)
summary.to_csv("results/noise_results.csv", index=False)

clean = summary[summary.noise == "clean"].iloc[0]
print(f"\nClean: detection Se {clean['detection_Se_%']:.1f}%, "
      f"F1 N {clean.F1_N:.2f} / S {clean.F1_S:.2f} / V {clean.F1_V:.2f}\n")
for kind in NOISE_TYPES:
    print(f"{NOISE_TYPES[kind]}:")
    print(summary[summary.noise == kind].drop(columns="noise")
          .sort_values("snr_db", ascending=False).to_string(index=False))
    print()
print("Saved results/noise_results.csv")

# ------------------------------------------------------- figure 1: curves
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
lines = [("detection_Se_%", "Beats found (%)", "black", 100),
         ("detection_PPV_%", "Detections that are real (%)", "gray", 100),
         ("F1_N", "N F1 (x100)", "tab:blue", 1),
         ("F1_V", "V F1 (x100)", "tab:red", 1),
         ("F1_S", "S F1 (x100)", "tab:orange", 1)]
for k, kind in enumerate(NOISE_TYPES):
    d = summary[summary.noise == kind].sort_values("snr_db")
    for col, label, color, div in lines:
        values = d[col] * (100 if div == 1 else 1)
        ax[k].plot(d.snr_db, values, "o-", color=color, label=label)
        ax[k].axhline(clean[col] * (100 if div == 1 else 1), color=color, ls=":", lw=1)
    ax[k].set_title(NOISE_TYPES[kind])
    ax[k].set_xlabel("SNR (dB)   ← more noise")
    ax[k].invert_xaxis()
    ax[k].grid(alpha=0.3)
ax[0].set_ylabel("Score (dotted = clean signal)")
ax[0].legend(loc="lower left", fontsize=9)
fig.suptitle(f"Performance vs noise level ({len(records)} test patients)")
fig.tight_layout()
fig.savefig("figures/noise_curves.png", dpi=150)

# ------------------------------------------------------- figure 2: examples
rec = load_record(records[0])
a, b = 60 * rec.fs, 65 * rec.fs
t = np.arange(b - a) / rec.fs
fig, ax = plt.subplots(3, 3, figsize=(15, 7), sharex=True)
for i, kind in enumerate(NOISE_TYPES):
    for j, snr in enumerate([24, 6, -6]):
        noisy = add_noise(rec.signal, noises[kind], snr, rec.fs)
        ax[i, j].plot(t, noisy[a:b], lw=0.7, color="tab:gray")
        ax[i, j].plot(t, rec.signal[a:b], lw=0.7, color="tab:blue")
        ax[i, j].set_title(f"{NOISE_TYPES[kind]}, {snr} dB", fontsize=10)
        ax[i, j].grid(alpha=0.3)
for j in range(3):
    ax[2, j].set_xlabel("Time (s)")
fig.suptitle(f"Record {rec.record_id}: clean (blue) and with noise (gray)")
fig.tight_layout()
fig.savefig("figures/noise_examples.png", dpi=150)
print("Saved figures/noise_curves.png and figures/noise_examples.png")
plt.show()
