"""CardioSense - Step 7: the "I'm not sure" option.

1. Sets the quality limit from the clean training patients (DS1) and saves it
   to models/reliability.json.
2. Runs the full pipeline on the test patients (DS2) with muscle and electrode
   noise, and compares two versions:
     without: the program answers every beat
     with:    the program says "not sure" when quality or confidence is too low
   A wrong answer is a beat given the wrong class, or a fake beat (noise taken
   for a heartbeat) that gets any answer at all.

Run from the repo root (after scripts.train_model):
    python -m scripts.reliability_experiment            (~5 min)
    python -m scripts.reliability_experiment --quick    (5 patients, ~1 min)

Output:
    models/reliability.json            the two limits
    results/reliability_results.csv    every noise level, to open in Excel
    figures/reliability_curves.png     wrong answers with and without the option
    figures/reliability_example.png    one noisy stretch: trusted vs "not sure"
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cardiosense.beats import AAMI, DS1, DS2
from cardiosense.data import DATA_DIR, load_record
from cardiosense.evaluation import BEAT_SYMBOLS, label_detections
from cardiosense.filters import bandpass
from cardiosense.model import CLASSES, load_model
from cardiosense.noise import NOISE_TYPES, add_noise, download_noise, load_noise
from cardiosense.pipeline import analyze
from cardiosense.reliability import (CLEAN_PERCENTILE, beat_quality, load_thresholds,
                                     save_thresholds)

SNRS = [24, 12, 6, 3, 0, -3, -6]
KINDS = ["ma", "em"]
QUICK = "--quick" in sys.argv
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
available = {p.stem for p in DATA_DIR.glob("*.hea")}

# ---------------------------------------------- 1. quality limit from clean DS1
qualities = []
for rid in [r for r in DS1 if r in available]:
    rec = load_record(rid)
    is_beat = np.array([s in BEAT_SYMBOLS for s in rec.ann_symbols])
    qualities.append(beat_quality(bandpass(rec.signal, rec.fs), rec.fs, rec.ann_samples[is_beat]))
min_q = float(np.nanpercentile(np.concatenate(qualities), CLEAN_PERCENTILE))
save_thresholds(round(min_q, 2))
thresholds = load_thresholds()
print(f"Quality limit from clean training patients: {min_q:.1f} dB "
      f"(only {CLEAN_PERCENTILE}% of clean beats are below it)")
print(f"Confidence limit: {thresholds['min_confidence']:.0%}\n")

# ---------------------------------------------- 2. noisy test patients
download_noise()
noises = {k: load_noise(k) for k in KINDS}
model, features, normalized = load_model()
records = [r for r in DS2 if r in available][: 5 if QUICK else None]


def labelled_beats(rec, raw):
    _, beats = analyze(raw, rec.fs, model, features, normalized, thresholds, rec.record_id)
    is_beat = np.array([s in BEAT_SYMBOLS for s in rec.ann_symbols])
    sym = label_detections(beats["sample"].to_numpy(), rec.ann_samples[is_beat],
                           rec.ann_symbols[is_beat], rec.fs)
    beats["truth"] = ["fake" if s is None else AAMI.get(s) for s in sym]
    return beats[beats.truth.isin(CLASSES + ["fake"]) & beats.pred.notna()]


rows = []
for rid in records:
    rec = load_record(rid)
    for kind, snr in [("clean", np.inf)] + [(k, s) for k in KINDS for s in SNRS]:
        raw = rec.signal if kind == "clean" else add_noise(rec.signal, noises[kind], snr, rec.fs)
        b = labelled_beats(rec, raw)
        wrong = (b.truth == "fake") | (b.pred != b.truth)
        rows.append({"noise": kind, "snr_db": snr, "beats": len(b),
                     "wrong": wrong.sum(), "answered": b.reliable.sum(),
                     "wrong_answered": (wrong & b.reliable).sum(),
                     "fake": (b.truth == "fake").sum(),
                     "fake_caught": ((b.truth == "fake") & ~b.reliable).sum()})
    print(f"  {rid} done")

res = pd.DataFrame(rows).groupby(["noise", "snr_db"], sort=False).sum().reset_index()
summary = pd.DataFrame({
    "noise": res.noise, "snr_db": res.snr_db,
    "wrong_without_%": 100 * res.wrong / res.beats,
    "wrong_with_%": 100 * res.wrong_answered / res.answered.clip(lower=1),
    "answered_%": 100 * res.answered / res.beats,
    "fake_beats_caught_%": 100 * res.fake_caught / res.fake.replace(0, np.nan),
}).round(2)
summary.to_csv("results/reliability_results.csv", index=False)
print("\n" + summary.to_string(index=False))
print("\nSaved models/reliability.json and results/reliability_results.csv")

# ---------------------------------------------- figure 1: curves
clean = summary[summary.noise == "clean"].iloc[0]
fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for k, kind in enumerate(KINDS):
    d = summary[summary.noise == kind]
    ax[0, k].plot(d.snr_db, d["wrong_without_%"], "o--", color="tab:red", label="Answers every beat")
    ax[0, k].plot(d.snr_db, d["wrong_with_%"], "o-", color="tab:green", label='With "not sure" option')
    ax[0, k].set_title(NOISE_TYPES[kind])
    ax[0, k].set_ylabel("Wrong answers (%)")
    ax[1, k].plot(d.snr_db, d["answered_%"], "o-", color="tab:blue")
    ax[1, k].axhline(clean["answered_%"], color="tab:blue", ls=":", lw=1)
    ax[1, k].set_ylabel('Beats answered (%)\n(rest = "not sure")')
    ax[1, k].set_xlabel("SNR (dB)   ← more noise")
    ax[1, k].set_ylim(0, 105)
    for a in ax[:, k]:
        a.grid(alpha=0.3)
    ax[1, k].invert_xaxis()
ax[0, 0].legend()
fig.suptitle(f'The "not sure" option on {len(records)} test patients (dotted = clean signal)')
fig.tight_layout()
fig.savefig("figures/reliability_curves.png", dpi=150)

# ---------------------------------------------- figure 2: one example
rec = load_record(records[0])
raw = add_noise(rec.signal, noises["em"], 0, rec.fs)
ecg, beats = analyze(raw, rec.fs, model, features, normalized, thresholds, rec.record_id)
a, b = 60 * rec.fs, 72 * rec.fs
show = beats[(beats["sample"] >= a) & (beats["sample"] < b)]
plt.figure(figsize=(15, 4))
plt.plot(np.arange(a, b) / rec.fs, ecg[a:b], color="tab:gray", lw=0.8)
for _, beat in show.iterrows():
    s = int(beat["sample"])
    if beat.reliable:
        plt.annotate(beat.pred, (s / rec.fs, ecg[s]), xytext=(0, 6), textcoords="offset points",
                     ha="center", color="green", weight="bold")
    else:
        plt.annotate("?", (s / rec.fs, ecg[s]), xytext=(0, 6), textcoords="offset points",
                     ha="center", color="orange", weight="bold")
true_beats = rec.ann_samples[(rec.ann_samples >= a) & (rec.ann_samples < b)]
plt.plot(true_beats / rec.fs, np.full(len(true_beats), ecg[a:b].min()), "k^", ms=6,
         label="real beats (cardiologists)")
plt.title(f"Record {rec.record_id} with electrode noise at 0 dB: "
          f"green = answered, orange ? = not sure")
plt.xlabel("Time (s)")
plt.ylabel("mV")
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/reliability_example.png", dpi=150)
print("Saved figures/reliability_curves.png and figures/reliability_example.png")
plt.show()
