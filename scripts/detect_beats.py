"""CardioSense - Step 3: detect heartbeats in every record and score the detector.

Run from the repo root:
    python -m scripts.detect_beats            (all records, plot record 208)
    python -m scripts.detect_beats 105        (all records, plot record 105)

Output:
    terminal                       Se and +P for each record and in total
    results/detection.csv          the same table, to open in Excel
    figures/detection_<rec>.png    the 10 s of that record with the most errors
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cardiosense.data import DATA_DIR, load_record
from cardiosense.detection import pan_tompkins
from cardiosense.evaluation import beat_annotations, match_beats
from cardiosense.filters import bandpass

PLOT_RECORD = sys.argv[1] if len(sys.argv) > 1 else "208"
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

records = sorted(p.stem for p in DATA_DIR.glob("*.hea"))
rows = []
total_tp = total_fp = total_fn = 0
plot_data = None

print(f"{'record':>6} {'beats':>6} {'TP':>6} {'FP':>5} {'FN':>5} {'Se %':>7} {'+P %':>7}")
for rid in records:
    rec = load_record(rid)
    ecg = bandpass(rec.signal, rec.fs)                       # step 2: clean
    detected = pan_tompkins(ecg, rec.fs)                     # step 3: detect
    reference = beat_annotations(rec.ann_samples, rec.ann_symbols)
    m = match_beats(detected, reference, rec.fs)             # compare with cardiologists

    total_tp, total_fp, total_fn = total_tp + m.tp, total_fp + m.fp, total_fn + m.fn
    rows.append((rid, len(reference), m.tp, m.fp, m.fn,
                 100 * m.sensitivity, 100 * m.ppv))
    print(f"{rid:>6} {len(reference):6d} {m.tp:6d} {m.fp:5d} {m.fn:5d} "
          f"{100 * m.sensitivity:7.2f} {100 * m.ppv:7.2f}")
    if rid == PLOT_RECORD:
        plot_data = (rec, ecg, m)

se = 100 * total_tp / (total_tp + total_fn)
ppv = 100 * total_tp / (total_tp + total_fp)
print(f"\nTOTAL  {total_tp + total_fn} beats   TP {total_tp}   FP {total_fp}   "
      f"FN {total_fn}   Se {se:.2f}%   +P {ppv:.2f}%")

with open("results/detection.csv", "w") as f:
    f.write("record,beats,TP,FP,FN,Se,PPV\n")
    for r in rows:
        f.write(",".join(str(v) if not isinstance(v, float) else f"{v:.2f}" for v in r) + "\n")
print("Saved results/detection.csv")

# ---------------------------------------------------- plot the worst 10 seconds
if plot_data is None:
    sys.exit(f"Record {PLOT_RECORD} not found in {DATA_DIR}")
rec, ecg, m = plot_data
fs, win = rec.fs, 10 * rec.fs

# find the 10-second window that contains the most errors (FP + FN)
errors = np.sort(np.concatenate([m.fp_idx, m.fn_idx]))
if len(errors):
    counts = [np.sum((errors >= e) & (errors < e + win)) for e in errors]
    a = max(int(errors[int(np.argmax(counts))]) - fs, 0)
else:
    a = 0
b = min(a + win, len(ecg))

def in_win(idx):
    return idx[(idx >= a) & (idx < b)]

plt.figure(figsize=(15, 4.5))
plt.plot(np.arange(a, b) / fs, ecg[a:b], lw=0.8, color="tab:blue")
plt.plot(in_win(m.tp_idx) / fs, ecg[in_win(m.tp_idx)], "o", color="green",
         ms=6, label="correct (TP)")
plt.plot(in_win(m.fp_idx) / fs, ecg[in_win(m.fp_idx)], "x", color="orange",
         ms=10, mew=2.5, label="false detection (FP)")
plt.plot(in_win(m.fn_idx) / fs, ecg[in_win(m.fn_idx)], "o", mfc="none",
         color="red", ms=12, mew=2, label="missed beat (FN)")
sym = dict(zip(rec.ann_samples, rec.ann_symbols))
for s in rec.ann_samples[(rec.ann_samples >= a) & (rec.ann_samples < b)]:
    plt.annotate(sym[s], (s / fs, ecg[a:b].max()), ha="center", color="gray")
plt.title(f"Record {rec.record_id}: 10 s with the most detection errors "
          f"(Se {100 * m.sensitivity:.2f}%, +P {100 * m.ppv:.2f}%)")
plt.xlabel("Time (s)")
plt.ylabel("mV")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"figures/detection_{rec.record_id}.png", dpi=150)
print(f"Saved figures/detection_{rec.record_id}.png")
plt.show()
