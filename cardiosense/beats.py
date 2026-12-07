"""Turning each heartbeat into a row of numbers (features) with its label.

For every annotated beat we measure two kinds of features:

  RHYTHM (timing)  -> how early or late the beat came. Finds S beats,
                      which look normal but arrive too early.
  MORPHOLOGY (shape) -> how wide and how big the QRS and T wave are,
                      plus a few samples of the waveform. Finds V beats,
                      which have a wide, odd-looking QRS.

All shape values are measured relative to the beat's own baseline (the flat
stretch before the QRS), so slow drift of the signal does not affect them.
"""
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- labels
# MIT-BIH symbol -> AAMI class (ANSI/AAMI EC57). These 5 classes are what
# papers report results on.
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # normal-like
    "A": "S", "a": "S", "J": "S", "S": "S",             # supraventricular ectopic
    "V": "V", "E": "V",                                 # ventricular ectopic
    "F": "F",                                           # fusion
    "/": "Q", "f": "Q", "Q": "Q",                       # paced / unclassifiable
}

# ---------------------------------------------------------------- patient split
# de Chazal et al. (2004): train on DS1, test on DS2. No patient is in both,
# so the test measures how well the model works on people it has never seen.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]
# Records with a pacemaker are left out, as the AAMI standard recommends.
PACED = ["102", "104", "107", "217"]

# ---------------------------------------------------------------- windows (s)
BEFORE_S, AFTER_S = 0.25, 0.45          # the part of the signal one beat covers
BASELINE_S = (-0.25, -0.10)             # flat stretch before the QRS (PR segment)
QRS_S = (-0.15, 0.15)                   # where the QRS can be
T_S = (0.15, 0.45)                      # where the T wave can be
QRS_SAMPLE_OFFSETS_S = np.round(np.arange(-0.08, 0.081, 0.02), 3)   # 9 points
T_SAMPLE_OFFSETS_S = np.round(np.arange(0.15, 0.451, 0.05), 3)      # 7 points
LOCAL_BEATS = 10                        # beats used for the local average RR


def qrs_width(dev: np.ndarray, fs: float, fraction: float = 0.25) -> float:
    """Width in seconds of the part of the QRS window where the signal is
    more than `fraction` of its largest deflection away from the baseline.

    This is a simple width measure, not the clinical QRS duration (which runs
    from QRS onset to offset and is about 80-100 ms for a normal beat). It reads
    smaller, but it grows in the same way for wide beats, which is what matters.
    """
    above = np.flatnonzero(np.abs(dev) > fraction * np.max(np.abs(dev)))
    return (above[-1] - above[0] + 1) / fs if len(above) else 0.0


def extract_features(ecg: np.ndarray, fs: float, r_peaks: np.ndarray) -> pd.DataFrame:
    """One row of features per beat. `ecg` must already be band-pass filtered.

    The first and last beat (no RR on one side) and beats too close to the
    edge of the recording get NaN and should be dropped by the caller.
    """
    r = np.asarray(r_peaks)
    n = len(r)
    s = lambda sec: int(round(sec * fs))         # seconds -> samples

    rr = np.diff(r) / fs                          # rr[i] = time from beat i to beat i+1
    pre_rr = np.full(n, np.nan)
    post_rr = np.full(n, np.nan)
    pre_rr[1:] = rr
    post_rr[:-1] = rr
    # local rhythm: average of the last LOCAL_BEATS intervals up to this beat
    local_rr = pd.Series(pre_rr).rolling(LOCAL_BEATS, min_periods=1).mean().to_numpy()
    record_rr = np.median(rr)                     # this patient's typical RR

    rows = []
    for i, p in enumerate(r):
        row = {
            "pre_rr": pre_rr[i],
            "post_rr": post_rr[i],
            "local_rr": local_rr[i],
            "pre_rr_vs_local": pre_rr[i] / local_rr[i],    # < 1 means early
            "pre_rr_vs_record": pre_rr[i] / record_rr,
            "post_vs_pre_rr": post_rr[i] / pre_rr[i],      # > 1 means pause after
        }
        if p - s(BEFORE_S) < 0 or p + s(AFTER_S) >= len(ecg):
            rows.append(row)                               # too close to the edge
            continue

        baseline = np.median(ecg[p + s(BASELINE_S[0]): p + s(BASELINE_S[1])])
        qrs = ecg[p + s(QRS_S[0]): p + s(QRS_S[1]) + 1] - baseline
        t = ecg[p + s(T_S[0]): p + s(T_S[1]) + 1] - baseline

        row.update({
            "r_amp": ecg[p] - baseline,                    # height of the R peak
            "qrs_max": qrs.max(),                          # biggest upward deflection
            "qrs_min": qrs.min(),                          # deepest downward (Q/S)
            "qrs_width": qrs_width(qrs, fs),               # wide -> suspicious
            "qrs_area": np.sum(np.abs(qrs)) / fs,          # size of the whole QRS
            "t_amp": t[np.argmax(np.abs(t))],              # T-wave height, with sign
        })
        for off in QRS_SAMPLE_OFFSETS_S:                   # a coarse copy of the shape
            row[f"qrs_{int(off * 1000):+d}ms"] = ecg[p + s(off)] - baseline
        for off in T_SAMPLE_OFFSETS_S:
            row[f"t_{int(off * 1000):+d}ms"] = ecg[p + s(off)] - baseline
        rows.append(row)

    return pd.DataFrame(rows)
