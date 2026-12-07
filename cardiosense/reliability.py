"""The "I'm not sure" option: decide, beat by beat, whether to trust the answer.

Three checks, all must pass:

1. Signal quality: is the signal around this beat clean enough?
   quality_db = 20 log10( QRS size / noise level around the beat )
   QRS size  = peak-to-peak of the signal within 60 ms of the R peak
   noise     = spread of the signal in the 2 s around the beat, leaving out
               every QRS in that stretch (a robust std, based on the median)
   A clean beat has a big QRS and a quiet signal around it -> high quality_db.
   Noise makes the surroundings busy -> low quality_db. A fake "beat" that is
   really a noise bump also scores low, because it is surrounded by more bumps.

2. Rhythm: does the beat fit between its neighbours? A real beat sits between
   two beat-to-beat intervals, so  previous RR + next RR  is about 2 typical RRs
   (even for an early beat: short before, long after). A fake beat in the
   middle of an interval splits ONE interval, so the sum is about 1 typical RR.
   Beats whose sum is below 1.25 typical RRs are not trusted.

3. Model confidence: is the model sure? (its highest class probability)

The quality limit is set from the CLEAN training patients (DS1): a beat that
looks noisier than 98% of clean training beats is not trusted. The confidence
limit is fixed in advance. Neither looks at the test patients.
"""
import json
from pathlib import Path

import numpy as np

THRESHOLDS_PATH = Path("models/reliability.json")
WINDOW_S = 1.0
QRS_HALF_S = 0.06
MASK_HALF_S = 0.10
MIN_CONFIDENCE = 0.6
MIN_RR_SPAN = 1.25
CLEAN_PERCENTILE = 2


def beat_quality(ecg: np.ndarray, fs: float, r_peaks: np.ndarray) -> np.ndarray:
    """quality_db for every beat. `ecg` must already be band-pass filtered."""
    r = np.sort(np.asarray(r_peaks))
    w, q, m = int(WINDOW_S * fs), int(QRS_HALF_S * fs), int(MASK_HALF_S * fs)
    out = np.full(len(r), np.nan)
    for i, p in enumerate(r):
        lo, hi = max(p - w, 0), min(p + w, len(ecg))
        seg = ecg[lo:hi]
        keep = np.ones(len(seg), dtype=bool)
        for other in r[np.searchsorted(r, lo - m): np.searchsorted(r, hi + m)]:
            keep[max(other - m - lo, 0): max(other + m - lo, 0)] = False
        rest = seg[keep]
        if len(rest) < fs // 4:
            continue
        noise = 1.4826 * np.median(np.abs(rest - np.median(rest)))
        qrs = ecg[max(p - q, 0): p + q + 1]
        out[i] = 20 * np.log10(np.ptp(qrs) / (noise + 1e-6))
    return out


def save_thresholds(min_quality_db: float, path: Path = THRESHOLDS_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"min_quality_db": min_quality_db,
                                "min_confidence": MIN_CONFIDENCE}, indent=2))


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict:
    return json.loads(path.read_text())


def rr_span(pre_rr: np.ndarray, post_rr: np.ndarray) -> np.ndarray:
    """(previous RR + next RR) / the typical RR. The typical RR is the 75th
    percentile, not the median, so that many short fake intervals cannot pull it down."""
    return (pre_rr + post_rr) / np.nanpercentile(pre_rr, 75)


def is_reliable(quality_db: np.ndarray, span: np.ndarray, confidence: np.ndarray,
                thresholds: dict) -> np.ndarray:
    return (np.nan_to_num(quality_db, nan=-np.inf) >= thresholds["min_quality_db"]) & \
           (np.nan_to_num(span, nan=0) >= MIN_RR_SPAN) & \
           (confidence >= thresholds["min_confidence"])
