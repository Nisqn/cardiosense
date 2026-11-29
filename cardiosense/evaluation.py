"""Comparing detected beats with the cardiologists' annotations.

A detection counts as correct if it lies within 150 ms of an annotated beat
(the tolerance used by the ANSI/AAMI EC57 standard for beat detectors).

    TP  true positive   annotated beat that was detected
    FN  false negative  annotated beat that was missed
    FP  false positive  detection where there is no beat

    Sensitivity (Se) = TP / (TP + FN)   "of all real beats, how many did we find?"
    Positive predictivity (+P) = TP / (TP + FP)   "of all detections, how many are real?"
"""
from dataclasses import dataclass

import numpy as np

# Annotation symbols that are real heartbeats. Everything else in MIT-BIH
# ("+" rhythm change, "~" noise, "|" artifact, "x" blocked P wave, ...) is not a beat.
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")

TOLERANCE_S = 0.15


def beat_annotations(samples: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """Keep only the annotations that are heartbeats."""
    keep = np.array([s in BEAT_SYMBOLS for s in symbols], dtype=bool)
    return samples[keep]


@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    tp_idx: np.ndarray   # sample positions of each category, for plotting
    fp_idx: np.ndarray
    fn_idx: np.ndarray

    @property
    def sensitivity(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def ppv(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")


def match_beats(detected: np.ndarray, reference: np.ndarray, fs: float,
                tolerance_s: float = TOLERANCE_S) -> MatchResult:
    """Pair each reference beat with the nearest unused detection within tolerance."""
    detected = np.sort(detected)
    tol = tolerance_s * fs
    used = np.zeros(len(detected), dtype=bool)
    tp_idx, fn_idx = [], []

    for r in np.sort(reference):
        i = np.searchsorted(detected, r)           # where r would be inserted
        best, best_dist = None, tol + 1
        for j in (i - 1, i):                       # nearest detections left and right
            if 0 <= j < len(detected) and not used[j]:
                d = abs(detected[j] - r)
                if d <= tol and d < best_dist:
                    best, best_dist = j, d
        if best is None:
            fn_idx.append(r)
        else:
            used[best] = True
            tp_idx.append(detected[best])

    fp_idx = detected[~used]
    return MatchResult(len(tp_idx), len(fp_idx), len(fn_idx),
                       np.array(tp_idx, dtype=int), fp_idx, np.array(fn_idx, dtype=int))
