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


def _pair(detected: np.ndarray, reference: np.ndarray, tol: float) -> list[tuple[int, int]]:
    """Greedy pairing: (index in detected, index in reference) for each match.
    `detected` must be sorted."""
    used = np.zeros(len(detected), dtype=bool)
    pairs = []
    for k in np.argsort(reference):
        r = reference[k]
        i = np.searchsorted(detected, r)
        best, best_dist = None, tol + 1
        for j in (i - 1, i):
            if 0 <= j < len(detected) and not used[j]:
                d = abs(detected[j] - r)
                if d <= tol and d < best_dist:
                    best, best_dist = j, d
        if best is not None:
            used[best] = True
            pairs.append((best, k))
    return pairs


def match_beats(detected: np.ndarray, reference: np.ndarray, fs: float,
                tolerance_s: float = TOLERANCE_S) -> MatchResult:
    """Pair each reference beat with the nearest unused detection within tolerance."""
    detected, reference = np.sort(detected), np.asarray(reference)
    pairs = _pair(detected, reference, tolerance_s * fs)
    det_used = np.zeros(len(detected), dtype=bool)
    ref_used = np.zeros(len(reference), dtype=bool)
    for j, k in pairs:
        det_used[j], ref_used[k] = True, True
    return MatchResult(len(pairs), int((~det_used).sum()), int((~ref_used).sum()),
                       np.sort(detected[det_used]).astype(int), detected[~det_used],
                       np.sort(reference[~ref_used]).astype(int))


def label_detections(detected: np.ndarray, reference: np.ndarray, labels: np.ndarray,
                     fs: float, tolerance_s: float = TOLERANCE_S) -> np.ndarray:
    """Give each detected beat the label of the reference beat it matches,
    or None if it matches no reference beat (a false detection)."""
    detected = np.asarray(detected)
    order = np.argsort(detected)
    out = np.full(len(detected), None, dtype=object)
    for j, k in _pair(detected[order], np.asarray(reference), tolerance_s * fs):
        out[order[j]] = labels[k]
    return out
