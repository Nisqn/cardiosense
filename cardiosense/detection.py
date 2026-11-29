"""R-peak detection with the Pan-Tompkins algorithm (Pan & Tompkins, 1985).

Idea: turn the ECG into a signal that is large only during QRS complexes,
then find the peaks of that signal with a threshold that adapts over time.

    ECG (already 0.5-40 Hz filtered)
      1. band-pass 5-15 Hz      keep the frequencies where QRS energy is
      2. derivative             QRS = steepest slopes in the ECG
      3. square                 everything positive, big slopes become much bigger
      4. moving average 150 ms  one smooth bump per QRS ("integrated" signal)
      5. adaptive thresholds    decide which bumps are beats and which are noise
      6. back to the ECG        locate the exact R peak inside each detected QRS
"""
import numpy as np
from scipy import signal as sps

REFRACTORY_S = 0.20     # the heart cannot beat twice within 200 ms
T_WAVE_WINDOW_S = 0.36  # a bump within 360 ms of a beat may be a T wave
MWI_WINDOW_S = 0.15     # moving-average window, about one QRS width
SEARCH_BEFORE_S = 0.15  # look from 150 ms before ...
SEARCH_AFTER_S = 0.075  # ... to 75 ms after each detection for the R peak


def qrs_enhance(ecg: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Steps 1-4. Returns (derivative, integrated signal)."""
    sos = sps.butter(2, [5, 15], btype="bandpass", fs=fs, output="sos")
    x = sps.sosfiltfilt(sos, ecg)                       # 1. QRS band
    deriv = np.gradient(x)                              # 2. slope
    squared = deriv ** 2                                # 3. square
    w = int(MWI_WINDOW_S * fs)
    mwi = np.convolve(squared, np.ones(w) / w, mode="same")  # 4. moving average
    return deriv, mwi


def pan_tompkins(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Return the sample index of every detected R peak."""
    deriv, mwi = qrs_enhance(ecg, fs)
    refractory = int(REFRACTORY_S * fs)
    t_window = int(T_WAVE_WINDOW_S * fs)
    w = int(MWI_WINDOW_S * fs)

    # Candidate bumps: every local maximum at least 200 ms apart
    candidates, _ = sps.find_peaks(mwi, distance=refractory)

    # Learning phase: first 2 s give a starting guess of signal and noise level
    start = mwi[: int(2 * fs)]
    spk = 0.25 * start.max()        # running estimate of a QRS bump's height
    npk = 0.5 * start.mean()        # running estimate of a noise bump's height

    def threshold():
        return npk + 0.25 * (spk - npk)

    def max_slope(p):
        return np.max(np.abs(deriv[max(p - w, 0): p + 1]))

    beats: list[int] = []
    rr: list[int] = []              # recent beat-to-beat intervals (samples)

    for p in candidates:
        height = mwi[p]
        if height <= threshold():
            npk = 0.125 * height + 0.875 * npk          # it's noise: update noise level
            continue

        # T-wave check: close to the previous beat and much less steep -> T wave
        if beats and p - beats[-1] < t_window and max_slope(p) < 0.5 * max_slope(beats[-1]):
            npk = 0.125 * height + 0.875 * npk
            continue

        # Search-back: if the gap since the last beat is unusually long,
        # a beat was probably missed. Look again with half the threshold.
        if beats and len(rr) >= 2:
            rr_avg = np.mean(rr[-8:])
            if p - beats[-1] > 1.66 * rr_avg:
                lo, hi = beats[-1] + refractory, p - refractory
                missed = candidates[(candidates > lo) & (candidates < hi)]
                missed = missed[mwi[missed] > 0.5 * threshold()]
                if len(missed):
                    m = missed[np.argmax(mwi[missed])]
                    rr.append(m - beats[-1])
                    beats.append(int(m))
                    spk = 0.25 * mwi[m] + 0.75 * spk

        if beats:
            rr.append(p - beats[-1])
        beats.append(int(p))
        spk = 0.125 * height + 0.875 * spk                # it's a beat: update signal level

    # Step 6: exact R peak = largest deflection of the ECG near each detection.
    # Measured from the local median so that negative (e.g. V) beats also work.
    # The window reaches further back because wide beats (e.g. V) put their
    # integrated-signal bump slightly after the R peak.
    before, after = int(SEARCH_BEFORE_S * fs), int(SEARCH_AFTER_S * fs)
    r_peaks = []
    for p in beats:
        lo, hi = max(p - before, 0), min(p + after + 1, len(ecg))
        seg = ecg[lo:hi]
        r_peaks.append(lo + int(np.argmax(np.abs(seg - np.median(seg)))))
    return np.unique(np.array(r_peaks, dtype=int))
