"""Adding real recorded noise to clean ECGs.

The MIT-BIH Noise Stress Test Database (NSTDB) contains 30-minute recordings of
pure noise, made with electrodes placed where no heart signal reaches them:

    bw  baseline wander   slow drift, mostly from breathing
    ma  muscle artifact   fast, fuzzy noise from muscle activity
    em  electrode motion  jumps and bumps when an electrode moves; the hardest,
                          because it looks like heartbeats

add_noise() mixes a noise recording into a clean ECG at a chosen signal-to-noise
ratio (SNR) in dB:

    SNR = 10 log10( signal power / noise power )

    24 dB  noise power is 1/250 of the ECG's   (barely visible)
     0 dB  noise as strong as the ECG
    -6 dB  noise power 4x the ECG's            (very hard)

Signal power is measured on the band-passed clean ECG, so that drift already in
the recording does not count as "signal".
"""
from pathlib import Path

import numpy as np
import wfdb

from cardiosense.filters import bandpass

NOISE_DIR = Path(__file__).resolve().parent.parent / "data" / "nstdb"
NOISE_TYPES = {"bw": "Baseline wander", "ma": "Muscle artifact", "em": "Electrode motion"}


def download_noise() -> None:
    if all((NOISE_DIR / f"{k}.hea").exists() for k in NOISE_TYPES):
        return
    print("Downloading the noise recordings (NSTDB)...")
    wfdb.dl_database("nstdb", str(NOISE_DIR), records=list(NOISE_TYPES), annotators=None)


def load_noise(kind: str) -> np.ndarray:
    return wfdb.rdrecord(str(NOISE_DIR / kind)).p_signal[:, 0]


def add_noise(ecg: np.ndarray, noise: np.ndarray, snr_db: float, fs: float,
              seed: int = 0) -> np.ndarray:
    """Return ecg + noise scaled to the given SNR. The noise starts at a random
    point and wraps around if it is shorter than the ECG."""
    rng = np.random.default_rng(seed)
    start = rng.integers(len(noise))
    idx = (start + np.arange(len(ecg))) % len(noise)
    n = noise[idx] - noise[idx].mean()

    p_signal = np.var(bandpass(ecg, fs))
    p_noise = np.var(n)
    scale = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    return ecg + scale * n
