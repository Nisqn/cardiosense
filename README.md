# CardioSense

**Heartbeat analysis that knows when not to trust itself.**

CardioSense reads an ECG recording beat by beat, labels each heartbeat as normal or as one of two
abnormal types, explains every answer in plain words, and says **"not sure"** when the signal is too
noisy to trust, instead of guessing.

**Live demo:** https://cardiosense-mhhbakukskvarvlxotscqh.streamlit.app/

![CardioSense dashboard](docs/dashboard.png)

> Research and education prototype built for GenHacks 2026. Not a medical device.

---

## The problem

Automatic ECG analysis works well on clean recordings. Real recordings are not clean: people breathe,
move and tense their muscles, and electrodes slip. A typical classifier keeps answering anyway, so its
mistakes rise sharply with noise and nobody is warned. Worse, noise bumps can look like extra
heartbeats.

On our test patients, with strong electrode-motion noise, a classifier that answers every beat gets
**43% of its answers wrong**. CardioSense notices the bad signal and declines to answer, keeping
mistakes at **14%** and rejecting **96% of the false heartbeats** that the noise creates.

## What it does

| | Beat type | How you can tell |
|---|---|---|
| **N** | Normal | on time, usual shape |
| **S** | Early beat from the upper heart (supraventricular ectopic) | normal shape, but too early |
| **V** | Early beat from the lower heart (ventricular ectopic) | wide, odd shape, early, followed by a pause |

For every beat, CardioSense:

1. **Cleans the signal:** zero-phase Butterworth band-pass filter, 0.5 to 40 Hz.
2. **Finds the beat:** Pan-Tompkins QRS detector with adaptive thresholds, T-wave rejection and search-back.
3. **Measures it:** 28 features about timing (RR intervals and their ratios) and shape (QRS width,
   area, amplitudes, waveform samples). Shape features are taken relative to the patient's own median
   beat, so the model sees "different from this patient's usual beat" rather than absolute values.
4. **Classifies it:** LightGBM, class-weighted for the heavy imbalance (90% of beats are normal).
5. **Checks whether to trust the answer.** All three must pass, otherwise the beat is marked "not sure":
   - *Signal quality:* QRS size against the noise level in the surrounding 2 s. The limit is set
     from clean training patients only (the 2nd percentile).
   - *Rhythm fit:* a real beat sits between two RR intervals, so their sum is about two typical
     intervals; a false beat from noise splits one interval in two.
   - *Model confidence:* at least 60%.
6. **Explains it:** SHAP values turned into sentences, e.g. "QRS 42 ms wider than usual" or
   "came early: 50% of the usual gap after the previous beat".

## Results

All results use the standard **inter-patient split** (de Chazal et al., 2004): the model is trained on
22 patients (DS1) and tested on 22 different patients (DS2) it has never seen. No setting was tuned on
the test patients.

**Beat detection:** about 99% of the cardiologists' beats found across all 48 MIT-BIH records.

**Classification on clean test patients (DS2):**

| Class | Sensitivity | Positive predictivity | F1 |
|---|---|---|---|
| N | 98.1% | 96.5% | 0.97 |
| S | 16.8% | 26.9% | 0.21 |
| V | 97.2% | 98.0% | 0.98 |

Per-patient normalisation raised V F1 from 0.90 to 0.98. S is the weak class: 75% of the test set's
S beats come from one patient (record 232) in whom S beats are the majority, so they define the
"usual" rhythm and no longer look early. Without that patient, S sensitivity is about 66%.

**With noise and the "not sure" option** (real recorded noise from the MIT-BIH Noise Stress Test
Database, all 22 test patients):

| Electrode-motion noise | Mistakes, answering every beat | Mistakes with "not sure" | Beats answered | False beats rejected |
|---|---|---|---|---|
| none | 5.2% | 4.5% | 93% | 93% |
| 6 dB | 5.9% | 5.3% | 89% | 97% |
| 0 dB | 13.3% | 6.4% | 69% | 97% |
| -3 dB | 27.7% | 8.7% | 50% | 97% |
| -6 dB | 42.5% | 14.5% | 31% | 96% |

With muscle noise at -6 dB, mistakes fall from 16.8% to 7.4%. Baseline wander has no measurable effect,
since the band-pass filter removes it.

![Mistakes with and without the "not sure" option](figures/reliability_curves.png)

**What the model relies on** (SHAP on test patients): timing for N and S beats, QRS width and shape for
V beats, the same cues a cardiologist uses.

![SHAP importance per class](figures/explain_by_class.png)

## Run it yourself

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Nisqn/cardiosense.git
cd cardiosense
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt pytest
```

Run the dashboard (recordings are downloaded from PhysioNet on first use):

```bash
streamlit run app.py
```

Reproduce the experiments in order. The first script downloads the MIT-BIH database (about 100 MB)
into `data/`.

```bash
python -m scripts.explore_record             # download MIT-BIH, plot record 100
python -m scripts.filter_demo                # band-pass filter, before and after
python -m scripts.detect_beats               # Pan-Tompkins on all 48 records
python -m scripts.build_dataset              # 100,645 beats x 28 features
python -m scripts.train_model --normalize    # train on DS1, test on DS2
python -m scripts.noise_experiment           # performance vs noise level
python -m scripts.reliability_experiment     # the "not sure" option
python -m scripts.explain_model              # SHAP explanations
pytest                                       # 25 tests
```

## Repository layout

```
cardiosense/       the library: data, filters, detection, evaluation, beats (features),
                   model, noise, reliability, explain, pipeline (everything end to end)
scripts/           one script per experiment, writing to figures/ and results/
tests/             unit tests on synthetic signals with known answers
models/            trained classifier and reliability thresholds
app.py             Streamlit dashboard
```

## Limitations

- S beats are hard to catch across patients, especially when they dominate a recording.
- On clean recordings, about 7% of beats are marked "not sure": the price of being careful.
- One lead (MLII) only, and one public dataset recorded in 1975-1979 at a single hospital.
- The noise is added artificially to clean recordings; real noisy recordings may behave differently.
- Not validated for clinical use.

## Data and references

- MIT-BIH Arrhythmia Database: Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.*
  IEEE Eng Med Biol 20(3):45-50 (2001).
- MIT-BIH Noise Stress Test Database: Moody GB, Muldrow WE, Mark RG. *A noise stress test for
  arrhythmia detectors.* Computers in Cardiology 11:381-384 (1984).
- PhysioNet: Goldberger AL et al. Circulation 101(23):e215-e220 (2000).
- Pan J, Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Trans Biomed Eng 32(3):230-236 (1985).
- de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and
  heartbeat interval features.* IEEE Trans Biomed Eng 51(7):1196-1206 (2004).
- Lundberg SM, Lee SI. *A unified approach to interpreting model predictions.* NeurIPS (2017).
- AAMI heartbeat classes: ANSI/AAMI EC57.

## License

MIT
