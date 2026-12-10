"""CardioSense dashboard.

Pick a test patient, add noise with a slider, and watch the full pipeline:
beats found, their class (N / S / V) or "?" when the program is not sure,
the reasons behind each answer, and how it compares with the cardiologists.

Run from the repo root:
    streamlit run app.py

Records and noise are read from data/ when present, otherwise downloaded from
PhysioNet, so the app also works online without the data folder.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import wfdb

from cardiosense.beats import AAMI, DS2
from cardiosense.data import DATA_DIR, ECGRecord
from cardiosense.evaluation import BEAT_SYMBOLS, label_detections
from cardiosense.explain import explain_beat, make_explainer, shap_values
from cardiosense.model import CLASSES, load_model
from cardiosense.noise import NOISE_DIR, NOISE_TYPES, add_noise
from cardiosense.pipeline import analyze
from cardiosense.reliability import MIN_RR_SPAN, load_thresholds

COLORS = {"N": "#1f77b4", "S": "#ff7f0e", "V": "#d62728", "?": "#8c8c8c"}
NAMES = {"N": "Normal", "S": "Early beat from the upper heart (S)",
         "V": "Early beat from the lower heart (V)", "?": "Not sure"}
WINDOW_S = 10

st.set_page_config(page_title="CardioSense", layout="wide")


# ------------------------------------------------------------------ loading
def _read(name: str, local_dir, pn_dir: str):
    path = local_dir / name
    if (local_dir / f"{name}.hea").exists():
        return str(path), None
    return name, pn_dir


@st.cache_resource
def get_model():
    model, features, normalized = load_model()
    return model, features, normalized, load_thresholds(), make_explainer(model)


@st.cache_data
def get_record(rid: str) -> ECGRecord:
    path, pn = _read(rid, DATA_DIR, "mitdb")
    rec = wfdb.rdrecord(path, pn_dir=pn)
    ann = wfdb.rdann(path, "atr", pn_dir=pn)
    col = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
    return ECGRecord(rid, rec.p_signal[:, col], int(rec.fs), rec.sig_name[col],
                     np.asarray(ann.sample), np.asarray(ann.symbol))


@st.cache_data
def get_noise(kind: str) -> np.ndarray:
    path, pn = _read(kind, NOISE_DIR, "nstdb")
    return wfdb.rdrecord(path, pn_dir=pn).p_signal[:, 0]


@st.cache_data(show_spinner="Analysing the recording...")
def run(rid: str, noise: str, snr: float):
    model, features, normalized, thresholds, _ = get_model()
    rec = get_record(rid)
    raw = rec.signal if noise == "none" else add_noise(rec.signal, get_noise(noise), snr, rec.fs)
    ecg, beats = analyze(raw, rec.fs, model, features, normalized, thresholds, rid)

    is_beat = np.array([s in BEAT_SYMBOLS for s in rec.ann_symbols])
    sym = label_detections(beats["sample"].to_numpy(), rec.ann_samples[is_beat],
                           rec.ann_symbols[is_beat], rec.fs)
    beats["truth"] = ["fake" if s is None else AAMI.get(s, "other") for s in sym]
    beats["shown"] = np.where(beats.reliable, beats.pred, "?")
    return ecg, beats.reset_index(drop=True)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("CardioSense")
st.sidebar.caption("Explainable, noise-aware heartbeat analysis. "
                   "Research prototype: not a medical device.")
rid = st.sidebar.selectbox("Test patient (never seen in training)", DS2,
                           index=DS2.index("200"))
noise = st.sidebar.radio("Add noise", ["none"] + list(NOISE_TYPES),
                         format_func=lambda k: "No noise" if k == "none" else NOISE_TYPES[k])
snr = st.sidebar.select_slider("Noise level (SNR, dB)", [24, 18, 12, 6, 3, 0, -3, -6], value=6,
                               disabled=noise == "none",
                               help="Lower = more noise. 0 dB: noise as strong as the heartbeat.")

ecg, beats = run(rid, noise, snr)
rec = get_record(rid)
fs = rec.fs
duration = len(ecg) / fs
start = st.sidebar.slider("Start of the 10 s window (s)", 0, int(duration - WINDOW_S), 60, step=5)

# ------------------------------------------------------------------ summary
st.title("CardioSense")
st.caption(f"Record {rid}, lead {rec.lead}, {duration / 60:.0f} min. "
           + ("Clean recording." if noise == "none" else f"With {NOISE_TYPES[noise].lower()} at {snr} dB."))

judged = beats[beats.truth.isin(CLASSES + ["fake"])]
wrong = (judged.truth == "fake") | (judged.pred != judged.truth)
answered = judged.reliable
c = st.columns(5)
c[0].metric("Beats found", f"{len(beats)}")
c[1].metric("Answered", f"{beats.reliable.mean():.0%}", help='The rest got "not sure".')
c[2].metric("Wrong if it answered every beat", f"{wrong.mean():.1%}")
c[3].metric('Wrong with "not sure" option', f"{wrong[answered].mean():.1%}" if answered.any() else "-")
c[4].metric("Fake beats caught",
            f"{(~answered[judged.truth == 'fake']).mean():.0%}" if (judged.truth == "fake").any() else "none",
            help="Noise taken for a heartbeat, which the program refused to answer.")
st.caption("Compared with the cardiologists' labels for this recording.")

# ------------------------------------------------------------------ ECG plot
a, b = int(start * fs), int((start + WINDOW_S) * fs)
win = beats[(beats["sample"] >= a) & (beats["sample"] < b)]
t = np.arange(a, b) / fs

fig = go.Figure()
fig.add_trace(go.Scatter(x=t, y=ecg[a:b], mode="lines", line=dict(color="#555", width=1),
                         name="ECG (filtered)", hoverinfo="skip"))
for label in ["N", "S", "V", "?"]:
    sel = win[win.shown == label]
    if sel.empty:
        continue
    s = sel["sample"].to_numpy()
    fig.add_trace(go.Scatter(
        x=s / fs, y=ecg[s], mode="markers+text", text=[label] * len(s), textposition="top center",
        marker=dict(color=COLORS[label], size=10), name=NAMES[label],
        textfont=dict(color=COLORS[label], size=14),
        customdata=np.stack([sel.confidence, sel.quality_db], axis=1),
        hovertemplate="%{x:.2f} s<br>confidence %{customdata[0]:.0%}"
                      "<br>signal quality %{customdata[1]:.1f} dB<extra></extra>"))
true = rec.ann_samples[(rec.ann_samples >= a) & (rec.ann_samples < b)]
true_sym = rec.ann_symbols[(rec.ann_samples >= a) & (rec.ann_samples < b)]
keep = np.array([s in BEAT_SYMBOLS for s in true_sym], dtype=bool)
fig.add_trace(go.Scatter(x=true[keep] / fs, y=np.full(keep.sum(), ecg[a:b].min() - 0.15),
                         mode="markers+text", marker=dict(symbol="triangle-up", color="black", size=8),
                         text=[AAMI.get(s, s) for s in true_sym[keep]], textposition="bottom center",
                         name="Cardiologists", hoverinfo="skip"))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time (s)",
                  yaxis_title="mV", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ one beat
st.subheader("Why this answer?")
if win.empty:
    st.info("No beats found in this window.")
    st.stop()

model, features, normalized, thresholds, explainer = get_model()
choice = st.selectbox(
    "Pick a beat", win.index,
    format_func=lambda i: f"{win.at[i, 'sample'] / fs:.2f} s:  {win.at[i, 'shown']}"
                          f"   (cardiologists: {win.at[i, 'truth']})")
beat = beats.loc[choice]

left, right = st.columns(2)
with left:
    st.markdown(f"**Answer: {NAMES[beat.shown]}**")
    if beat.pred is not None:
        for cl in CLASSES:
            p = float(beat[f"p_{cl}"])
            st.progress(p, text=f"{cl}: {p:.0%}")
    checks = [
        ("Signal clean enough", beat.quality_db >= thresholds["min_quality_db"],
         f"{beat.quality_db:.1f} dB (needs {thresholds['min_quality_db']:.1f})"),
        ("Fits the rhythm (not a fake beat)", beat.rr_span >= MIN_RR_SPAN,
         f"{beat.rr_span:.2f} typical gaps (needs {MIN_RR_SPAN})"),
        ("Model confident", beat.confidence >= thresholds["min_confidence"],
         f"{beat.confidence:.0%} (needs {thresholds['min_confidence']:.0%})"),
    ]
    for name, ok, detail in checks:
        st.markdown(f"{'✅' if ok else '❌'} {name}: {detail}")

with right:
    if beat.pred is None:
        st.write("Too close to the start or end of the recording to analyse.")
    else:
        row = beats.loc[[choice], features]
        values = shap_values(explainer, model, row)[0]
        st.markdown(f"**Why the model leans towards {beat.pred}:**")
        for n, (reason, push) in enumerate(explain_beat(values, beat, features, beat.pred), 1):
            st.markdown(f"{n}. {reason}")
        if beat.shown == "?":
            st.caption(f"The model's best guess was {beat.pred}, but at least one check failed, "
                       "so CardioSense does not give an answer.")

st.divider()
st.caption("CardioSense is a research and education prototype built on the MIT-BIH Arrhythmia "
           "Database and Noise Stress Test Database (PhysioNet). It is not a diagnostic tool.")
