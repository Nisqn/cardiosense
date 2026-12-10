"""CardioSense dashboard.

Pick a patient, add noise, and see what CardioSense makes of every heartbeat:
normal, one of two abnormal types, or "not sure" when the signal is too poor.
Click a beat to see why. The "How it works" and "Results" tabs explain the
project for visitors who have not read the code.

Run from the repo root:
    streamlit run app.py

Records and noise are read from data/ when present, otherwise downloaded from
PhysioNet, so the app also works online without the data folder.
"""
from pathlib import Path

import numpy as np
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

COLORS = {"N": "#3a6ea5", "S": "#c9822b", "V": "#b8323a", "?": "#8a94a0"}
GRID_MAJOR, GRID_MINOR, PAPER = "#efb8b8", "#f8dede", "#fffbfb"
SHORT = {"N": "Normal", "S": "Early, upper heart (S)", "V": "Early, lower heart (V)", "?": "Not sure"}
LONG = {"N": "a normal heartbeat",
        "S": "an early beat from the upper part of the heart (S)",
        "V": "an early beat from the lower part of the heart (V)"}
DOCTORS = {"N": "a normal beat", "S": "an early beat from the upper heart (S)",
           "V": "an early beat from the lower heart (V)", "fake": "not a heartbeat (noise)",
           "other": "a rarer beat type that CardioSense does not classify"}
PATIENTS = {
    "100": "mostly normal, a few S beats", "103": "mostly normal",
    "105": "very noisy recording", "111": "wide normal beats (bundle branch block)",
    "113": "mostly normal", "117": "mostly normal", "121": "mostly normal",
    "123": "mostly normal", "200": "many V beats", "202": "some S beats",
    "210": "irregular rhythm, V beats", "212": "wide normal beats (bundle branch block)",
    "213": "V beats and fusion beats", "214": "wide normal beats and V beats",
    "219": "irregular rhythm, V beats", "221": "irregular rhythm, V beats",
    "222": "irregular rhythm, S beats", "228": "many V beats",
    "231": "wide normal beats", "232": "many S beats with long pauses",
    "233": "many V beats", "234": "mostly normal, a few S beats",
}
LEVELS = {24: "barely there", 18: "light", 12: "moderate", 6: "noticeable", 3: "strong",
          0: "as loud as the heartbeat", -3: "louder than the heartbeat", -6: "extreme"}
NOISE_HELP = {"none": "The recording as it was made.",
              "bw": "Slow drift, mostly from breathing.",
              "ma": "Fast fuzz from tense muscles.",
              "em": "Bumps from an electrode moving on the skin. Looks most like real heartbeats."}
WINDOW_S = 10
BEAT_S = (0.25, 0.45)

st.set_page_config(page_title="CardioSense", page_icon=":material/monitor_heart:", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, p, li, label, h1, h2, h3, h4, input, textarea, button {
    font-family: 'IBM Plex Sans', sans-serif !important; }
[data-testid="stIconMaterial"] {font-family: 'Material Symbols Rounded' !important;}
.block-container {padding-top: 3rem; max-width: 1300px;}
h1, h2, h3 {letter-spacing: -0.01em; font-weight: 600 !important;}
.cs-head {display: flex; justify-content: space-between; align-items: baseline;
          border-bottom: 2px solid #1d2733; padding-bottom: 10px; margin-bottom: 6px;}
.cs-head .name {font-size: 2rem; font-weight: 600; color: #1d2733; letter-spacing: -0.02em;}
.cs-head .tag {font-size: 0.95rem; color: #5b6673; margin-left: 14px;}
.cs-head .note {font-size: 0.8rem; color: #8a94a0;}
.cs-summary {font-size: 1.05rem; line-height: 1.6; color: #1d2733; max-width: 72ch; margin: 4px 0 18px;}
.cs-stats {display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid #d5dbe1;
           border-bottom: 1px solid #d5dbe1; margin-bottom: 8px;}
.cs-stats > div {padding: 12px 18px; border-left: 1px solid #e6eaee;}
.cs-stats > div:first-child {border-left: none; padding-left: 0;}
.cs-stats .v {font-size: 1.9rem; font-weight: 500; color: #1d2733; font-variant-numeric: tabular-nums;}
.cs-stats .v.good {color: #0e7c86;}
.cs-stats .l {font-size: 0.85rem; color: #5b6673; line-height: 1.3;}
.cs-small {font-size: 0.85rem; color: #5b6673;}
.cs-check {display: grid; grid-template-columns: 14px 1fr auto; gap: 10px; align-items: center;
           padding: 8px 0; border-bottom: 1px solid #eef1f4; font-size: 0.95rem;}
.cs-dot {width: 10px; height: 10px; border-radius: 50%;}
.cs-check .val {color: #5b6673; font-variant-numeric: tabular-nums; font-size: 0.88rem;}
.cs-bar {display: grid; grid-template-columns: 170px 1fr 48px; gap: 10px; align-items: center;
         font-size: 0.9rem; margin: 6px 0;}
.cs-bar .track {height: 8px; background: #eef1f4; border-radius: 4px; overflow: hidden;}
.cs-bar .fill {height: 100%; border-radius: 4px;}
.cs-bar .pct {text-align: right; font-variant-numeric: tabular-nums; color: #5b6673;}
.cs-verdict {font-size: 1.1rem; line-height: 1.55; color: #1d2733; margin-bottom: 4px;}
.cs-reasons {margin: 6px 0 0 0; padding-left: 1.2rem; line-height: 1.7;}
</style>""", unsafe_allow_html=True)


def ecg_paper(fig, x_major: float, y_major: float = 0.5) -> None:
    """Pale red ECG-paper grid, as on a real ECG printout."""
    axis = dict(showgrid=True, gridcolor=GRID_MAJOR, gridwidth=1, zeroline=False,
                minor=dict(showgrid=True, gridcolor=GRID_MINOR, gridwidth=0.5),
                linecolor="#d5dbe1", tickfont=dict(color="#5b6673", size=11))
    fig.update_xaxes(**axis, dtick=x_major, minor_dtick=x_major / 5)
    fig.update_yaxes(**axis, dtick=y_major, minor_dtick=y_major / 5)
    fig.update_layout(plot_bgcolor=PAPER, paper_bgcolor="white",
                      font=dict(family="IBM Plex Sans, sans-serif", color="#1d2733"))


# ------------------------------------------------------------------ loading
def _source(name: str, local_dir: Path, pn_dir: str):
    if (local_dir / f"{name}.hea").exists():
        return str(local_dir / name), None
    return name, pn_dir


@st.cache_resource
def get_model():
    model, features, normalized = load_model()
    return model, features, normalized, load_thresholds(), make_explainer(model)


@st.cache_data
def get_record(rid: str) -> ECGRecord:
    path, pn = _source(rid, DATA_DIR, "mitdb")
    rec = wfdb.rdrecord(path, pn_dir=pn)
    ann = wfdb.rdann(path, "atr", pn_dir=pn)
    col = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
    return ECGRecord(rid, rec.p_signal[:, col], int(rec.fs), rec.sig_name[col],
                     np.asarray(ann.sample), np.asarray(ann.symbol))


@st.cache_data
def get_noise(kind: str) -> np.ndarray:
    path, pn = _source(kind, NOISE_DIR, "nstdb")
    return wfdb.rdrecord(path, pn_dir=pn).p_signal[:, 0]


@st.cache_data(show_spinner="Reading the heartbeats...")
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
    beats = beats.reset_index(drop=True)

    a, b = int(BEAT_S[0] * rec.fs), int(BEAT_S[1] * rec.fs)
    usual = beats[(beats.shown == "N") & (beats["sample"] > a) & (beats["sample"] < len(ecg) - b)]
    usual = usual.sample(min(len(usual), 300), random_state=0)["sample"]
    template = np.median([ecg[p - a: p + b] for p in usual], axis=0) if len(usual) else None
    return ecg, beats, template


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Recording")
    rid = st.selectbox("Patient", DS2, index=DS2.index("233"),
                       format_func=lambda r: f"{r}: {PATIENTS.get(r, '')}",
                       help="All 22 patients were kept aside: the model never saw them while learning.")
    st.markdown("### Noise")
    noise = st.radio("Type", ["none", "bw", "ma", "em"],
                     format_func=lambda k: "None" if k == "none" else NOISE_TYPES[k],
                     captions=[NOISE_HELP[k] for k in ["none", "bw", "ma", "em"]])
    snr = st.select_slider("Level (signal-to-noise ratio)", list(LEVELS), value=0,
                           disabled=noise == "none", format_func=lambda v: f"{v} dB")
    if noise != "none":
        st.caption(f"{LEVELS[snr].capitalize()}. Lower values mean more noise.")

ecg, beats, template = run(rid, noise, snr)
rec = get_record(rid)
fs = rec.fs
duration = len(ecg) / fs
with st.sidebar:
    st.markdown("### View")
    start = st.slider("Start of the 10-second window", 0, int(duration - WINDOW_S), 60, step=5,
                      format="%d s")

# ------------------------------------------------------------------ header
st.markdown('<div class="cs-head"><div><span class="name">CardioSense</span>'
            '<span class="tag">Heartbeat analysis that knows when not to trust itself</span></div>'
            '<span class="note">Research prototype, not for clinical use</span></div>',
            unsafe_allow_html=True)
explore, how, results = st.tabs(["Analysis", "Method", "Results"])

# ------------------------------------------------------------------ analysis
with explore:
    judged = beats[beats.truth.isin(CLASSES + ["fake"])]
    wrong = (judged.truth == "fake") | (judged.pred != judged.truth)
    answered = judged.reliable
    fake = judged.truth == "fake"
    noise_text = "no added noise" if noise == "none" else \
        f"{NOISE_TYPES[noise].lower()} noise ({LEVELS[snr]})"

    text = (f"Patient {rid}, {duration / 60:.0f} minutes, {noise_text}. "
            f"CardioSense found {len(beats):,} heartbeats and gave an answer for "
            f"{beats.reliable.mean():.0%} of them")
    text += "." if beats.reliable.mean() >= 0.9 else \
        ", marking the rest as not sure because the signal was too poor to trust."
    if answered.any():
        text += f" {1 - wrong[answered].mean():.0%} of its answers agree with the cardiologists."
    if fake.sum() >= 5:
        text += (f" The noise produced {fake.sum():,} false heartbeats; "
                 f"{(~answered[fake]).mean():.0%} of them were rejected.")
    st.markdown(f'<p class="cs-summary">{text}</p>', unsafe_allow_html=True)

    err_all = f"{wrong.mean():.1%}"
    err_ans = f"{wrong[answered].mean():.1%}" if answered.any() else "-"
    st.markdown(f"""<div class="cs-stats">
<div><div class="v">{len(beats):,}</div><div class="l">heartbeats found</div></div>
<div><div class="v">{beats.reliable.mean():.0%}</div><div class="l">answered; the rest marked not sure</div></div>
<div><div class="v">{err_all}</div><div class="l">mistakes if it answered every beat</div></div>
<div><div class="v good">{err_ans}</div><div class="l">mistakes among the beats it answered</div></div>
</div>""", unsafe_allow_html=True)

    a, b = int(start * fs), int((start + WINDOW_S) * fs)
    win = beats[(beats["sample"] >= a) & (beats["sample"] < b)]
    t = np.arange(a, b) / fs
    y = ecg[a:b]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color="#1d2733", width=1.1),
                             name="ECG", hoverinfo="skip"))
    for label in ["N", "S", "V", "?"]:
        sel = win[win.shown == label]
        if sel.empty:
            continue
        s = sel["sample"].to_numpy()
        fig.add_trace(go.Scatter(
            x=s / fs, y=ecg[s], mode="markers+text", text=[label] * len(s),
            textposition="top center", textfont=dict(color=COLORS[label], size=13),
            marker=dict(color=COLORS[label], size=10, line=dict(color="white", width=1.5)),
            name=SHORT[label], hovertemplate="%{x:.2f} s<extra>" + SHORT[label] + "</extra>"))
    true = rec.ann_samples[(rec.ann_samples >= a) & (rec.ann_samples < b)]
    true_sym = rec.ann_symbols[(rec.ann_samples >= a) & (rec.ann_samples < b)]
    keep = np.array([s in BEAT_SYMBOLS for s in true_sym], dtype=bool)
    floor = float(y.min()) - 0.45
    fig.add_trace(go.Scatter(x=true[keep] / fs, y=np.full(keep.sum(), floor), mode="text",
                             text=[AAMI.get(s, s) for s in true_sym[keep]],
                             textfont=dict(color="#5b6673", size=11),
                             name="Cardiologists", hoverinfo="skip"))
    ecg_paper(fig, x_major=0.2)
    fig.update_xaxes(tickvals=np.arange(np.ceil(t[0]), t[-1] + 1e-9, 1.0), title="Time (s)")
    fig.update_yaxes(tickvals=np.arange(np.floor(floor * 2) / 2, y.max() + 0.6, 0.5), title="mV",
                     range=[floor - 0.25, float(y.max()) + 0.5])
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=36, b=10), clickmode="event+select",
                      legend=dict(orientation="h", y=1.1, x=0, font=dict(size=12)))
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                            key=f"ecg-{rid}-{noise}-{snr}-{start}")
    st.markdown('<p class="cs-small">Each mark is CardioSense\'s answer; the grey letters along the '
                'bottom are the cardiologists\' labels. Select a mark to see the reasoning.</p>',
                unsafe_allow_html=True)

    # -------------------------------------------------------------- one beat
    if win.empty:
        st.warning("No heartbeats were found in these 10 seconds. Move the window or lower the noise.")
        st.stop()
    clicked = None
    points = event.selection.get("points", []) if event else []
    if points:
        x = points[0]["x"] * fs
        clicked = win.index[np.argmin(np.abs(win["sample"].to_numpy() - x))]
    options = list(win.index)
    default = options.index(clicked) if clicked in options else \
        next((k for k, i in enumerate(options) if win.at[i, "shown"] != "N"), 0)
    choice = st.selectbox("Beat", options, index=default,
                          format_func=lambda i: f"{win.at[i, 'sample'] / fs:.2f} s, "
                                                f"{SHORT[win.at[i, 'shown']].lower()}")
    beat = beats.loc[choice]
    model, features, normalized, thresholds, explainer = get_model()

    checks = [
        ("Signal quality", beat.quality_db >= thresholds["min_quality_db"],
         f"{beat.quality_db:.1f} dB, needs {thresholds['min_quality_db']:.1f}",
         "the signal around it is too noisy"),
        ("Fits the rhythm", beat.rr_span >= MIN_RR_SPAN,
         f"{beat.rr_span:.2f} gaps, needs {MIN_RR_SPAN}",
         "it does not fit the rhythm, so it may be noise rather than a heartbeat"),
        ("Model confidence", beat.confidence >= thresholds["min_confidence"],
         f"{beat.confidence:.0%}, needs {thresholds['min_confidence']:.0%}",
         "the model cannot decide between the possible answers"),
    ]
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        st.markdown(f"#### Beat at {beat['sample'] / fs:.2f} s")
        if beat.pred is None:
            verdict = "This beat is too close to the edge of the recording to analyse."
        elif beat.shown != "?":
            verdict = (f'CardioSense reads this as <b style="color:{COLORS[beat.pred]}">'
                       f'{LONG[beat.pred]}</b>.')
        else:
            failed = [c[3] for c in checks if not c[1]]
            verdict = (f'CardioSense is <b style="color:{COLORS["?"]}">not sure</b> about this beat: '
                       f'{" and ".join(failed)}. Its best guess would be {LONG[beat.pred]}.')
        st.markdown(f'<p class="cs-verdict">{verdict}</p>'
                    f'<p class="cs-small">Cardiologists: {DOCTORS.get(beat.truth, beat.truth)}.</p>',
                    unsafe_allow_html=True)

        rows = "".join(
            f'<div class="cs-check"><span class="cs-dot" style="background:'
            f'{"#0e7c86" if ok else "#b8323a"}"></span><span>{name}</span>'
            f'<span class="val">{detail}</span></div>' for name, ok, detail, _ in checks)
        st.markdown(f"**Safety checks**{rows}", unsafe_allow_html=True)

        if beat.pred is not None:
            reasons = explain_beat(shap_values(explainer, model, beats.loc[[choice], features])[0],
                                   beat, features, beat.pred)
            items = "".join(f"<li>{r[0].upper() + r[1:]}</li>" for r, _ in reasons)
            st.markdown(f"<br><b>What points to {SHORT[beat.pred].lower()}</b>"
                        f'<ol class="cs-reasons">{items}</ol>', unsafe_allow_html=True)

    with right:
        p = int(beat["sample"])
        lo, hi = int(BEAT_S[0] * fs), int(BEAT_S[1] * fs)
        if p - lo >= 0 and p + hi <= len(ecg):
            tt = (np.arange(-lo, hi) / fs) * 1000
            mini = go.Figure()
            if template is not None:
                mini.add_trace(go.Scatter(x=tt, y=template, mode="lines", name="Usual beat for this patient",
                                          line=dict(color="#8a94a0", width=2.5, dash="dot")))
            mini.add_trace(go.Scatter(x=tt, y=ecg[p - lo: p + hi], mode="lines", name="This beat",
                                      line=dict(color="#1d2733" if beat.shown == "?" else COLORS[beat.shown],
                                                width=2.2)))
            ecg_paper(mini, x_major=200)
            mini.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10),
                               title=dict(text="This beat against the patient's usual beat",
                                          font=dict(size=15)),
                               xaxis_title="Time from the peak (ms)", yaxis_title="mV",
                               legend=dict(orientation="h", y=-0.28, x=0))
            st.plotly_chart(mini, width="stretch")
        if beat.pred is not None:
            bars = "".join(
                f'<div class="cs-bar"><span>{SHORT[c]}</span><div class="track"><div class="fill" '
                f'style="width:{100 * beat[f"p_{c}"]:.0f}%;background:{COLORS[c]}"></div></div>'
                f'<span class="pct">{beat[f"p_{c}"]:.0%}</span></div>' for c in CLASSES)
            st.markdown(f"**Model probabilities**{bars}", unsafe_allow_html=True)

# ------------------------------------------------------------------ how it works
with how:
    st.markdown("""
### What it does
A heart recording (ECG) is a voltage that spikes once per heartbeat. Some beats are **abnormal**:
they start in the wrong place in the heart. CardioSense finds every beat and sorts it into one of
three types:

| | Type | How you can tell |
|---|---|---|
| **N** | Normal beat | on time, usual shape |
| **S** | Early beat from the upper heart | looks normal, but comes **too early** |
| **V** | Early beat from the lower heart | **wide and odd-shaped**, early, followed by a pause |

### The problem it tackles
Real recordings are noisy: people breathe, move and tense their muscles. A normal system keeps
answering anyway, so it **gets things wrong without warning**, and noise can even look like extra
heartbeats. CardioSense checks every beat before answering and says **"not sure"** when it shouldn't
be trusted.

### How it works, step by step
1. **Clean the signal:** a band-pass filter (0.5 to 40 Hz) removes slow drift and fast fuzz.
2. **Find the beats:** the Pan-Tompkins algorithm finds the tall spike of every heartbeat.
3. **Measure each beat:** 28 numbers about its **timing** (early? pause after?) and **shape** (how wide,
   how tall), each compared with **this patient's usual beat**.
4. **Classify:** a machine-learning model (LightGBM) trained on 22 patients answers N, S or V.
5. **Safety checks:** is the signal clean enough? Does the beat fit the rhythm, or is it noise splitting
   a gap in two? Is the model confident? If any check fails, the answer is **"not sure"**.
6. **Explain:** SHAP measures which numbers pushed the model to its answer, turned into plain sentences.

### Fair testing
The model learned from 22 patients and is tested on **22 different patients** it never saw, the
standard split for this dataset. The noise in the experiments is real recorded noise
(MIT-BIH Noise Stress Test Database).

### Limits
- Early beats from the upper heart (S) are hard to catch: about 1 in 6 overall, worse when they are so
  frequent that they become the patient's "usual" rhythm (patient 232).
- On clean recordings, about 7% of beats still get "not sure": the price of being careful.
- Built on one public dataset recorded in the 1970s-80s. **A research prototype, not a medical device.**
""")

# ------------------------------------------------------------------ results
with results:
    figs = [("reliability_curves.png", 'The key result: with the "not sure" option, mistakes stay low '
             "as noise grows, because CardioSense answers fewer beats instead of guessing."),
            ("noise_curves.png", "Without safety checks: performance as noise grows. Breathing drift is "
             "removed by the filter; electrode motion is the hardest."),
            ("explain_by_class.png", "What the model looks at: timing for normal and S beats, "
             "QRS width and shape for V beats, like a cardiologist."),
            ("confusion_matrix.png", "Clean test patients: what each beat type was classified as.")]
    shown = 0
    for name, caption in figs:
        path = Path("figures") / name
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")
            shown += 1
    if not shown:
        st.info("Run the experiment scripts to create the result figures.")
