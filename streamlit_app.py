# -*- coding: utf-8 -*-
"""
streamlit_app.py - web demo of Phased-Array Health Monitoring with ML

    streamlit run streamlit_app.py

Live part: 8x8 array (diagnosis network exported by demo/train_demo_model.py).
16x16 results are shown from the saved study outputs (results_16x16/, figures_16x16/).
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demo import core

ROOT = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Phased-Array Health Monitoring with ML", layout="wide")

FT_COL = {0: "#E3E3E3", 1: "#191919", 2: "#F28E2B", 3: "#D62728"}
FT_TXT = {0: "", 1: "D", 2: "W", 3: "S"}
FT_NAME = {0: "ok", 1: "dead", 2: "weak (-6 dB)", 3: "stuck phase"}
NX = 8


@st.cache_resource
def get_env():
    return core.Env()


def style(fig, h=330, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=48, b=10), template="plotly_white",
                      title_font_size=15, title_x=0, title_xanchor="left",
                      legend=dict(orientation="h", yanchor="top", y=-0.28, x=0, title_text=""), **kw)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


PCFG = {"displayModeBar": False, "responsive": True}   # no floating toolbar over titles on phones


def show(where, fig):
    where.plotly_chart(fig, width="stretch", config=PCFG)


def element_grid(values, text, title, colorscale, zmin, zmax, colorbar_title=None, discrete=False):
    z = np.asarray(values, float).reshape(NX, NX)
    txt = np.asarray(text, object).reshape(NX, NX)
    fig = go.Figure(go.Heatmap(z=z, x=list(range(NX)), y=list(range(NX)), colorscale=colorscale, zmin=zmin, zmax=zmax,
                               text=txt, texttemplate="%{text}", textfont=dict(color="white", size=13),
                               xgap=2, ygap=2, showscale=not discrete,
                               colorbar=dict(title=colorbar_title, thickness=12) if not discrete else None,
                               hovertemplate="column %{x}, row %{y}<br>%{z:.2f}<extra></extra>"))
    style(fig, h=360, title=title, xaxis_title="Element column", yaxis_title="Element row")
    fig.update_yaxes(scaleanchor="x", scaleratio=1, dtick=1)
    fig.update_xaxes(dtick=1)
    return fig


env = get_env()
info = env.mlp_info
st.title("Phased-Array Health Monitoring with ML")
st.caption("Find faulty elements of an 8x8 phased array from **amplitude-only** far-field measurements with a neural "
           "network, see what the faults do to the beam, and how many elements may fail before the array is out of spec. "
           "All data is simulated with a textbook (λ-normalised) array model.")

tab_diag, tab_beam, tab_tol, tab_res, tab_about = st.tabs(
    ["Live fault diagnosis", "Beam impact", "Allowable failure rate", "Study results (8x8 & 16x16)", "How it works"])

# ------------------------------------------------------------------ sidebar: one shared array
with st.sidebar:
    st.header("Simulated array (8x8)")
    n_faults = st.slider("Number of faulty elements", 0, 8, 3,
                         help="The network was trained with 0-4 faults; 5-8 tests generalisation beyond the training range.")
    mix = st.selectbox("Fault type", list(core.FAULT_MIX))
    snr = st.select_slider("Measurement SNR (dB)", options=[25, 30, 35, 40, 45, 50], value=40,
                           help="Noise relative to the beam peak. The network was trained at 40 dB.")
    if "seed" not in st.session_state:
        st.session_state.seed = 11
    if st.button("New random array", width="stretch"):
        st.session_state.seed += 1
    st.caption(f"Array seed {st.session_state.seed}. Manufacturing spread 0.5 dB / 5° is always included.")
    if n_faults > 4:
        st.warning("More faults than the network saw in training (max 4).")
    if snr != 40:
        st.info("The network was trained at 40 dB SNR.")

arr = core.make_array(env, n_faults, mix, st.session_state.seed, snr)
truth = arr["ftype"] > 0

# ------------------------------------------------------------------ 1. diagnosis
with tab_diag:
    prob, t_ai = core.diagnose(env, arr)
    pred = prob > 0.5
    sc = core.scores(pred, truth)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Faults found", f"{sc['found']} / {int(truth.sum())}")
    m2.metric("Missed", sc["missed"])
    m3.metric("False alarms", sc["false_alarm"])
    m4.metric("Neural-net time", f"{1000 * t_ai:.2f} ms")
    st.markdown(("✅ **Exact match** - every faulty element found, no false alarms." if sc["exact"] else
                 "❌ **Not an exact match** on this array.") +
                f"  Input: {info['n_meas']} amplitude measurements ({info['K']} phase-code states x {env.M} directions), no phase.")
    c1, c2 = st.columns(2)
    show(c1, element_grid(arr["ftype"], [FT_TXT[int(v)] for v in arr["ftype"]],
                                 "Truth (D = dead, W = weak, S = stuck phase)",
                                 [[0, FT_COL[0]], [0.33, FT_COL[1]], [0.34, FT_COL[1]], [0.66, FT_COL[2]],
                                  [0.67, FT_COL[3]], [1, FT_COL[3]]], 0, 3, discrete=True))
    marks = []
    for i in range(env.N):
        marks.append("✓" if (pred[i] and truth[i]) else "FA" if pred[i] else "miss" if truth[i] else "")
    show(c2, element_grid(prob, marks, "Neural net: fault probability (✓ found, FA false alarm)",
                                 "Reds", 0, 1, "P(fault)"))

    st.markdown("**Compare with physics-only methods on the same measurements**: a model-based search (tries every "
                "element x every fault type) and robust least squares (estimates all element weights, then thresholds)")
    if st.button("Run the physics-only methods on this array"):
        with st.spinner("Searching..."):
            g, t_g = core.greedy(env, arr)
            r, t_r = core.robust_ls(env, arr)
        gs, rs = core.scores(g, truth), core.scores(r, truth)
        st.dataframe(pd.DataFrame([
            dict(method="Neural network (AI)", found=sc["found"], missed=sc["missed"], false_alarms=sc["false_alarm"],
                 exact="yes" if sc["exact"] else "no", time_ms=round(1000 * t_ai, 2)),
            dict(method="Model-based search", found=gs["found"], missed=gs["missed"], false_alarms=gs["false_alarm"],
                 exact="yes" if gs["exact"] else "no", time_ms=round(1000 * t_g, 1)),
            dict(method="Robust least squares", found=rs["found"], missed=rs["missed"], false_alarms=rs["false_alarm"],
                 exact="yes" if rs["exact"] else "no", time_ms=round(1000 * t_r, 1))]), hide_index=True, width="stretch")
        st.caption("Exact match on the 500 arrays of the study: network 86.6 %, search 79.0 %, robust least squares 91.8 %. "
                   "The network is the fastest method, not the most accurate one.")

    st.markdown("**What the network sees:** state-0 amplitude pattern on the measurement grid")
    X = arr["X"].reshape(core.K, env.M)[0]
    fig = go.Figure(go.Scatter(x=env.uv[:, 0], y=env.uv[:, 1], mode="markers",
                               marker=dict(size=9, color=20 * np.log10(np.maximum(X, 1e-4)), colorscale="Viridis",
                                           cmin=-50, cmax=0, colorbar=dict(title="dB", thickness=12)),
                               hovertemplate="u %{x:.2f}, v %{y:.2f}<br>%{marker.color:.1f} dB<extra></extra>"))
    style(fig, h=380, title="Measured |E| (state 0, dB rel. ideal peak)", xaxis_title="u = sinθ cosφ",
          yaxis_title="v = sinθ sinφ")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    show(st, fig)

# ------------------------------------------------------------------ 2. beam impact
with tab_beam:
    st.markdown("What the faults on the current array do to the **operating** beam (SLL and peak-gain change, "
                "s07 definitions).")
    c1, c2 = st.columns(2)
    taper = c1.radio("Amplitude taper", list(env.tapers), horizontal=True,
                     format_func=lambda k: {"uniform": "Uniform", "taylor": "Taylor -30 dB"}[k])
    steer = c2.select_slider("Beam steering θ (deg, φ = 0)", options=[0, 10, 20, 30, 40], value=0)
    ok = core.performance(env, arr, taper, steer, faulty=False)
    bad = core.performance(env, arr, taper, steer, faulty=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Peak sidelobe level", f"{bad['sll']:.1f} dB", f"{bad['sll'] - ok['sll']:+.1f} dB vs no faults",
              delta_color="inverse")
    m2.metric("Beam-peak gain change", f"{bad['gain']:+.2f} dB", f"{bad['gain'] - ok['gain']:+.2f} dB vs no faults")
    m3.metric("Faulty elements", f"{int(truth.sum())} of 64 ({100 * truth.mean():.1f} %)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ok["u"], y=ok["cut_db"], name="Without faults (spread only)",
                             line=dict(color="#9a9a9a", width=2)))
    fig.add_trace(go.Scatter(x=bad["u"], y=bad["cut_db"], name="With faults", line=dict(color="#D62728", width=2)))
    style(fig, h=420, title="Pattern cut through the beam (v = v0)", xaxis_title="u = sinθ cosφ",
          yaxis_title="Relative field (dB, 0 = ideal peak)", yaxis_range=[-60, 3], xaxis_range=[-1, 1],
          hovermode="x unified")
    show(st, fig)

# ------------------------------------------------------------------ 3. tolerance
with tab_tol:
    st.markdown("Monte Carlo: for each number of faulty elements, build many random arrays and check the spec "
                "(SLL **and** gain loss). The allowable count is the largest one where the required share of arrays "
                "still passes.")
    c1, c2, c3 = st.columns(3)
    t_taper = c1.radio("Taper", list(env.tapers), horizontal=True, key="tt",
                       format_func=lambda k: {"uniform": "Uniform", "taylor": "Taylor -30 dB"}[k])
    t_mix = c2.selectbox("Fault type ", list(core.FAULT_MIX)[:2], index=1)
    t_steer = c3.select_slider("Steering θ (deg)", options=[0, 30], value=0, key="ts")
    c4, c5, c6, c7 = st.columns(4)
    sll_spec = c4.number_input("SLL spec (dB, ≤)", value=-11.0 if t_taper == "uniform" else -25.0, step=0.5)
    gain_spec = c5.number_input("Gain-loss spec (dB, ≥)", value=-1.0, step=0.1)
    conf = c6.select_slider("Arrays that must pass", options=[0.8, 0.9, 0.95, 0.99], value=0.9,
                            format_func=lambda v: f"{int(100 * v)} %")
    trials = c7.select_slider("Arrays per point", options=[100, 200, 300], value=200)
    rows = core.tolerance(env, t_taper, t_mix, t_steer, list(range(0, 9)), trials, sll_spec, gain_spec)
    df = pd.DataFrame(rows)
    allowed = None
    for r in rows:
        if r["pass_rate"] >= conf:
            allowed = r["n_faults"]
        else:
            break
    if allowed is None:
        st.error("Fails the spec even with 0 faults (manufacturing spread alone).")
    else:
        first_fail = next((r for r in rows if r["pass_rate"] < conf), None)
        why = "" if first_fail is None else (" - limited by " + ("SLL" if first_fail["pass_sll"] < conf else "gain"))
        st.success(f"Allowable: **{allowed} faulty elements ({100 * allowed / 64:.1f} %)**{why}")
    fig = go.Figure()
    for col, name, color in (("pass_rate", "Pass (SLL and gain)", "#257de0"), ("pass_sll", "SLL only", "#00b894"),
                             ("pass_gain", "Gain only", "#f47230")):
        fig.add_trace(go.Scatter(x=df.n_faults, y=100 * df[col], name=name, mode="lines+markers",
                                 line=dict(color=color, width=2 if col == "pass_rate" else 1.5)))
    fig.add_hline(y=100 * conf, line_dash="dash", line_color="#191919")
    style(fig, h=380, title="Share of arrays meeting the spec", xaxis_title="Number of faulty elements (of 64)",
          yaxis_title="Arrays passing (%)", yaxis_range=[0, 102], hovermode="x unified")
    show(st, fig)
    st.caption("The full study (s07) uses 300 arrays per point and also covers the 256-element array; see the next tab.")

# ------------------------------------------------------------------ 4. study results
with tab_res:
    size = st.radio("Array", ["8x8", "16x16"], horizontal=True)
    sfx = "" if size == "8x8" else "_16x16"
    res, fig_dir = os.path.join(ROOT, "results" + sfx), os.path.join(ROOT, "figures" + sfx)
    w4 = json.load(open(os.path.join(res, "w4_summary.json")))
    w3 = json.load(open(os.path.join(res, "w3_summary.json")))
    rl = json.load(open(os.path.join(res, "w8_summary.json")))["diagnosis"]["robust_ls_K3"]
    ai, gr = w4["results"]["ml_K3"], w3["results"]["greedy_K3"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AI exact match (K=3)", f"{100 * ai['exact']:.1f} %", f"search {100 * gr['exact']:.1f} %")
    m2.metric("AI time per array", f"{ai['ms_per_array']:.3f} ms", f"search {gr['ms_per_array']:.0f} ms",
              delta_color="off")
    m4.metric("Robust least squares (no AI)", f"{100 * rl['exact']:.1f} %", f"{rl['ms_per_array']:.0f} ms per array",
              delta_color="off")
    if "ml_K3_phys" in w4["results"]:
        m3.metric("AI + physics features", f"{100 * w4['results']['ml_K3_phys']['exact']:.1f} %")
    md = os.path.join(res, "summary.md")
    if os.path.exists(md):
        with st.expander("Summary of all results", expanded=True):
            st.markdown(open(md, encoding="utf-8").read().split("\n", 1)[1])
    figs = sorted(f for f in os.listdir(fig_dir) if f.endswith(".png"))
    pick = st.selectbox("Figure", figs)
    st.image(os.path.join(fig_dir, pick), width="stretch")

# ------------------------------------------------------------------ 5. about
with tab_about:
    st.markdown(f"""
**Problem.** Phased arrays keep working when some of their elements (TRMs) fail, but performance degrades silently.
Phase-capable near-field scanners are expensive and slow, so the goal is to find faulty elements from cheap
**amplitude-only** far-field measurements.

**Measurement design.** From amplitude alone, a fault set and its 180°-rotated twin give identical patterns.
Loading known random phase codes into the phase shifters (phase diversity, K = 3 states) breaks this ambiguity:
exact match rises from 23 % (K = 1) to 87 % (K = 3).

**Model.** A multi-label neural network (MLP {info['hidden'][0]}-{info['hidden'][1]}) maps {info['n_meas']} amplitude values
to a fault probability per element, trained on {info['n_train']:,} simulated arrays with 0-4 faults
(dead / weak -6 dB / stuck phase), 0.5 dB / 5° manufacturing spread and 40 dB SNR. On {info['n_test']:,} test arrays:
precision {info['test_metrics']['precision']:.3f}, recall {info['test_metrics']['recall']:.3f},
exact match {100 * info['test_metrics']['exact']:.1f} %.

**Honest limits.** A physics-only robust least-squares fit is more accurate (91.8 % vs 86.6 % on the same 500 arrays);
the network's advantage is speed. Accuracy drops sharply at SNR ≤ 30 dB and with more faults than seen in training; on a 16x16 array
a single element's signature (-48 dB) is below the noise and exact match falls to about 30 %.

Code and full study: [github.com/every1320/array-health-ml](https://github.com/every1320/array-health-ml)
""")
