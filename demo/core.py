# -*- coding: utf-8 -*-
"""
demo/core.py - computation behind the web demo (8x8 array), reusing the project's own physics model

Everything here calls the same functions as the s01-s07 scripts (array_model, impairments, measure,
baselines), so the demo shows the real pipeline, not a re-implementation. The diagnosis network is the
s04 model, exported to plain arrays by demo/train_demo_model.py (no scikit-learn needed at run time).
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["ARRAY"] = "8x8"
import config as C  # noqa: E402
from array_model import (steering_matrix, fine_uv, main_lobe_box, steer_phase, quantize_phase,  # noqa: E402
                         element_positions, operating_tapers)
from impairments import sample_errors, sample_faults, build_weights  # noqa: E402
from measure import measure_fields, add_noise, reference_peak  # noqa: E402
from baselines import greedy_diagnosis, robust_ls_weights, weights_to_faults  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
K = 3                      # phase-diversity states used by the diagnosis (as in s04)
GREEDY_TAU = 0.1           # tuned value of the model-based search (results/w3_summary.json)
ROBUST_THR = (0.7, 35)     # amplitude / phase [deg] thresholds of the robust least squares (results/w8_summary.json)
FAULT_CODES = {"ok": 0, "dead": 1, "weak": 2, "stuck": 3}
FAULT_MIX = {"mixed (dead 60 / weak 20 / stuck 20 %)": C.FAULT_TYPES, "dead only": {"dead": 1.0},
             "weak only (-6 dB)": {"weak": 1.0}, "stuck phase only": {"stuck": 1.0}}


class Env:
    """Array, measurement grid and fine evaluation grid (built once)."""

    def __init__(self):
        self.pos = element_positions()
        self.N = len(self.pos)
        from array_model import uv_grid, diversity_codes
        self.uv = uv_grid()
        self.M = len(self.uv)
        self.A = steering_matrix(self.uv, self.pos)
        self.codes = diversity_codes()
        self.t_meas = np.ones(self.N)
        a_bore = steering_matrix(np.zeros((1, 2)), self.pos)[0]
        self.ref = reference_peak(a_bore[None, :], self.t_meas)
        self.tapers = operating_tapers()
        self.uvf = fine_uv(121)
        self.Af = steering_matrix(self.uvf, self.pos)
        self.box = {k: main_lobe_box(t, self.pos) for k, t in self.tapers.items()}
        d = np.load(os.path.join(HERE, "diag_mlp_8x8.npz"))
        self.mlp = {k: d[k] for k in d.files}
        self.mlp_info = json.load(open(os.path.join(HERE, "diag_mlp_8x8.json")))


def make_array(env, n_faults, mix, seed, snr_db=C.SNR_DB):
    """One random array: manufacturing errors + n_faults faults + K-state amplitude measurement."""
    rng = np.random.default_rng(seed)
    amp, ph = sample_errors(rng, 1, env.N, phase_deg=C.PHASE_ERR_DIAG_DEG)
    ft, sp = sample_faults(rng, 1, env.N, max_faults=n_faults, min_faults=n_faults, probs=FAULT_MIX[mix])
    W = build_weights(env.t_meas, amp, ph, ft, sp, env.codes[:K])
    E = add_noise(measure_fields(W, env.A), rng, env.ref, snr_db)
    X = (np.abs(E) / env.ref).reshape(1, -1).astype(np.float32)
    return dict(amp=amp[0], ph=ph[0], ftype=ft[0], stuck_ph=sp[0], X=X[0], seed=seed, snr_db=snr_db)


def mlp_proba(env, x):
    """Forward pass of the exported s04 network (StandardScaler -> ReLU layers -> logistic outputs)."""
    p = env.mlp
    h = (np.asarray(x, np.float32) - p["mean"]) / p["scale"]
    n_layers = sum(1 for k in p if k.startswith("W"))
    for i in range(n_layers):
        h = h @ p[f"W{i}"] + p[f"b{i}"]
        if i < n_layers - 1:
            h = np.maximum(h, 0.0)
    return 1.0 / (1.0 + np.exp(-h))


def diagnose(env, arr):
    t0 = time.perf_counter()
    prob = mlp_proba(env, arr["X"])
    t_ai = time.perf_counter() - t0
    return prob, t_ai


def greedy(env, arr):
    t0 = time.perf_counter()
    pred = greedy_diagnosis(arr["X"], env.A, env.codes[:K], env.t_meas, env.ref, tau=GREEDY_TAU,
                            max_steps=max(6, int((arr["ftype"] > 0).sum()) + 2))
    return pred, time.perf_counter() - t0


def robust_ls(env, arr):
    t0 = time.perf_counter()
    w = robust_ls_weights(arr["X"].astype(float), env.A, env.codes[:K], env.t_meas, env.ref)
    return weights_to_faults(w, *ROBUST_THR)[0], time.perf_counter() - t0


def scores(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    return dict(found=int((pred & truth).sum()), missed=int((~pred & truth).sum()),
                false_alarm=int((pred & ~truth).sum()), exact=bool(np.all(pred == truth)))


def performance(env, arr, taper, steer_deg, faulty=True, comp_mask=None):
    """SLL and gain change of the operating pattern (s07 definitions) + a u-cut through the beam.

    comp_mask: elements known to be faulty and switched off on purpose (not used by default)."""
    t = env.tapers[taper]
    st_ph, (u0, v0) = steer_phase(steer_deg, 0.0, env.pos)
    ft = arr["ftype"][None] if faulty else np.zeros((1, env.N), np.int8)
    W = build_weights(t, arr["amp"][None], arr["ph"][None], ft, arr["stuck_ph"][None],
                      np.zeros((1, env.N)), steer=st_ph)[:, 0, :][0]
    a0 = steering_matrix(np.array([[u0, v0]]), env.pos)[0]
    ref = np.abs(a0 @ (t * np.exp(1j * quantize_phase(st_ph))))
    E = np.abs(env.Af @ W)
    box = env.box[taper]
    main = (np.abs(env.uvf[:, 0] - u0) <= box[0]) & (np.abs(env.uvf[:, 1] - v0) <= box[1])
    peak = E[main].max()
    sll = 20 * np.log10(E[~main].max() / peak)
    gain = 20 * np.log10(peak / ref)
    u = np.linspace(-1, 1, 801)
    cut = np.abs(steering_matrix(np.stack([u, np.full_like(u, v0)], 1), env.pos) @ W)
    return dict(sll=float(sll), gain=float(gain), u=u, cut_db=20 * np.log10(np.maximum(cut / ref, 1e-4)))


def tolerance(env, taper, mix, steer_deg, k_values, trials, sll_spec, gain_spec, seed=7):
    """Monte Carlo pass rate vs number of faults (same method as s07, fewer trials)."""
    t = env.tapers[taper]
    st_ph, (u0, v0) = steer_phase(steer_deg, 0.0, env.pos)
    a0 = steering_matrix(np.array([[u0, v0]]), env.pos)[0]
    ref = np.abs(a0 @ (t * np.exp(1j * quantize_phase(st_ph))))
    box = env.box[taper]
    main = (np.abs(env.uvf[:, 0] - u0) <= box[0]) & (np.abs(env.uvf[:, 1] - v0) <= box[1])
    rng = np.random.default_rng(seed)
    rows = []
    for k in k_values:
        amp, ph = sample_errors(rng, trials, env.N, phase_deg=C.PHASE_ERR_DIAG_DEG)
        ft, sp = sample_faults(rng, trials, env.N, max_faults=k, min_faults=k, probs=FAULT_MIX[mix])
        W = build_weights(t, amp, ph, ft, sp, np.zeros((1, env.N)), steer=st_ph)[:, 0, :]
        E = np.abs(env.Af @ W.T)
        peak = E[main].max(axis=0)
        sll = 20 * np.log10(E[~main].max(axis=0) / peak)
        gain = 20 * np.log10(peak / ref)
        ok_s, ok_g = sll <= sll_spec, gain >= gain_spec
        rows.append(dict(n_faults=k, pct=100 * k / env.N, pass_rate=float(np.mean(ok_s & ok_g)),
                         pass_sll=float(ok_s.mean()), pass_gain=float(ok_g.mean()),
                         sll_p90=float(np.percentile(sll, 90)), gain_p10=float(np.percentile(gain, 10))))
    return rows
