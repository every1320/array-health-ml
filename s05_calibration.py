# -*- coding: utf-8 -*-
"""
s05_calibration.py - week 5: phase-error calibration - conventional (REV) vs physics-model optimization vs AI vs hybrid

Scenario: no faults, pre-calibration phase error σ = 20° (extra test: 45°).
  REV            : rotate one element's phase through P steps and measure broadside power (N·P measurements, 64·P on 8x8)
  Physics GN     : K states x M directions of amplitude -> nonlinear least squares (2N unknowns: phase and amplitude)
  AI (MLP)       : same measurements -> the network outputs the N phase errors directly
  Hybrid         : the AI output is used as the starting point of the physics-model optimization
Metrics: phase RMS error (common phase removed), SLL and gain of the operating pattern after calibration (uniform default, Taylor -30 dB comparison)

Run:  python s05_calibration.py      (8x8: ~8 min, 16x16: ~80 min. On 16x16 the physics optimization takes 10-25 s per array)
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import config as C
from common import setup, savefig, save_json, Timer
from array_model import (steering_matrix, fine_uv, main_lobe_box, sll_and_gain, quantize_phase, pattern_db,
                         TAPER_LABEL)
from impairments import sample_errors, build_weights
from measure import amplitude_features
from baselines import rev_calibration, gauss_newton_calibration, phase_rms_deg

warnings.filterwarnings("ignore")
env = setup()
N, M, A, codes = env["N"], env["M"], env["A"], env["codes"]
t, ref, a_bore = env["t_meas"], env["ref"], env["a_bore"]
KC = C.N_STATES_CAL
zf = lambda B: (np.zeros((B, N), np.int8), np.zeros((B, N)))  # noqa: E731


def make_set(n, seed, sigma):
    rng = np.random.default_rng(seed)
    amp, ph = sample_errors(rng, n, N, phase_deg=sigma)
    ft, sp = zf(n)
    X = []
    for s in range(0, n, 5000):
        W = build_weights(t, amp[s:s+5000], ph[s:s+5000], ft[s:s+5000], sp[s:s+5000], codes[:KC])
        X.append(amplitude_features(W, A, rng, ref))
    y = np.angle(np.exp(1j * (ph - np.angle(np.mean(np.exp(1j * ph), 1, keepdims=True)))))
    return np.concatenate(X), np.rad2deg(y), amp, ph


def train_ml(X, y):
    mdl = make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=C.MLP_HIDDEN, early_stopping=True, n_iter_no_change=15,
        max_iter=C.MLP_MAX_ITER, random_state=C.SEED))
    mdl.fit(X, y)
    return mdl


rows, est_store = [], {}
# ================= σ = 20° =================
sig = C.PHASE_ERR_CAL_DEG
print(f"[{C.ARRAY}] [1] Generating data with phase error σ = {sig}°")
Xtr, ytr, _, _ = make_set(C.N_TRAIN_CAL, 11, sig)
Xte, yte, amp_te, ph_te = make_set(C.N_TEST_CAL, 12, sig)
nT = len(Xte)

# --- REV ---
rng = np.random.default_rng(13)
for P in [4, 8, 16]:
    for snr in [40, 50]:
        e = []
        for b in range(nT):
            w_true = build_weights(t, amp_te[b:b+1], ph_te[b:b+1], *zf(1), codes[:1])[0, 0]
            rp, _ = rev_calibration(w_true, a_bore, rng, ref, n_steps=P, snr_db=snr)
            e.append(phase_rms_deg(rp, ph_te[b])[0])
            if P == 8 and snr == 40:
                est_store.setdefault("REV P=8", []).append(rp)
        rows.append(dict(sigma=sig, method=f"REV P={P}", snr_db=snr, n_meas=N * P,
                         rms_deg=round(float(np.mean(e)), 2), fail_rate=round(float(np.mean(np.array(e) > 10)), 3)))
        print(f"  REV P={P:2d} SNR {snr} dB: {N*P:4d} measurements -> RMS {np.mean(e):5.2f}°")

# --- AI / GN / hybrid ---
for K in [2, KC]:
    cols = slice(0, K * M)
    with Timer() as tt:
        mdl = train_ml(Xtr[:, cols], ytr)
    p_ml = np.deg2rad(mdl.predict(Xte[:, cols]))
    e_ml = phase_rms_deg(p_ml, ph_te)
    e_gn, e_hy, gn_est, hy_est = [], [], [], []
    with Timer() as tg:
        for b in range(nT):
            if N > 64 and b % 10 == 0:
                print(f"    physics GN K={K}: {b}/{nT} ...", flush=True)
            g = gauss_newton_calibration(Xte[b, cols], A, codes[:K], t, ref)
            e_gn.append(phase_rms_deg(g, ph_te[b])[0])
            gn_est.append(g)
    with Timer() as th:
        for b in range(nT):
            if N > 64 and b % 10 == 0:
                print(f"    hybrid K={K}: {b}/{nT} ...", flush=True)
            h = gauss_newton_calibration(Xte[b, cols], A, codes[:K], t, ref, init_phase=p_ml[b])
            e_hy.append(phase_rms_deg(h, ph_te[b])[0])
            hy_est.append(h)
    for name, e, sec in [("AI (MLP)", e_ml, None), ("Physics GN", np.array(e_gn), tg.s),
                         ("Hybrid AI->GN", np.array(e_hy), th.s)]:
        rows.append(dict(sigma=sig, method=f"{name} K={K}", snr_db=C.SNR_DB, n_meas=K * M,
                         rms_deg=round(float(np.mean(e)), 2), fail_rate=round(float(np.mean(e > 10)), 3),
                         ms_per_array=None if sec is None else round(1000 * sec / nT, 1)))
        print(f"  {name:14s} K={K}: {K*M:4d} measurements -> RMS {np.mean(e):5.2f}°, failures (>10°) {np.mean(e > 10)*100:4.1f}%"
              + ("" if sec is None else f", {1000*sec/nT:.0f} ms per array"))
    print(f"    (AI training {tt.s:.0f} s)")
    if K == KC:
        est_store["AI (MLP)"] = list(p_ml)
        est_store["Physics GN"] = gn_est
        est_store["Hybrid AI->GN"] = hy_est

# --- Operating pattern after calibration: uniform (default) and Taylor -30 dB (comparison) ---
print("\n[2] SLL and gain of the operating pattern after calibration (the 0.5 dB amplitude error is not corrected)")
np.savez_compressed(f"{C.RES_DIR}/w5_estimates.npz", amp=amp_te, ph=ph_te,
                    **{k.replace(" ", "_").replace(">", ""): np.array(v) for k, v in est_store.items()})
uvf = fine_uv()
Af = steering_matrix(uvf, env["pos"])
sll_by, example, ref_ops = {}, {}, {}
for tname, t_op in env["tapers"].items():
    rn = main_lobe_box(t_op, env["pos"])
    ref_op = np.abs(a_bore @ t_op)
    ref_ops[tname] = ref_op
    rows_t = []
    for name in ["No calibration", "REV P=8", "AI (MLP)", "Physics GN", "Hybrid AI->GN"]:
        s, g = [], []
        for b in range(nT):
            corr = np.zeros(N) if name == "No calibration" else -np.asarray(est_store[name][b])
            w = t_op * amp_te[b] * np.exp(1j * (ph_te[b] + quantize_phase(corr)))
            sl, gn = sll_and_gain(w, Af, uvf, rn, ref_op)
            s.append(sl)
            g.append(gn)
            if b == 0:
                example[(tname, name)] = w
        rows_t.append(dict(method=name, sll_mean=round(float(np.mean(s)), 2),
                           sll_worst10=round(float(np.percentile(s, 90)), 2), gain_mean=round(float(np.mean(g)), 2)))
        print(f"  {TAPER_LABEL[tname]:14s} {name:15s}: SLL mean {np.mean(s):6.1f} dB, worst 10% {np.percentile(s, 90):6.1f} dB, "
              f"gain {np.mean(g):+.2f} dB")
    sll_by[tname] = rows_t
sll_rows = sll_by[C.OP_TAPER]

# ================= σ = 45° (large error) =================
sig2, K2 = 45, 2
print(f"\n[3] Hard condition: phase error σ = {sig2}°, few measurements (K={K2}) - where the physics optimization fails because of its starting point")
Xtr2, ytr2, _, _ = make_set(C.N_TRAIN_CAL, 21, sig2)
Xte2, _, _, ph_te2 = make_set(C.N_TEST_CAL_HARD, 22, sig2)
c2 = slice(0, K2 * M)
mdl2 = train_ml(Xtr2[:, c2], ytr2)
p2 = np.deg2rad(mdl2.predict(Xte2[:, c2]))
e_ml2 = phase_rms_deg(p2, ph_te2)
e_gn2 = np.array([phase_rms_deg(gauss_newton_calibration(Xte2[b, c2], A, codes[:K2], t, ref), ph_te2[b])[0]
                  for b in range(len(Xte2))])
e_hy2 = np.array([phase_rms_deg(gauss_newton_calibration(Xte2[b, c2], A, codes[:K2], t, ref,
                                                         init_phase=p2[b]), ph_te2[b])[0]
                  for b in range(len(Xte2))])
for name, e in [("AI (MLP)", e_ml2), ("Physics GN", e_gn2), ("Hybrid AI->GN", e_hy2)]:
    rows.append(dict(sigma=sig2, method=f"{name} K={K2}", snr_db=C.SNR_DB, n_meas=K2 * M,
                     rms_deg=round(float(np.mean(e)), 2), fail_rate=round(float(np.mean(e > 10)), 3)))
    print(f"  {name:14s}: RMS mean {np.mean(e):5.2f}°, median {np.median(e):5.2f}°, failures (>10°) {np.mean(e > 10)*100:4.1f}%")

df = pd.DataFrame(rows)
df.to_csv(f"{C.RES_DIR}/w5_calibration.csv", index=False)
pd.DataFrame([dict(taper=k, **r) for k, v in sll_by.items() for r in v]).to_csv(
    f"{C.RES_DIR}/w5_sll_after_cal.csv", index=False)

# ---------------- Figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
d20 = df[df.sigma == sig]
for snr, mk in [(40, "o-"), (50, "o:")]:
    r = d20[d20.method.str.startswith("REV") & (d20.snr_db == snr)]
    ax[0].plot(r.n_meas, r.rms_deg, mk, color="gray", label=f"REV (SNR {snr} dB)")
for name, mk in [("AI (MLP)", "s-"), ("Physics GN", "^-"), ("Hybrid AI->GN", "D--")]:
    r = d20[d20.method.str.startswith(name)]
    ax[0].plot(r.n_meas, r.rms_deg, mk, label=name + " (SNR 40 dB)")
ax[0].set_xscale("log")
ax[0].set_xlabel("number of power measurements")
ax[0].set_ylabel("phase estimation RMS error [deg]")
ax[0].set_title(f"Calibration, initial error sigma = {sig} deg", fontsize=9)
ax[0].legend(fontsize=7)
u = np.linspace(-1, 1, 801)
Ac = steering_matrix(np.stack([u, np.zeros_like(u)], 1), env["pos"])
show = "taylor" if "taylor" in env["tapers"] else C.OP_TAPER        # use the low-sidelobe pattern, where the difference is clearest
for name in ["No calibration", "REV P=8", "Hybrid AI->GN"]:
    ax[1].plot(u, pattern_db(Ac @ example[(show, name)], ref_ops[show]), lw=1, label=name)
ax[1].plot(u, pattern_db(Ac @ env["tapers"][show], ref_ops[show]), "k:", lw=1, label="ideal")
ax[1].set_ylim(-60, 2)
ax[1].set_xlabel("u (v = 0 cut)")
ax[1].set_ylabel("dB")
ax[1].set_title(f"{TAPER_LABEL[show]} pattern after calibration (example)", fontsize=9)
ax[1].legend(fontsize=7)
savefig(fig, "w5_calibration.png")

save_json(dict(calibration=rows, op_taper=C.OP_TAPER, sll_after_cal=sll_rows, sll_after_cal_by_taper=sll_by),
          "w5_summary.json")
print("\n[OK] Week 5 done")
