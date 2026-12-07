# -*- coding: utf-8 -*-
"""
s06_robustness.py - week 6: where it breaks in practice + diagnosis -> compensation + results summary

1) Noise robustness: the AI diagnoser trained at 40 dB is applied to measurements at SNR 25-50 dB
2) Out of training range: trained on 0-4 faults, tested on 5-8
3) Diagnosis -> compensation: switch off the faulty elements found by the AI and recompute the remaining weights to recover SLL
   (trade-off against gain loss compared via the regularization strength mu)
4) results/summary.md : key numbers for the README and resume

Run:  python s06_robustness.py      (8x8: ~20 s, 16x16: ~15 min. Needs the week-4 model)
"""
import os
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import config as C
from common import setup, savefig, save_json, load_json, diag_metrics
from array_model import steering_matrix, fine_uv, main_lobe_box, sll_and_gain
from impairments import sample_errors, sample_faults, build_weights
from measure import amplitude_features

warnings.filterwarnings("ignore")
env = setup()
N, M, A, codes = env["N"], env["M"], env["A"], env["codes"]
t, ref = env["t_meas"], env["ref"]
model = joblib.load(f"{C.MODEL_DIR}/diag_mlp_K3.joblib")
K = 3
n_test = C.N_TEST_ROBUST


def make(n, seed, snr=C.SNR_DB, fmin=0, fmax=C.MAX_FAULTS_TRAIN, probs=C.FAULT_TYPES):
    rng = np.random.default_rng(seed)
    amp, ph = sample_errors(rng, n, N)
    ft, sp = sample_faults(rng, n, N, max_faults=fmax, min_faults=fmin, probs=probs)
    W = build_weights(t, amp, ph, ft, sp, codes[:K])
    return amplitude_features(W, A, rng, ref, snr_db=snr), (ft > 0).astype(np.int8), ft, amp, ph


# ---------------- 1) Noise ----------------
print(f"[{C.ARRAY}] 1) Robustness to measurement noise (trained at SNR 40 dB)")
snr_rows = []
for snr in [25, 30, 35, 40, 45, 50]:
    X, Y, *_ = make(n_test, 100 + snr, snr=snr)
    m = diag_metrics(model.predict(X), Y)
    snr_rows.append(dict(snr_db=snr, **m))
    print(f"  SNR {snr} dB: F1 {m['f1']:.3f}, exact {m['exact']:.3f}")

# ---------------- 2) Out of training range ----------------
print(f"\n2) Fault counts outside the training range (trained on 0-{C.MAX_FAULTS_TRAIN})")
ood_rows = []
step = max(1, C.OOD_FAULTS // 7)
for nf in range(step, C.OOD_FAULTS + 1, step):
    X, Y, *_ = make(300 if not C.FAST else 100, 200 + nf, fmin=nf, fmax=nf)
    P = model.predict(X)
    m = diag_metrics(P, Y)
    ood_rows.append(dict(n_faults=nf, in_training=nf <= C.MAX_FAULTS_TRAIN, **m))
    print(f"  {nf} faults{'' if nf <= C.MAX_FAULTS_TRAIN else ' (unseen)'}: "
          f"recall {m['recall']:.3f}, precision {m['precision']:.3f}, exact {m['exact']:.3f}")

# ---------------- 3) Diagnosis -> compensation ----------------
# Compensation restores the sidelobes, so it matters for a low-sidelobe (Taylor) array.
# Faults barely change the SLL of a uniform array (week 1), so it is computed for the Taylor comparison case.
comp_taper = "taylor" if "taylor" in env["tapers"] else C.OP_TAPER
print(f"\n3) Diagnosis -> compensation ({comp_taper} pattern): 1-{C.MAX_FAULTS_TRAIN} dead elements, switch off per AI diagnosis and recompute weights")
t_op = env["tapers"][comp_taper]
uvf = fine_uv()
Af = steering_matrix(uvf, env["pos"])
rn = main_lobe_box(t_op, env["pos"])
a0 = env["a_bore"]
ref_op = np.abs(a0 @ t_op)
side = (np.abs(uvf[:, 0]) > rn[0]) | (np.abs(uvf[:, 1]) > rn[1])
As_full = Af[side]


def compensate(off, mu_f):
    """Switch off the 'off' elements and minimize sidelobe energy + mu·(deviation from the original taper).
    Broadside field is fixed to the taper sum of the remaining elements. Max amplitude is limited to 1 (scale down if exceeded)."""
    alive = np.setdiff1d(np.arange(N), off)
    As = As_full[:, alive]
    R = As.conj().T @ As
    mu = mu_f * np.real(np.trace(R)) / len(alive)
    Q = R + mu * np.eye(len(alive))
    a = a0[alive]
    b = mu * t_op[alive]
    Qb, Qa = np.linalg.solve(Q, b), np.linalg.solve(Q, a.conj())
    lam = (a @ t_op[alive] - a @ Qb) / (a @ Qa)
    w = np.zeros(N, complex)
    w[alive] = Qb + lam * Qa
    return w / max(1.0, np.abs(w).max())


n_comp = 50 if C.FAST else 200
X, Y, ft, amp, ph = make(n_comp, 300, fmin=1, fmax=C.MAX_FAULTS_TRAIN, probs={"dead": 1.0})
P = model.predict(X)
print(f"  AI diagnosis exact match on these arrays: {np.mean(np.all(P == Y, 1)):.3f}")
comp_rows = []
for label, mu_f in [("no action", None), ("mu=0.3", 0.3), ("mu=1", 1.0), ("mu=3", 3.0)]:
    s_l, g_l, s_p, g_p = [], [], [], []
    for b in range(n_comp):
        true_dead = np.where(Y[b])[0]
        w_bad = t_op.copy()
        w_bad[true_dead] = 0
        if mu_f is None:
            s, g = sll_and_gain(w_bad, Af, uvf, rn, ref_op)
            s_l.append(s); g_l.append(g)                       # noqa: E702
            continue
        for off, sl, gl in [(np.where(P[b])[0], s_l, g_l), (true_dead, s_p, g_p)]:
            w = compensate(off, mu_f)
            w[true_dead] = 0                                   # truly dead elements are zero anyway
            s, g = sll_and_gain(w, Af, uvf, rn, ref_op)
            sl.append(s); gl.append(g)                         # noqa: E702
    row = dict(method=label, sll_ai=round(float(np.mean(s_l)), 2), gain_ai=round(float(np.mean(g_l)), 2))
    if s_p:
        row.update(sll_perfect=round(float(np.mean(s_p)), 2), gain_perfect=round(float(np.mean(g_p)), 2))
    comp_rows.append(row)
    print(f"  {label:9s}: AI-diagnosis based SLL {row['sll_ai']:6.1f} dB / gain {row['gain_ai']:+.2f} dB"
          + (f"   (perfect diagnosis: {row['sll_perfect']:6.1f} dB / {row['gain_perfect']:+.2f} dB)" if s_p else ""))

pd.DataFrame(snr_rows).to_csv(f"{C.RES_DIR}/w6_snr.csv", index=False)
pd.DataFrame(ood_rows).to_csv(f"{C.RES_DIR}/w6_out_of_range.csv", index=False)
pd.DataFrame(comp_rows).to_csv(f"{C.RES_DIR}/w6_compensation.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
s = pd.DataFrame(snr_rows)
ax[0].plot(s.snr_db, s.f1, "o-", label="F1")
ax[0].plot(s.snr_db, s.exact, "s-", label="exact match")
ax[0].axvline(C.SNR_DB, color="gray", ls=":", lw=1)
ax[0].set_xlabel("measurement SNR [dB] (trained at 40)")
ax[0].set_ylim(0, 1.02)
ax[0].legend(fontsize=8)
o = pd.DataFrame(ood_rows)
ax[1].plot(o.n_faults, o.recall, "o-", label="recall")
ax[1].plot(o.n_faults, o.exact, "s-", label="exact match")
ax[1].axvspan(C.MAX_FAULTS_TRAIN + 0.5, 8.5, color="orange", alpha=0.15, label="not in training")
ax[1].set_xlabel("number of faulty elements")
ax[1].set_ylim(0, 1.02)
ax[1].legend(fontsize=8)
c = pd.DataFrame(comp_rows).sort_values("gain_ai")          # sort by gain so the trade-off curve does not zigzag
ax[2].plot(c.gain_ai, c.sll_ai, "o-")
for _, r in c.iterrows():
    ax[2].annotate(r.method, (r.gain_ai, r.sll_ai), fontsize=8, xytext=(-6, 4), textcoords="offset points", ha="right")
ax[2].margins(x=0.15, y=0.15)                               # margins so point labels stay inside the axes
ax[2].set_xlabel("boresight gain change [dB]")
ax[2].set_ylabel("peak SLL [dB]")
ax[2].set_title(f"Diagnose -> compensate trade-off ({comp_taper})", fontsize=9)
savefig(fig, "w6_robustness.png")
save_json(dict(snr=snr_rows, out_of_range=ood_rows, compensation=comp_rows, compensation_taper=comp_taper), "w6_summary.json")

# ---------------- 4) Summary ----------------
w1, w3, w4, w5 = (load_json(f"w{i}_summary.json") for i in (1, 3, 4, 5))
lines = [f"# Results summary - {C.ARRAY} array (auto-generated by s06_robustness.py)", ""]
LBL = {"uniform": "uniform", "taylor": "Taylor -30 dB"}
if w1:
    for tk, v in w1.get("by_taper", {C.OP_TAPER: dict(sll_healthy=w1["sll_healthy"], degradation=w1["degradation"])}).items():
        d2 = v["degradation"][2]
        lines += [f"- Fault impact ({LBL[tk]}): with {d2['n_dead']} of {N} elements dead ({d2['pct']}%), SLL {v['sll_healthy']:.1f} -> "
                  f"{d2['sll_mean']:.1f} dB (worst 10% {d2['sll_worst10']:.1f} dB), gain {d2['gain_mean']:+.2f} dB"]
if w3 and w4:
    g3, m3 = w3["results"]["greedy_K3"], w4["results"]["ml_K3"]
    m1 = w4["results"]["ml_K1"]
    lines += [f"- Amplitude-only, 3 phase-diversity states ({3 * M} measurements): AI diagnosis exact match {m3['exact']*100:.1f}% "
              f"(model-based search {g3['exact']*100:.1f}%), {m3['ms_per_array']} ms vs {g3['ms_per_array']} ms per array",
              f"- Without phase diversity (1 state) AI exact match {m1['exact']*100:.1f}% -> twin ambiguity (measurement design is key)"]
if w5:
    cal = pd.DataFrame(w5["calibration"])
    def pick(meth, sig):  # noqa: E301
        r = cal[(cal.method == meth) & (cal.sigma == sig)]
        return r.iloc[0] if len(r) else None
    rr = cal[(cal.method == "REV P=8") & (cal.sigma == 20) & (cal.snr_db == C.SNR_DB)]
    rev = rr.iloc[0] if len(rr) else None
    hy = pick(f"Hybrid AI->GN K={C.N_STATES_CAL}", 20)
    gn45 = pick("Physics GN K=2", 45)
    hy45 = pick("Hybrid AI->GN K=2", 45)
    if rev is not None and hy is not None:
        lines += [f"- Phase calibration (σ 20°): REV {int(rev.n_meas)} measurements RMS {rev.rms_deg:.1f}° vs "
                  f"hybrid {int(hy.n_meas)} measurements RMS {hy.rms_deg:.1f}°"]
    if gn45 is not None and hy45 is not None:
        lines += [f"- Hard condition (σ 45°, {int(gn45.n_meas)} measurements): physics model alone fails {gn45.fail_rate*100:.0f}% -> "
                  f"{hy45.fail_rate*100:.0f}% with the AI starting point"]
    for tk, rows_t in w5.get("sll_after_cal_by_taper", {C.OP_TAPER: w5["sll_after_cal"]}).items():
        sl = pd.DataFrame(rows_t).set_index("method")
        gtxt = (f", gain {sl.loc['No calibration','gain_mean']:+.2f} -> {sl.loc['Hybrid AI->GN','gain_mean']:+.2f} dB"
                if "gain_mean" in sl else "")
        lines += [f"- SLL after calibration ({LBL[tk]}): none {sl.loc['No calibration','sll_mean']:.1f} dB -> "
                  f"hybrid {sl.loc['Hybrid AI->GN','sll_mean']:.1f} dB (REV P=8: {sl.loc['REV P=8','sll_mean']:.1f} dB){gtxt}"]
na = comp_rows[0]
best = [r for r in comp_rows if r["method"] == "mu=1"][0]
lines += [f"- Diagnosis -> compensation ({LBL[comp_taper]}, 1-{C.MAX_FAULTS_TRAIN} dead): SLL {na['sll_ai']:.1f} -> {best['sll_ai']:.1f} dB, at the cost of gain "
          f"{na['gain_ai']:+.2f} -> {best['gain_ai']:+.2f} dB"]
r30 = [r for r in snr_rows if r["snr_db"] == 30][0]
lines += [f"- Limits: exact match {r30['exact']*100:.1f}% at SNR 30 dB, "
          f"{ood_rows[-1]['exact']*100:.1f}% with {ood_rows[-1]['n_faults']} unseen faults (recall {ood_rows[-1]['recall']*100:.1f}%)"]
with open(f"{C.RES_DIR}/summary.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
print(f"\n  summary saved: {os.path.basename(C.RES_DIR)}/summary.md")
print("\n[OK] Week 6 done")