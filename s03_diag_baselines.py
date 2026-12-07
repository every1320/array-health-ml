# -*- coding: utf-8 -*-
"""
s03_diag_baselines.py - week 3: conventional diagnosis without AI (baselines)

A) Complex back-projection : needs an expensive phase-capable measurement. Uses state 0 only.
B) Model-based greedy search: amplitude only, K = 1, 2, 3 states.
   Each method's knob (regularization strength, acceptance threshold tau) is tuned on val and evaluated on test.

Run:  python s03_diag_baselines.py      (8x8: ~2 min, 16x16: ~15 min. Greedy search is slow, so only part of the test set is used)
"""
import numpy as np
import config as C
from common import setup, save_json, diag_metrics, Timer
from baselines import greedy_diagnosis

env = setup()
N, M, A, codes = env["N"], env["M"], env["A"], env["codes"]
t, ref = env["t_meas"], env["ref"]
val = np.load(f"{C.DATA_DIR}/diag_val.npz")
test = np.load(f"{C.DATA_DIR}/diag_test.npz")
N_EVAL = C.N_EVAL_GREEDY      # 8x8: 500, 16x16: 150 (greedy search is slow)
N_TUNE = C.N_TUNE_GREEDY
results = {}


# ---------------- A) Complex back-projection ----------------
def backproj(E0c, lam):
    """Regularized least squares: min ||A w - E||² + lam·s·||w - t||²  (t: ideal weights)"""
    An = A / ref
    G = An.conj().T @ An
    s = np.real(np.trace(G)) / N
    w = np.linalg.solve(G + lam * s * np.eye(N), An.conj().T @ E0c.T + lam * s * t[:, None]).T
    r = w / t
    r = r / np.median(r.real, axis=1, keepdims=True)
    return ((np.abs(r) < 0.75) | (np.abs(np.angle(r, deg=True)) > 20)).astype(np.int8)


print(f"[{C.ARRAY}] A) Complex back-projection - choosing regularization (validation set)")
best = None
for lam in [0.01, 0.03, 0.1, 0.3, 1.0]:
    m = diag_metrics(backproj(val["E0c"], lam), val["Y"])
    print(f"  lam={lam:<5}  F1 {m['f1']:.3f}  exact {m['exact']:.3f}")
    if best is None or m["f1"] > best[1]["f1"]:
        best = (lam, m)
lam = best[0]
with Timer() as tm:
    P_bp = backproj(test["E0c"][:N_EVAL], lam)
m = diag_metrics(P_bp, test["Y"][:N_EVAL])
m.update(param=lam, n_meas=M, needs_phase=True, ms_per_array=round(1000 * tm.s / N_EVAL, 3))
results["backproj_complex_K1"] = m
print(f"  -> test set: lam={lam}, F1 {m['f1']:.3f}, exact {m['exact']:.3f}  ({M} measurements, phase required)")

# ---------------- B) Greedy search ----------------
pred_store = {}
for K in [1, 2, 3]:
    print(f"\nB) Greedy search K={K} - choosing tau (validation, {N_TUNE} arrays)")
    Xv = val["X"][:N_TUNE, :K * M]
    best = None
    for tau in C.GREEDY_TAUS:
        P = np.array([greedy_diagnosis(x, A, codes[:K], t, ref, tau=tau) for x in Xv])
        mv = diag_metrics(P, val["Y"][:N_TUNE])
        print(f"  tau={tau:<5} F1 {mv['f1']:.3f}  exact {mv['exact']:.3f}")
        if best is None or mv["f1"] > best[1]["f1"]:
            best = (tau, mv)
    tau = best[0]
    Xt = test["X"][:N_EVAL, :K * M]
    with Timer() as tm:
        P = np.array([greedy_diagnosis(x, A, codes[:K], t, ref, tau=tau) for x in Xt])
    m = diag_metrics(P, test["Y"][:N_EVAL])
    m.update(param=tau, n_meas=K * M, needs_phase=False, ms_per_array=round(1000 * tm.s / N_EVAL, 1))
    results[f"greedy_K{K}"] = m
    pred_store[f"greedy_K{K}"] = P
    print(f"  -> test set: tau={tau}, F1 {m['f1']:.3f}, exact {m['exact']:.3f}, "
          f"{m['ms_per_array']} ms per array")

np.savez_compressed(f"{C.RES_DIR}/w3_greedy_pred.npz", **pred_store)
save_json(dict(n_eval=N_EVAL, results=results), "w3_summary.json")
print("\n[OK] Week 3 done")
