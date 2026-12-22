# -*- coding: utf-8 -*-
"""
s08_stronger_baselines.py - are the AI gains still there against better physics-only methods?

1) Diagnosis  : robust least squares (estimate all element weights from the same amplitude data, then threshold) on the
                same test arrays as s03/s04. Thresholds are chosen on the validation set. K = 1, 2, 3 states.
2) Calibration: the hard case of s05 (initial error sigma 45 deg, K = 2). The physics optimization alone fails when it starts in the
                wrong place; here it simply starts several times and keeps the best fit. (8x8 only: slow on 16x16)

Run:  python s08_stronger_baselines.py     (after s02-s05; 8x8: ~10 min, 16x16: ~5 min)
"""
import os
import numpy as np
import config as C
from common import setup, save_json, load_json, diag_metrics, Timer
from baselines import robust_ls_weights, weights_to_faults, multistart_calibration, phase_rms_deg
from impairments import sample_errors, build_weights
from measure import amplitude_features

env = setup()
N, M, A, codes = env["N"], env["M"], env["A"], env["codes"]
t, ref = env["t_meas"], env["ref"]
val, test = (np.load(f"{C.DATA_DIR}/diag_{s}.npz") for s in ("val", "test"))
small = N > 64
N_VAL, N_ALL = (100, len(test["X"])) if small else (300, len(test["X"]))
w3, w4 = load_json("w3_summary.json"), load_json("w4_summary.json")
n_eval = w3["n_eval"]
out = dict(n_eval=n_eval, n_all=N_ALL, diagnosis={}, calibration=None)

print(f"[{C.ARRAY}] 1) Diagnosis by robust least squares")
for K in ((1, 2, 3) if not small else (3,)):
    est = lambda X: np.array([robust_ls_weights(x.astype(float), A, codes[:K], t, ref) for x in X[:, :K * M]])  # noqa: E731
    Wv = est(val["X"][:N_VAL])
    grid = [(a, p) for a in (0.6, 0.65, 0.7, 0.75, 0.8) for p in (15, 20, 25, 30, 35)]
    a, p = max(grid, key=lambda g: diag_metrics(weights_to_faults(Wv, *g), val["Y"][:N_VAL])["exact"])
    with Timer() as tm:
        W = est(test["X"][:N_ALL])
    P = weights_to_faults(W, a, p)
    m = diag_metrics(P[:n_eval], test["Y"][:n_eval])
    m.update(full_test=diag_metrics(P, test["Y"][:N_ALL]), amp_thr=a, phase_thr_deg=p, n_meas=K * M,
             ms_per_array=round(1000 * tm.s / N_ALL, 1))
    out["diagnosis"][f"robust_ls_K{K}"] = m
    g, n = w3["results"][f"greedy_K{K}"], w4["results"][f"ml_K{K}"]
    print(f"  K={K}: exact match on the same {n_eval} arrays - robust LS {m['exact']:.3f} (thresholds {a}, {p} deg; {m['ms_per_array']} ms) | "
          f"greedy {g['exact']:.3f} | neural net {n['exact']:.3f}   || all {N_ALL}: robust LS {m['full_test']['exact']:.3f}, "
          f"neural net {n['full_test']['exact']:.3f}")

if not small:
    print("\n2) Hard calibration case (sigma 45 deg, K=2): physics model with several starting points")
    n, sig, K = C.N_TEST_CAL_HARD, 45, 2
    rng = np.random.default_rng(22)                                     # same arrays as s05
    amp, ph = sample_errors(rng, n, N, phase_deg=sig)
    z = np.zeros((n, N))
    X = amplitude_features(build_weights(t, amp, ph, z.astype(np.int8), z, codes[:C.N_STATES_CAL]), A, rng, ref)[:, :K * M]
    r2 = np.random.default_rng(1)
    with Timer() as tm:
        est = np.array([multistart_calibration(X[b].astype(float), A, codes[:K], t, ref, sig, r2) for b in range(n)])   # (n, S, N)
    S = est.shape[1]
    rows = []
    for s in range(S):
        e = phase_rms_deg(est[:, s], ph)
        rows.append(dict(starts=s + 1, fail_rate=round(float(np.mean(e > 10)), 3), rms_deg=round(float(np.mean(e)), 2)))
    hy = [r for r in load_json("w5_summary.json")["calibration"] if r["sigma"] == sig]
    out["calibration"] = dict(n_arrays=n, ms_per_start=round(1000 * tm.s / n / S, 1), multistart=rows, s05=hy)
    for r in rows:
        print(f"  {r['starts']} start(s): failures {r['fail_rate']*100:4.1f}%, RMS {r['rms_deg']:.2f} deg")
    print("  s05:", {r["method"]: (r["fail_rate"], r["rms_deg"]) for r in hy})
save_json(out, "w8_summary.json")

# add the result to summary.md (written by s06)
d = out["diagnosis"]["robust_ls_K3"]
line = (f"- Stronger physics-only baselines (s08): robust least squares, same data and no training, exact match {100*d['exact']:.1f}% "
        f"in {d['ms_per_array']:.1f} ms per array (AI {100*w4['results']['ml_K3']['exact']:.1f}%)")
if out["calibration"]:
    r = min((r for r in out["calibration"]["multistart"]), key=lambda r: (r["fail_rate"], r["starts"]))
    line += f"; hard calibration case, physics model with {r['starts']} starting points: failures {100*r['fail_rate']:.1f}%"
path = os.path.join(C.RES_DIR, "summary.md")
if os.path.exists(path):
    keep = [s for s in open(path, encoding="utf-8").read().rstrip("\n").split("\n") if "(s08)" not in s]
    open(path, "w", encoding="utf-8").write("\n".join(keep + [line]) + "\n")
print("\n[OK] Stronger baselines done")
