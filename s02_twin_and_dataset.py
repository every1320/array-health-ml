# -*- coding: utf-8 -*-
"""
s02_twin_and_dataset.py - week 2: the amplitude-only trap + diagnosis dataset generation

1) Twin ambiguity: two arrays whose fault positions are rotated 180° (point-symmetric)
   have mathematically identical amplitude patterns in the broadside state (all phases 0°).
   -> From amplitude alone it is fundamentally impossible to tell which side's element failed.
   Loading a known random phase code into the phase shifters and measuring again breaks the symmetry (phase diversity).
2) Diagnosis dataset: train/val/test, stored with up to K=3 states

Run:  python s02_twin_and_dataset.py     (8x8: ~10 s, 65 MB / 16x16: ~1 min, ~0.6 GB)
"""
import numpy as np
import matplotlib.pyplot as plt
import config as C
from common import setup, savefig, save_json, element_map
from array_model import mirror_index, example_elements
from impairments import sample_errors, sample_faults, build_weights
from measure import measure_fields, add_noise

env = setup()
N, M, A, codes = env["N"], env["M"], env["A"], env["codes"]
t, ref = env["t_meas"], env["ref"]

# ---------------- 1) Twin ambiguity ----------------
mi = mirror_index()
faults = example_elements([(3/7, 0), (2/7, 1/7), (3/7, 3/7)])   # elements 3, 10, 27 on 8x8
f1 = np.zeros((1, N), np.int8)
f1[0, faults] = 1
f2 = np.zeros((1, N), np.int8)
f2[0, mi[faults]] = 1
one, zero = np.ones((1, N)), np.zeros((1, N))
E1 = np.abs(measure_fields(build_weights(t, one, zero, f1, zero, codes[:2]), A))[0] / ref
E2 = np.abs(measure_fields(build_weights(t, one, zero, f2, zero, codes[:2]), A))[0] / ref
d0 = np.abs(E1[0] - E2[0]).max()
d1 = np.abs(E1[1] - E2[1]).max()
print(f"[{C.ARRAY}] Twin-ambiguity test (fault set A and its point-symmetric set B)")
print(f"  state 0 (all phases 0°)    : max difference = {d0:.1e}   <- effectively 0 (indistinguishable)")
print(f"  state 1 (random phase code): max difference = {d1:.3f}  (state-1 pattern max {E1[1].max():.3f})")

fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.6, 1.6]})
element_map(ax[0], 1 - f1[0], "Case A: faults", cmap="gray", vmin=0, vmax=1,
            marks={n: "X" for n in faults})
element_map(ax[1], 1 - f2[0], "Case B: mirrored", cmap="gray", vmin=0, vmax=1,
            marks={n: "X" for n in mi[faults]})
idx = np.arange(M)
ax[2].plot(idx, E1[0], "-", lw=1.5, label="A")
ax[2].plot(idx, E2[0], "--", lw=1.5, label="B")
ax[2].set_title(f"State 0 (all 0 deg): max diff {d0:.0e}", fontsize=9)
ax[2].set_xlabel("measurement direction index")
ax[2].legend(fontsize=8)
ax[3].plot(idx, E1[1], "-", lw=1.2, label="A")
ax[3].plot(idx, E2[1], "--", lw=1.2, label="B")
ax[3].set_title(f"State 1 (random phase code): max diff {d1:.2f}", fontsize=9)
ax[3].set_xlabel("measurement direction index")
ax[3].legend(fontsize=8)
savefig(fig, "w2_twin_ambiguity.png")


# ---------------- 2) Dataset ----------------
def make_set(n, seed, keep_complex=False):
    rng = np.random.default_rng(seed)
    amp, ph = sample_errors(rng, n, N, phase_deg=C.PHASE_ERR_DIAG_DEG)
    ft, sp = sample_faults(rng, n, N, max_faults=C.MAX_FAULTS_TRAIN)
    X_parts, E0 = [], []
    for s in range(0, n, 5000):                       # in blocks of 5000 to save memory
        W = build_weights(t, amp[s:s+5000], ph[s:s+5000], ft[s:s+5000], sp[s:s+5000],
                          codes[:C.N_STATES_DIAG])
        E = add_noise(measure_fields(W, A), rng, ref)  # (b,K,M) complex
        X_parts.append((np.abs(E) / ref).reshape(E.shape[0], -1).astype(np.float32))
        if keep_complex:
            E0.append((E[:, 0, :] / ref).astype(np.complex64))   # complex measurement for the baseline (state 0)
    out = dict(X=np.concatenate(X_parts), Y=(ft > 0).astype(np.int8), ftype=ft,
               nf=(ft > 0).sum(1).astype(np.int8))
    if keep_complex:
        out["E0c"] = np.concatenate(E0)
    return out


print("\nGenerating diagnosis datasets...")
sets = {"train": (C.N_TRAIN_DIAG, 1, False), "val": (500 if not C.FAST else 100, 2, True),
        "test": (C.N_TEST_DIAG, 3, True)}
for name, (n, seed, kc) in sets.items():
    d = make_set(n, seed, kc)
    np.savez_compressed(f"{C.DATA_DIR}/diag_{name}.npz", **d)
    print(f"  diag_{name}.npz : X {d['X'].shape}, faulty-element fraction {d['Y'].mean()*100:.1f}%")
print(f"  features = {C.N_STATES_DIAG} states x {M} directions (ordered state 0, 1, 2)")

save_json(dict(twin_diff_state0=float(d0), twin_diff_state1=float(d1),
               M=M, K=C.N_STATES_DIAG, n_train=C.N_TRAIN_DIAG, n_test=C.N_TEST_DIAG),
          "w2_summary.json")
print("\n[OK] Week 2 done")
