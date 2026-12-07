# -*- coding: utf-8 -*-
"""
s04_diag_ml.py - week 4: AI (neural-network) fault diagnosis vs conventional methods

Input: K x M amplitude measurements (K = 1, 2, 3)  ->  output: fault probability for each of N elements (64 on 8x8)
Model: scikit-learn MLPClassifier (hidden layers 256-256), multi-label classification
Comparison: table against the week-3 baselines on the same test arrays (8x8: 500, 16x16: 150) + performance by fault count and type + learning curve

Run:  python s04_diag_ml.py      (8x8: ~4 min, 16x16: ~10 min)
"""
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import config as C
from features import PhysicsFeatures
from common import setup, savefig, save_json, load_json, diag_metrics, Timer, element_map, plot_learning_curve

warnings.filterwarnings("ignore", category=UserWarning)
env = setup()
M = env["M"]
tr = np.load(f"{C.DATA_DIR}/diag_train.npz")
te = np.load(f"{C.DATA_DIR}/diag_test.npz")
base = load_json("w3_summary.json")
N_EVAL = base["n_eval"] if base else C.N_EVAL_GREEDY


def make_model(physics=False):
    steps = [StandardScaler(), MLPClassifier(
        hidden_layer_sizes=C.MLP_HIDDEN, early_stopping=True, n_iter_no_change=15,
        max_iter=C.MLP_MAX_ITER, random_state=C.SEED)]
    if physics:                                # variant with physics-informed features (features.py) in front
        steps = [PhysicsFeatures(env["A"], env["codes"], env["t_meas"], env["ref"], 3)] + steps
    return make_pipeline(*steps)


# Note: labels must be passed as int64. With int8 labels and 256 outputs, the scikit-learn MLP
#       scrambled the label order and did not learn at all (no symptom with 64 outputs).
Ytr = tr["Y"].astype(np.int64)


results, models = {}, {}
for K in [1, 2, 3]:
    Xtr, Xte = tr["X"][:, :K * M], te["X"][:, :K * M]
    model = make_model()
    with Timer() as tt:
        model.fit(Xtr, Ytr)
    with Timer() as ti:
        P = model.predict(Xte)
    m_all = diag_metrics(P, te["Y"])
    m = diag_metrics(P[:N_EVAL], te["Y"][:N_EVAL])        # same arrays as the baselines
    m.update(n_meas=K * M, needs_phase=False, train_s=round(tt.s, 1),
             ms_per_array=round(1000 * ti.s / len(Xte), 3), full_test=m_all)
    results[f"ml_K{K}"] = m
    models[K] = (model, P)
    print(f"[{C.ARRAY}] ML K={K}: train {tt.s:5.1f} s | test {N_EVAL} F1 {m['f1']:.3f}, exact {m['exact']:.3f} "
          f"| full test {len(Xte)} exact {m_all['exact']:.3f} | {m['ms_per_array']} ms per array")

# physics-informed features + MLP (K=3)
model_p = make_model(physics=True)
with Timer() as tt:
    model_p.fit(tr["X"][:, :3 * M], Ytr)
with Timer() as ti:
    Pp = model_p.predict(te["X"][:, :3 * M])
m = diag_metrics(Pp[:N_EVAL], te["Y"][:N_EVAL])
m.update(n_meas=3 * M, needs_phase=False, train_s=round(tt.s, 1),
         ms_per_array=round(1000 * ti.s / len(te["X"]), 3), full_test=diag_metrics(Pp, te["Y"]))
results["ml_K3_phys"] = m
print(f"[{C.ARRAY}] ML K=3 + physics features: train {tt.s:5.1f} s | test {N_EVAL} F1 {m['f1']:.3f}, exact {m['exact']:.3f} "
      f"| full test {len(te['X'])} exact {m['full_test']['exact']:.3f}")

joblib.dump(models[3][0], f"{C.MODEL_DIR}/diag_mlp_K3.joblib")
print("  model saved: models/diag_mlp_K3.joblib")

# ---------------- Comparison table ----------------
rows = []
names = {"backproj_complex_K1": "Back-projection (complex, needs phase)",
         "greedy_K1": "Greedy model search K=1", "greedy_K2": "Greedy model search K=2",
         "greedy_K3": "Greedy model search K=3",
         "ml_K1": "Neural net K=1", "ml_K2": "Neural net K=2", "ml_K3": "Neural net K=3",
         "ml_K3_phys": "Neural net K=3 + physics features"}
allres = dict(base["results"] if base else {}, **results)
for k, label in names.items():
    if k in allres:
        r = allres[k]
        rows.append(dict(method=label, n_meas=r["n_meas"], phase=r["needs_phase"],
                         precision=r["precision"], recall=r["recall"], f1=r["f1"],
                         exact=r["exact"], ms_per_array=r["ms_per_array"]))
df = pd.DataFrame(rows)
df.to_csv(f"{C.RES_DIR}/w4_comparison.csv", index=False)
print(f"\nComparison table (same {N_EVAL} test arrays)")
print(df.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(df))
ax.bar(x - 0.2, df.f1, 0.4, label="element F1")
ax.bar(x + 0.2, df.exact, 0.4, label="array exact match")
ax.set_xticks(x)
ax.set_xticklabels([s.replace(" (complex, needs phase)", "\n(complex)").replace(" model search", "")
                    .replace(" + physics features", "\n+ physics feat.") for s in df.method], fontsize=7, rotation=20)
ax.set_ylim(0, 1.12)
ax.legend(fontsize=8, ncol=2, loc="upper left")
savefig(fig, "w4_comparison.png")

# ---------------- By fault count and type ----------------
P3 = models[3][1]
greedy = np.load(f"{C.RES_DIR}/w3_greedy_pred.npz") if base else None
nf = te["nf"]
by_n = []
for k in range(0, C.MAX_FAULTS_TRAIN + 1):
    sel = np.where(nf == k)[0]
    row = dict(n_faults=k, n_arrays=len(sel),
               ml_K3=round(float(np.mean(np.all(P3[sel] == te["Y"][sel], 1))), 3))
    if greedy is not None:                       # compare on the same arrays as the greedy search
        s5 = sel[sel < N_EVAL]
        row["ml_K3_same500"] = round(float(np.mean(np.all(P3[s5] == te["Y"][s5], 1))), 3)
        row["greedy_K3"] = round(float(np.mean(np.all(greedy["greedy_K3"][s5] == te["Y"][s5], 1))), 3)
    by_n.append(row)
print("\nExact match by number of faults:", by_n)
by_type = {}
for code, nm in [(1, "dead"), (2, "weak"), (3, "stuck")]:
    msk = te["ftype"] == code
    by_type[nm] = {f"K{K}": round(float(models[K][1][msk].mean()), 3) for K in [1, 2, 3]}
print("Detection rate (recall) by fault type:", by_type)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
bn = pd.DataFrame(by_n)
if "greedy_K3" in bn:
    ax[0].plot(bn.n_faults, bn.ml_K3_same500, "o-", label="Neural net K=3")
    ax[0].plot(bn.n_faults, bn.greedy_K3, "s--", label="Greedy K=3")
else:
    ax[0].plot(bn.n_faults, bn.ml_K3, "o-", label="Neural net K=3")
ax[0].set_xlabel("number of faulty elements")
ax[0].set_ylabel("array exact-match rate")
ax[0].set_ylim(0, 1.02)
ax[0].legend(fontsize=8)
w = 0.25
for i, K in enumerate([1, 2, 3]):
    ax[1].bar(np.arange(3) + (i - 1) * w, [by_type[t][f"K{K}"] for t in ["dead", "weak", "stuck"]],
              w, label=f"K={K}")
ax[1].set_xticks(range(3))
ax[1].set_xticklabels(["dead", "weak (-6 dB)", "stuck phase"])
ax[1].set_ylabel("detection rate (recall)")
ax[1].set_ylim(0, 1.02)
ax[1].legend(fontsize=8)
savefig(fig, "w4_by_faults_and_type.png")

# ---------------- One example ----------------
i = int(np.where(nf == 3)[0][0])
prob = models[3][0].predict_proba(te["X"][i:i + 1, :3 * M])[0]
fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.2))
lab = {1: "D", 2: "W", 3: "S"}
element_map(ax[0], te["Y"][i], "Truth (D/W/S = dead/weak/stuck)", cmap="Reds", vmin=0, vmax=1,
            marks={n: lab[int(te['ftype'][i, n])] for n in np.where(te["Y"][i])[0]})
im = element_map(ax[1], prob, "Neural net: fault probability", cmap="Reds", vmin=0, vmax=1)
fig.colorbar(im, ax=ax[1], fraction=0.046)
savefig(fig, "w4_example.png")

# ---------------- Learning curve: how much data is enough ----------------
sizes = list(C.LC_SIZES) + [len(tr["X"])]
lc = []
for n in sizes:
    if n == len(tr["X"]):
        mdl = models[3][0]                      # the full-data model was already trained above
    else:
        mdl = make_model()
        mdl.fit(tr["X"][:n, :3 * M], Ytr[:n])
    mm = diag_metrics(mdl.predict(te["X"][:, :3 * M]), te["Y"])
    lc.append(dict(n_train=n, f1=mm["f1"], exact=mm["exact"]))
    print(f"  learning curve: {n:6d} training arrays -> F1 {mm['f1']:.3f}, exact {mm['exact']:.3f}")
plot_learning_curve(lc)

save_json(dict(results=results, by_n_faults=by_n, by_type=by_type, learning_curve=lc),
          "w4_summary.json")
print("\n[OK] Week 4 done")
