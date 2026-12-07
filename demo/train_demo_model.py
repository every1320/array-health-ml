# -*- coding: utf-8 -*-
"""
demo/train_demo_model.py - train the 8x8 diagnosis network used by the web demo and export it as plain arrays

Same data recipe and model as s02 + s04 (K = 3 phase-diversity states, MLP 256-256, raw amplitudes),
but the weights are saved to an .npz file instead of a pickle, so the demo runs with any
scikit-learn version and does not need scikit-learn for inference at all.

Run (8x8 only):  python demo/train_demo_model.py     (~3-5 min on a laptop CPU)
"""
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["ARRAY"] = "8x8"
import config as C  # noqa: E402
from common import setup, diag_metrics  # noqa: E402
from impairments import sample_errors, sample_faults, build_weights  # noqa: E402
from measure import measure_fields, add_noise  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
env = setup()
N, A, codes, t, ref = env["N"], env["A"], env["codes"], env["t_meas"], env["ref"]
K = 3


def make_set(n, seed):
    rng = np.random.default_rng(seed)
    amp, ph = sample_errors(rng, n, N, phase_deg=C.PHASE_ERR_DIAG_DEG)
    ft, sp = sample_faults(rng, n, N, max_faults=C.MAX_FAULTS_TRAIN)
    X = []
    for s in range(0, n, 5000):
        W = build_weights(t, amp[s:s + 5000], ph[s:s + 5000], ft[s:s + 5000], sp[s:s + 5000], codes[:K])
        E = add_noise(measure_fields(W, A), rng, ref)
        X.append((np.abs(E) / ref).reshape(E.shape[0], -1).astype(np.float32))
    return np.concatenate(X), (ft > 0).astype(np.int64)


t0 = time.time()
Xtr, Ytr = make_set(C.N_TRAIN_DIAG, 1)          # same seeds as s02
Xte, Yte = make_set(C.N_TEST_DIAG, 3)
sc = StandardScaler().fit(Xtr)
mlp = MLPClassifier(hidden_layer_sizes=C.MLP_HIDDEN, early_stopping=True, n_iter_no_change=15,
                    max_iter=C.MLP_MAX_ITER, random_state=C.SEED).fit(sc.transform(Xtr), Ytr)
P = mlp.predict(sc.transform(Xte))
m = diag_metrics(P, Yte)
np.savez_compressed(os.path.join(HERE, "diag_mlp_8x8.npz"),
                    mean=sc.mean_.astype(np.float32), scale=sc.scale_.astype(np.float32),
                    **{f"W{i}": w.astype(np.float32) for i, w in enumerate(mlp.coefs_)},
                    **{f"b{i}": b.astype(np.float32) for i, b in enumerate(mlp.intercepts_)})
info = dict(array="8x8", K=K, n_meas=int(Xtr.shape[1]), n_train=int(len(Xtr)), n_test=int(len(Xte)),
            hidden=list(C.MLP_HIDDEN), test_metrics=m, train_s=round(time.time() - t0, 1))
json.dump(info, open(os.path.join(HERE, "diag_mlp_8x8.json"), "w"), indent=2)
print(json.dumps(info, indent=1))
