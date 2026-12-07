# -*- coding: utf-8 -*-
"""
s00_check_env.py - week 1: installation check + laptop speed benchmark

Run:  python s00_check_env.py
"""
import os
import platform
import sys
import time

print("=" * 60)
print(" Installation check")
print("=" * 60)
print(f"Python  : {sys.version.split()[0]}  ({platform.system()} {platform.release()})")
ok = True
for name in ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "joblib"]:
    try:
        mod = __import__(name)
        print(f"{name:11s}: {mod.__version__}")
    except Exception as e:  # noqa
        ok = False
        print(f"{name:11s}: [MISSING] -> run pip install -r requirements.txt again ({e})")
if not ok:
    sys.exit(1)

import numpy as np                                     # noqa: E402
from sklearn.neural_network import MLPClassifier       # noqa: E402
import config as C                                     # noqa: E402
from common import setup                               # noqa: E402
from impairments import sample_errors, sample_faults, build_weights  # noqa: E402
from measure import amplitude_features                 # noqa: E402

env = setup()
print(f"\nArray setting ARRAY = {C.ARRAY}: {C.NX}x{C.NY} = {env['N']} elements, M = {env['M']} measurement directions, up to {C.N_STATES_MAX} states")
print(f"Output folders: {os.path.basename(C.RES_DIR)}, {os.path.basename(C.FIG_DIR)}")

print("\nSpeed benchmark (used to estimate run time of the later scripts)")
# The benchmark always uses an 8x8-size problem regardless of ARRAY (to compare with the reference value)
from array_model import element_positions, steering_matrix, uv_grid, diversity_codes  # noqa: E402
pos8 = element_positions(8, 8)
A8 = steering_matrix(uv_grid(0.15), pos8)
codes8 = diversity_codes(n_elem=64)
rng = np.random.default_rng(0)
t0 = time.time()
B = 10000
amp, ph = sample_errors(rng, B, 64)
ft, sp = sample_faults(rng, B, 64, max_faults=4)
W = build_weights(np.ones(64), amp, ph, ft, sp, codes8[:3])
X = amplitude_features(W, A8, rng, 64.0)
t_gen = time.time() - t0
print(f"  generate 10k samples: {t_gen:.1f} s   (feature shape {X.shape})")

t0 = time.time()
m = MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=3, random_state=0)
import warnings                                        # noqa: E402
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m.fit(X, (ft > 0).astype(int))
t_fit = time.time() - t0
print(f"  train MLP (256x256) x3: {t_fit:.1f} s")

ratio = (t_gen / 0.5 + t_fit / 0.6) / 2
print(f"\n  Speed relative to the reference machine (2-core cloud): about {ratio:.1f}x the time")
print("  (1.0 = same as the times quoted in the docs, 2.0 = twice as long)")
full_min = {"8x8": 15, "16x16": 120}[C.ARRAY]
print(f"  -> estimated total time for {C.ARRAY} (s01-s07): about {full_min * ratio:.0f} min")
print("\n[OK] Installation check done")
