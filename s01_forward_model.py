# -*- coding: utf-8 -*-
"""
s01_forward_model.py - week 1: forward model + "how much do faults damage the pattern"

Two operating patterns are compared (config.OP_TAPER, COMPARE_TAYLOR).
  - Uniform amplitude (default): every element at the same level. SLL about -13 dB, maximum gain
  - Taylor -30 dB (comparison): weaker edge elements. SLL -30 dB, at the cost of 1.4 dB gain and ~26% wider beam
1) Ideal pattern vs pattern with 3 faults (one each of dead, weak, stuck)
2) Monte Carlo: SLL rise and gain loss for 0-9.4% dead elements (0-6 on 8x8), 200 trials each

Run:  python s01_forward_model.py      (8x8: ~10 s, 16x16: ~1 min)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
from common import setup, savefig, save_json, fault_map
from array_model import (steering_matrix, fine_uv, main_lobe_box, sll_and_gain, pattern_db,
                         example_elements, TAPER_LABEL)
from impairments import build_weights

env = setup()
N, tapers = env["N"], env["tapers"]
uvf = fine_uv()
Af = steering_matrix(uvf, env["pos"])
u = np.linspace(-1, 1, 801)
Ac = steering_matrix(np.stack([u, np.zeros_like(u)], 1), env["pos"])

# three example faults (same relative positions for any array size)
e_d, e_w, e_s = example_elements([(3/7, 2/7), (4/7, 4/7), (4/7, 5/7)])   # elements 19, 36, 44 on 8x8
ftype = np.zeros((1, N), np.int8)
stuck_ph = np.zeros((1, N))
for n, k in {e_d: 1, e_w: 2, e_s: 3}.items():
    ftype[0, n] = k
stuck_ph[0, e_s] = np.deg2rad(180)
one, zero = np.ones((1, N)), np.zeros((1, N))

info, deg = {}, {}
rng = np.random.default_rng(C.SEED)
trials = 50 if C.FAST else 200
counts = [int(round(i * N / 64)) for i in range(7)]          # 8x8: 0-6, 16x16: 0-24 (same fractions)
for name, t in tapers.items():
    rn = main_lobe_box(t, env["pos"])
    ref_op = np.abs(env["a_bore"] @ t)
    sll0, _ = sll_and_gain(t, Af, uvf, rn, ref_op)
    w_bad = build_weights(t, one, zero, ftype, stuck_ph, env["codes"][:1])[0, 0]
    sll1, g1 = sll_and_gain(w_bad, Af, uvf, rn, ref_op)
    info[name] = dict(t=t, rn=rn, ref=ref_op, sll0=sll0, sll1=sll1, g1=g1, w_bad=w_bad)
    print(f"[{C.ARRAY}] {TAPER_LABEL[name]:14s}: ideal SLL {sll0:6.1f} dB (first null u = {rn[0]:.3f}) | "
          f"3 faults (dead/weak/stuck) SLL {sll1:6.1f} dB, gain {g1:+.2f} dB")
    rows = []
    for nd in counts:
        s_list, g_list = [], []
        for _ in range(trials):
            w = t.copy()
            if nd:
                w[rng.choice(N, nd, replace=False)] = 0
            s, g = sll_and_gain(w, Af, uvf, rn, ref_op)
            s_list.append(s)
            g_list.append(g)
        s_arr, g_arr = np.array(s_list), np.array(g_list)
        rows.append(dict(taper=name, n_dead=nd, pct=round(100 * nd / N, 1),
                         sll_mean=round(s_arr.mean(), 2), sll_worst10=round(np.percentile(s_arr, 90), 2),
                         gain_mean=round(g_arr.mean(), 2)))
    deg[name] = rows

print(f"\n  SLL mean / worst 10% / gain vs number of dead elements (Monte Carlo, {trials} trials each)")
for i, nd in enumerate(counts):
    line = f"  dead {nd:2d} ({100*nd/N:4.1f}%)"
    for name in tapers:
        r = deg[name][i]
        line += f" | {TAPER_LABEL[name]}: {r['sll_mean']:6.1f} / {r['sll_worst10']:6.1f} dB, {r['gain_mean']:+.2f} dB"
    print(line)
pd.DataFrame([r for v in deg.values() for r in v]).to_csv(f"{C.RES_DIR}/w1_degradation.csv", index=False)

# ---------------- Figure 1: patterns ----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.35, 2.4]})
fault_map(ax[0], ftype[0], "Faulty elements (D/W/S)")
colors = {"uniform": "C0", "taylor": "C2"}
for name, d in info.items():
    ax[1].plot(u, pattern_db(Ac @ d["t"], d["ref"]), color=colors[name], lw=1.4,
               label=f"{TAPER_LABEL[name]} healthy (SLL {d['sll0']:.1f} dB)")
    ax[1].plot(u, pattern_db(Ac @ d["w_bad"], d["ref"]), color=colors[name], lw=1, ls="--",
               label=f"{TAPER_LABEL[name]} 3 faults (SLL {d['sll1']:.1f} dB)")
ax[1].set_ylim(-60, 2)
ax[1].set_xlabel("u = sin(theta)  (v = 0 cut)")
ax[1].set_ylabel("dB")
ax[1].set_title("v = 0 cut: healthy (solid) vs 3 faults (dashed)", fontsize=9)
ax[1].legend(fontsize=7)
savefig(fig, "w1_patterns.png")

# ---------------- Figure 2: Monte Carlo ----------------
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
for name, rows in deg.items():
    df = pd.DataFrame(rows)
    ax[0].plot(df.n_dead, df.sll_mean, "o-", color=colors[name], label=f"{TAPER_LABEL[name]} mean")
    ax[0].plot(df.n_dead, df.sll_worst10, "s--", color=colors[name], label=f"{TAPER_LABEL[name]} worst 10%")
    ax[1].plot(df.n_dead, df.gain_mean, "o-", color=colors[name], label=TAPER_LABEL[name])
ax[0].set_xlabel(f"number of dead elements (of {N})")
ax[0].set_ylabel("peak SLL [dB]")
ax[0].legend(fontsize=7)
ax[1].set_xlabel(f"number of dead elements (of {N})")
ax[1].set_ylabel("boresight gain change [dB]")
ax[1].legend(fontsize=7)
savefig(fig, "w1_degradation.png")

P = C.OP_TAPER
save_json(dict(op_taper=P, sll_healthy=round(info[P]["sll0"], 3), sll_3faults=round(info[P]["sll1"], 3),
               degradation=deg[P],
               by_taper={k: dict(sll_healthy=round(v["sll0"], 3), sll_3faults=round(v["sll1"], 3),
                                 gain_3faults=round(v["g1"], 3), first_null_u=round(float(v["rn"][0]), 4),
                                 degradation=deg[k]) for k, v in info.items()}),
          "w1_summary.json")
print("\n[OK] Week 1 done")
