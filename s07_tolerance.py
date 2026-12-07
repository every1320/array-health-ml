# -*- coding: utf-8 -*-
"""
s07_tolerance.py - allowable failure-rate analysis: "how many TRMs can fail before the array is out of spec?"

Monte Carlo: increase the number of faulty elements k from 0; for each k build hundreds of arrays with faults at random
             positions and compute the SLL and beam-peak gain of the operating pattern.
  - Amplitude taper: uniform (default) / Taylor -30 dB (comparison)   <- config.OP_TAPER, COMPARE_TAYLOR
  - Fault type     : dead only / mixed (dead:weak:stuck = 6:2:2)
  - Beam direction : broadside (0°) / steered 30°
  - Manufacturing spread (0.5 dB amplitude, 5° phase) is always included; an ideal array without spread is computed for comparison
Spec: pass only if SLL <= (per-taper value) AND gain loss >= --gain.
Decision: the largest fault count for which at least conf (default 90%) of arrays pass = allowable fault count.
          The limiting condition (SLL / gain) is reported as well.
Check: the random-error theory (mean error-sidelobe floor) is plotted next to the simulation as a physics sanity check

Run:  python s07_tolerance.py
       python s07_tolerance.py --gain -0.5 --sll-uniform -12 --sll-taylor -27 --conf 0.95
       8x8: ~20 s, 16x16: ~2 min.  Runs standalone, without results from the other weeks.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
from common import setup, savefig, save_json
from array_model import (steering_matrix, fine_uv, main_lobe_box, steer_phase, quantize_phase, TAPER_LABEL)
from impairments import sample_errors, sample_faults, build_weights

ap = argparse.ArgumentParser()
ap.add_argument("--sll-uniform", type=float, default=C.TOL_SPEC_SLL_DB["uniform"], help="SLL spec for the uniform array [dB]")
ap.add_argument("--sll-taylor", type=float, default=C.TOL_SPEC_SLL_DB["taylor"], help="SLL spec for the Taylor array [dB]")
ap.add_argument("--gain", type=float, default=C.TOL_SPEC_GAIN_DB, help="beam-peak gain-loss spec [dB], e.g. -1")
ap.add_argument("--conf", type=float, default=C.TOL_CONFIDENCE, help="fraction of arrays that must pass, e.g. 0.9")
ap.add_argument("--trials", type=int, default=C.TOL_TRIALS)
args = ap.parse_args()
SPEC_SLL = {"uniform": args.sll_uniform, "taylor": args.sll_taylor}

env = setup()
N, pos = env["N"], env["pos"]
uvf = fine_uv(121 if C.NX <= 8 else 161)
Af = steering_matrix(uvf, pos)
EPf = np.maximum(np.abs(Af[:, 0]), 1e-6)                        # element-pattern magnitude |EP(θ)|
Aaf = Af / EPf[:, None]                                         # array factor without element pattern (for the theory check)
step = max(1, N // 128)                                         # 8x8: step 1, 16x16: step 2
k_max = int(np.ceil(N * C.TOL_MAX_PCT / 100))
ks = list(range(0, k_max + 1, step))
cases = [("dead only", {"dead": 1.0}, True, C.TOL_STEER_DEG),
         ("mixed", C.FAULT_TYPES, True, C.TOL_STEER_DEG),
         ("dead, no mfg error", {"dead": 1.0}, False, (0,))]   # what if there were no manufacturing spread? (error-budget comparison)
rng = np.random.default_rng(C.SEED + 7)
print(f"[{C.ARRAY}] Allowable failure rate: at least {args.conf*100:.0f}% of arrays must meet [SLL spec AND gain ≥ {args.gain} dB]")
print(f"  SLL spec: uniform {args.sll_uniform} dB, Taylor {args.sll_taylor} dB | "
      f"{ks[0]}-{ks[-1]} faults (step {step}), {args.trials} arrays per case, manufacturing spread included\n")


def theory_floor_db(p, t, with_err=True):
    """Mean error-sidelobe floor from random faults and errors (relative to peak, array factor only).
    ⟨|ΔAF|²⟩ ≈ [p + (1-p)(σa²+σφ²)]·Σt²,  peak ≈ (1-p)·Σt
    Note: this is the mean floor. The actual peak SLL is higher, since the floor adds to the design sidelobes and the worst direction is taken."""
    sa = np.log(10) / 20 * C.AMP_ERR_DB if with_err else 0.0
    sp = np.deg2rad(C.PHASE_ERR_DIAG_DEG) if with_err else 0.0
    num = (p + (1 - p) * (sa**2 + sp**2)) * np.sum(t**2)
    return 10 * np.log10(num / ((1 - p) * np.sum(t))**2) if num > 0 else float("nan")


rows, summary = [], []
for taper, t in env["tapers"].items():
    box = main_lobe_box(t, pos)
    for tname, probs, with_err, steers in cases:
        for th in steers:
            st_ph, (u0, v0) = steer_phase(th, 0.0, pos)
            main = (np.abs(uvf[:, 0] - u0) <= box[0]) & (np.abs(uvf[:, 1] - v0) <= box[1])
            a0 = steering_matrix(np.array([[u0, v0]]), pos)[0]
            w_ideal = t * np.exp(1j * quantize_phase(st_ph))
            ref = np.abs(a0 @ w_ideal)
            a0_af = a0 / np.abs(a0[0])
            allowed, blocker = None, None
            for k in ks:
                B = args.trials
                if with_err:
                    amp, ph = sample_errors(rng, B, N, phase_deg=C.PHASE_ERR_DIAG_DEG)
                else:
                    amp, ph = np.ones((B, N)), np.zeros((B, N))
                ft, sp = sample_faults(rng, B, N, max_faults=k, min_faults=k, probs=probs)
                W = build_weights(t, amp, ph, ft, sp, np.zeros((1, N)), steer=st_ph)[:, 0, :]   # (B,N)
                E = np.abs(Af @ W.T)                                                      # (Mf,B)
                peak = E[main].max(axis=0)
                sll = 20 * np.log10(E[~main].max(axis=0) / peak)
                gain = 20 * np.log10(peak / ref)
                pk_af = np.abs(W @ a0_af)
                dW = W - np.outer(pk_af / np.abs(a0_af @ w_ideal), w_ideal)
                pw = np.mean(np.abs(Aaf[~main] @ dW.T) ** 2) / np.mean(pk_af ** 2)
                ok_s = sll <= SPEC_SLL[taper]
                ok_g = gain >= args.gain
                ok = float(np.mean(ok_s & ok_g))
                rows.append(dict(taper=taper, fault_type=tname, steer_deg=th, n_faults=k, pct=round(100 * k / N, 2),
                                 sll_mean=round(float(sll.mean()), 2), sll_p90=round(float(np.percentile(sll, 90)), 2),
                                 gain_mean=round(float(gain.mean()), 2), gain_p10=round(float(np.percentile(gain, 10)), 2),
                                 pass_sll=round(float(ok_s.mean()), 3), pass_gain=round(float(ok_g.mean()), 3),
                                 pass_rate=round(ok, 3),
                                 theory_floor=round(float(theory_floor_db(k / N, t, with_err)), 2),
                                 sim_floor=round(float(10 * np.log10(pw)), 2) if pw > 1e-12 else float("nan")))
                if ok >= args.conf and (allowed is None and k == 0 or allowed == k - step):
                    allowed = k                                   # last k that passes continuously from 0
                elif blocker is None and (allowed is not None or k == 0):
                    blocker = "SLL" if ok_s.mean() < args.conf else "gain"     # reason for the first failure
            summary.append(dict(taper=taper, fault_type=tname, steer_deg=th, allowed_faults=allowed,
                                allowed_pct=None if allowed is None else round(100 * allowed / N, 1),
                                limited_by=blocker))
            txt = f"{allowed} ({100*allowed/N:.1f}%)" if allowed is not None else "none (fails even with 0 faults)"
            print(f"  {TAPER_LABEL[taper]:14s} {tname:19s} / steer {th:2d}°: allowed {txt:16s} | limited by: {blocker or '-'}")
    print()

df = pd.DataFrame(rows)
df.to_csv(f"{C.RES_DIR}/w7_tolerance.csv", index=False)

# ---------------- Figure 1: this array ----------------
styles = {("dead only", 0): "o-", ("dead only", 30): "o--", ("mixed", 0): "s-", ("mixed", 30): "s--",
          ("dead, no mfg error", 0): "^:"}
tp = list(env["tapers"])
fig, ax = plt.subplots(1, len(tp) + 1, figsize=(5 * (len(tp) + 1), 3.8))
for i, taper in enumerate(tp):
    d_t = df[df.taper == taper]
    for (tn, th), d in d_t.groupby(["fault_type", "steer_deg"]):
        ax[i].plot(d.pct, d.sll_p90, styles[(tn, th)], ms=3.5, label=f"{tn}, steer {th} (worst 10%)")
        ax[-1].plot(d.pct, d.gain_mean, styles[(tn, th)], ms=3, color="C0" if taper == "uniform" else "C2", alpha=0.8,
                    label=f"{TAPER_LABEL[taper]}: {tn}, {th}")
    d0 = d_t[(d_t.fault_type == "dead only") & (d_t.steer_deg == 0)]
    ax[i].plot(d0.pct, d0.theory_floor, "k-", lw=0.8, label="mean error floor: theory")
    ax[i].plot(d0.pct, d0.sim_floor, "kx", ms=5, label="mean error floor: simulation")
    ax[i].axhline(SPEC_SLL[taper], color="red", lw=1, label=f"SLL spec {SPEC_SLL[taper]} dB")
    ax[i].set_xlabel(f"faulty elements [% of {N}]")
    ax[i].set_ylabel("peak SLL [dB]")
    ax[i].set_title(f"{C.ARRAY}, {TAPER_LABEL[taper]}: SLL vs failure rate", fontsize=9)
    ax[i].legend(fontsize=6)
ax[-1].axhline(args.gain, color="red", lw=1, label=f"gain spec {args.gain} dB")
ax[-1].set_xlabel(f"faulty elements [% of {N}]")
ax[-1].set_ylabel("beam peak gain change [dB]")
ax[-1].set_title("Gain vs failure rate (both tapers)", fontsize=9)
ax[-1].legend(fontsize=5.5, ncol=1)
savefig(fig, "w7_tolerance.png")

# ---------------- Figure 2: both arrays (if both have results) ----------------
others = {"8x8": os.path.join(C.ROOT, "results", "w7_tolerance.csv"),
          "16x16": os.path.join(C.ROOT, "results_16x16", "w7_tolerance.csv")}
have = {k: pd.read_csv(p) for k, p in others.items() if os.path.exists(p)}
if len(have) == 2 and all("taper" in d for d in have.values()):
    tps = [x for x in ("uniform", "taylor") if all((d.taper == x).any() for d in have.values())]
    fig, ax = plt.subplots(1, len(tps), figsize=(5.2 * len(tps), 3.8), squeeze=False)
    for i, taper in enumerate(tps):
        for name, d in have.items():
            d = d[(d.taper == taper) & (d.fault_type == "dead only") & (d.steer_deg == 0)]
            ax[0, i].plot(d.pct, d.sll_p90, "o-", ms=3.5, label=f"{name}: simulation (worst 10%)")
            ax[0, i].plot(d.pct, d.theory_floor, ":", lw=1.2, label=f"{name}: theory mean floor")
        ax[0, i].axhline(SPEC_SLL[taper], color="red", lw=1, label=f"spec {SPEC_SLL[taper]} dB")
        ax[0, i].set_xlabel("faulty (dead) elements [%]")
        ax[0, i].set_ylabel("peak SLL [dB]")
        ax[0, i].set_title(f"{TAPER_LABEL[taper]}: 8x8 vs 16x16 (broadside)", fontsize=9)
        ax[0, i].legend(fontsize=6.5)
    savefig(fig, "w7_compare_arrays.png")

save_json(dict(array=C.ARRAY, op_taper=C.OP_TAPER, spec_sll_db=SPEC_SLL, spec_gain_db=args.gain,
               confidence=args.conf, trials=args.trials, allowed=summary), "w7_summary.json")

# add lines to summary.md (replace if already present)
sm = os.path.join(C.RES_DIR, "summary.md")
LBL = {"uniform": "uniform", "taylor": "Taylor -30 dB"}
fmt = lambda s: ("none" if s["allowed_faults"] is None else f"{s['allowed_faults']} ({s['allowed_pct']}%)") + \
    (f", {s['limited_by']}-limited" if s["limited_by"] else "")  # noqa: E731
new = []
for taper in env["tapers"]:
    dd = [s for s in summary if s["taper"] == taper and s["fault_type"] == "dead only" and s["steer_deg"] == 0][0]
    mx = [s for s in summary if s["taper"] == taper and s["fault_type"] == "mixed" and s["steer_deg"] == 30][0]
    new.append(f"- Fault tolerance ({LBL[taper]}, SLL ≤ {SPEC_SLL[taper]} dB & gain ≥ {args.gain} dB, {args.conf*100:.0f}% of arrays): "
               f"dead/broadside {fmt(dd)} / mixed/30° steer {fmt(mx)}")
lines = open(sm, encoding="utf-8").read().splitlines() if os.path.exists(sm) else [f"# Results summary - {C.ARRAY} array", ""]
lines = [ln for ln in lines if not ln.startswith("- Fault tolerance")] + new
with open(sm, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(new))
print(f"  summary updated: {os.path.basename(C.RES_DIR)}/summary.md")
print("\n[OK] Allowable failure-rate analysis done")
