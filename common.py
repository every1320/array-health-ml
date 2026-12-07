# -*- coding: utf-8 -*-
"""
common.py - shared setup, plot style and result-saving helpers used by the scripts
"""
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")                 # save to file only, no window
import matplotlib.pyplot as plt
import config as C
from array_model import (element_positions, steering_matrix, uv_grid,
                         diversity_codes, operating_tapers)
from measure import reference_peak

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})


def setup():
    """Prepare the array and measurement setup in one call.
    Measurements (diagnosis and calibration) are assumed to be taken in uniform-amplitude mode with all attenuators at maximum.
    (With the taper applied, edge-element signals are small and get buried in noise.)"""
    pos = element_positions()
    N = len(pos)
    uv = uv_grid()
    A = steering_matrix(uv, pos)
    a_bore = steering_matrix(np.zeros((1, 2)), pos)[0]
    t_meas = np.ones(N)                               # measurement mode: uniform amplitude
    ref = reference_peak(a_bore[None, :], t_meas)
    return dict(pos=pos, N=N, uv=uv, M=len(uv), A=A, a_bore=a_bore,
                t_meas=t_meas, tapers=operating_tapers(), t_op=operating_tapers()[C.OP_TAPER], ref=ref,
                codes=diversity_codes())


def savefig(fig, name):
    path = os.path.join(C.FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)     # keep titles and axis labels from being clipped
    plt.close(fig)
    print(f"  figure saved: {os.path.basename(C.FIG_DIR)}/{name}")


def save_json(obj, name):
    path = os.path.join(C.RES_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"  result saved: {os.path.basename(C.RES_DIR)}/{name}")


def load_json(name):
    path = os.path.join(C.RES_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t0


def diag_metrics(P, Y):
    """Element-level precision, recall and F1; array-level exact-match rate."""
    P = P.astype(bool)
    Y = Y.astype(bool)
    tp = np.sum(P & Y)
    prec = tp / max(P.sum(), 1)
    rec = tp / max(Y.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    exact = float(np.mean(np.all(P == Y, axis=1)))
    return dict(precision=round(float(prec), 4), recall=round(float(rec), 4),
                f1=round(float(f1), 4), exact=round(exact, 4))


def element_map(ax, values, title, cmap="viridis", vmin=None, vmax=None, marks=None):
    """Element-layout map. marks: {element index: label}"""
    img = np.asarray(values, float).reshape(C.NY, C.NX)
    im = ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(C.NX))
    ax.set_yticks(range(C.NY))
    ax.grid(False)
    if marks:
        for n, s in marks.items():
            ax.text(n % C.NX, n // C.NX, s, ha="center", va="center",
                    color="w", fontsize=8, fontweight="bold")
    return im


FAULT_COLORS = {0: "#D9D9D9", 1: "#000000", 2: "#F28E2B", 3: "#D62728"}   # ok, dead, weak, stuck
FAULT_TEXT = {1: "D", 2: "W", 3: "S"}


def fault_map(ax, ftype, title):
    """Element-layout map coloured by fault type (so stuck elements with normal amplitude are visible too)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    img = np.asarray(ftype, int).reshape(C.NY, C.NX)
    ax.imshow(img, origin="lower", cmap=ListedColormap([FAULT_COLORS[k] for k in range(4)]), vmin=-0.5, vmax=3.5)
    ax.set_title(title, fontsize=9)
    step = 1 if C.NX <= 8 else 3
    ax.set_xticks(range(0, C.NX, step))
    ax.set_yticks(range(0, C.NY, step))
    ax.grid(False)
    for n in np.flatnonzero(img.ravel()):
        ax.text(n % C.NX, n // C.NX, FAULT_TEXT[int(img.ravel()[n])], ha="center", va="center",
                color="w", fontsize=8 if C.NX <= 8 else 6, fontweight="bold")
    ax.legend(handles=[Patch(color=FAULT_COLORS[k], label=l) for k, l in
                       [(0, "ok"), (1, "dead"), (2, "weak -6 dB"), (3, "stuck phase")]],
              fontsize=6.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)


def plot_learning_curve(lc):
    """Week-4 learning curve. Log x axis, but tick labels only at the actual training sizes (2k, 5k ...)."""
    from matplotlib.ticker import NullFormatter
    n = [r["n_train"] for r in lc]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.semilogx(n, [r["f1"] for r in lc], "o-", label="element F1")
    ax.semilogx(n, [r["exact"] for r in lc], "s-", label="array exact match")
    ax.set_xticks(n)
    ax.set_xticklabels([f"{v // 1000}k" if v >= 1000 else str(v) for v in n])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("number of simulated training arrays")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    savefig(fig, "w4_learning_curve.png")

