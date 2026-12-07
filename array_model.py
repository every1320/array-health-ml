# -*- coding: utf-8 -*-
"""
array_model.py - forward (physics) model of a planar phased array

  E(u,v) = EP(θ) · Σ_n w_n · exp( j2π (x_n u + y_n v) )

  u = sinθ cosφ, v = sinθ sinφ, x_n, y_n = element positions in wavelengths.
  Mutual coupling is simplified by assuming every element has the same element pattern EP.
  (An embedded element pattern from an EM solver can be supplied via data/eep.csv.)
"""
import os
import numpy as np
from scipy.signal.windows import taylor
import config as C


def element_positions(nx=C.NX, ny=C.NY, d=C.D):
    """Element positions (N,2) [λ]. Index n = iy*nx + ix (row by row from the bottom-left)."""
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    x = (ix.ravel() - (nx - 1) / 2) * d
    y = (iy.ravel() - (ny - 1) / 2) * d
    return np.stack([x, y], axis=1)


def taylor_weights(nx=C.NX, ny=C.NY, sll=C.TAPER_SLL_DB, nbar=C.TAPER_NBAR):
    """Separable Taylor amplitude weights (N,), max = 1."""
    wx = taylor(nx, nbar=nbar, sll=sll, norm=False)
    wy = taylor(ny, nbar=nbar, sll=sll, norm=False)
    w = np.outer(wy, wx).ravel()
    return w / w.max()


def operating_tapers():
    """Amplitude distributions used for performance evaluation. First = default (config.OP_TAPER), rest = comparison."""
    t = {"uniform": np.ones(C.NX * C.NY), "taylor": taylor_weights()}
    order = [C.OP_TAPER] + [k for k in ("uniform", "taylor") if k != C.OP_TAPER and C.COMPARE_TAYLOR]
    return {k: t[k] for k in order}


TAPER_LABEL = {"uniform": "uniform", "taylor": "Taylor -30 dB"}


def uv_grid(step=C.UV_STEP, rmax=C.UV_RMAX):
    """Measurement directions: points of a uniform uv grid inside the visible region (√(u²+v²) ≤ rmax), (M,2)."""
    g = np.arange(-1.0, 1.0 + 1e-9, step)
    u, v = np.meshgrid(g, g)
    u, v = u.ravel(), v.ravel()
    keep = np.sqrt(u**2 + v**2) <= rmax + 1e-9
    return np.stack([u[keep], v[keep]], axis=1)


def fine_uv(n=None, rmax=0.999):
    """Dense grid for pattern plots and SLL evaluation (default size: config.FINE_GRID per array size)."""
    g = np.linspace(-1, 1, n or C.FINE_GRID)
    u, v = np.meshgrid(g, g)
    u, v = u.ravel(), v.ravel()
    keep = np.sqrt(u**2 + v**2) <= rmax
    return np.stack([u[keep], v[keep]], axis=1)


_EEP_CACHE = {}


def element_pattern(uv, q=C.ELEM_Q):
    """Element field pattern. Uses data/eep.csv if present, otherwise cos(θ)^q.
    eep.csv format: header theta_deg,gain_db  (θ = 0..90°, a φ-averaged cut is enough)"""
    cos_t = np.sqrt(np.clip(1.0 - uv[:, 0]**2 - uv[:, 1]**2, 0.0, 1.0))
    if C.USE_EEP and os.path.exists(C.EEP_CSV):
        if "tab" not in _EEP_CACHE:
            d = np.genfromtxt(C.EEP_CSV, delimiter=",", names=True)
            th, g = d["theta_deg"], d["gain_db"]
            _EEP_CACHE["tab"] = (th, 10 ** ((g - g.max()) / 20))      # field normalized to its peak
        th, e = _EEP_CACHE["tab"]
        return np.interp(np.rad2deg(np.arccos(cos_t)), th, e)
    return cos_t**q


def steering_matrix(uv, pos=None, q=C.ELEM_Q):
    """A[m,n] = EP(θ_m)·exp(j2π(x_n u_m + y_n v_m)),  E = A @ w"""
    if pos is None:
        pos = element_positions()
    phase = 2 * np.pi * (uv @ pos.T)
    return element_pattern(uv, q)[:, None] * np.exp(1j * phase)


def quantize_phase(ph_rad, bits=C.PHASE_BITS):
    """Quantize phase to the phase-shifter LSB."""
    lsb = 2 * np.pi / 2**bits
    return np.round(ph_rad / lsb) * lsb


def diversity_codes(n_states=C.N_STATES_MAX, n_elem=C.NX * C.NY,
                    bits=C.PHASE_BITS, seed=C.CODE_SEED):
    """Phase-diversity codes (n_states, N) [rad].
    State 0 = all 0° (broadside beam); states 1.. = fixed random phase codes applied by the phase shifters.
    They are random but seeded, so the codes are known to the measurement."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 2**bits, size=(n_states, n_elem)) * (2 * np.pi / 2**bits)
    codes[0] = 0.0
    return codes


def mirror_index(nx=C.NX, ny=C.NY):
    """Index of the point-symmetric (180°-rotated) element. Used for the twin-ambiguity demo."""
    n = np.arange(nx * ny)
    ix, iy = n % nx, n // nx
    return (ny - 1 - iy) * nx + (nx - 1 - ix)


def pattern_db(E, ref=None):
    mag = np.abs(E)
    ref = mag.max() if ref is None else ref
    return 20 * np.log10(np.maximum(mag / ref, 1e-6))


def sll_and_gain(w, A_fine, uv_fine, r_main, ref_peak, center=(0.0, 0.0)):
    """SLL [dB, relative to its own peak] and beam-peak gain change [dB, relative to ref_peak].
    The main lobe of a separable array is box-shaped, so the sidelobe region is |Δu| > first null (u axis)
    or |Δv| > first null (v axis) around the beam centre. r_main: one number (same for both axes) or (u null, v null).
    center: steering direction (u0, v0). In u-v space the main-lobe width does not change with steering."""
    ru, rv = (r_main, r_main) if np.isscalar(r_main) else r_main
    E = np.abs(A_fine @ w)
    du = np.abs(uv_fine[:, 0] - center[0])
    dv = np.abs(uv_fine[:, 1] - center[1])
    main = (du <= ru) & (dv <= rv)
    peak = E[main].max()
    side = E[~main].max()
    return 20 * np.log10(side / peak), 20 * np.log10(peak / ref_peak)


def first_null_radius(w, pos=None, axis=0):
    """First-null position of the broadside beam (axis=0: u, 1: v). Defines the excluded main-lobe region."""
    u = np.linspace(0, 1, 4001)
    uv = np.zeros((len(u), 2))
    uv[:, axis] = u
    E = np.abs(steering_matrix(uv, pos) @ w)
    for i in range(1, len(u) - 1):
        if E[i] < E[i - 1] and E[i] <= E[i + 1] and E[i] < 0.05 * E.max():
            return u[i]
    return 0.3


def main_lobe_box(w, pos=None):
    """(first null along u, first null along v)"""
    return (first_null_radius(w, pos, 0), first_null_radius(w, pos, 1))


def steer_phase(theta_deg, phi_deg=0.0, pos=None):
    """Per-element phase [rad] that steers the beam to (θ, φ), and that direction's (u0, v0)."""
    if pos is None:
        pos = element_positions()
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    u0, v0 = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)
    return -2 * np.pi * (pos[:, 0] * u0 + pos[:, 1] * v0), (u0, v0)


def example_elements(fracs):
    """Element indices at the same relative positions for any array size. fracs: [(x fraction, y fraction), ...] in 0..1"""
    out = []
    for fx, fy in fracs:
        ix = int(round(fx * (C.NX - 1)))
        iy = int(round(fy * (C.NY - 1)))
        out.append(iy * C.NX + ix)
    return out
