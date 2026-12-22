# -*- coding: utf-8 -*-
"""
baselines.py - conventional methods that the AI is compared against

1) backprojection_diagnosis : complex (amplitude+phase) far-field measurement -> least-squares inversion -> per-element decision
                               (needs an expensive phase-capable measurement such as a near-field scanner)
2) greedy_diagnosis         : amplitude-only measurement + physics model; greedy search that tries fault hypotheses one at a time
3) rev_calibration          : REV (Rotating Element Electric-field Vector) calibration
                               [Mano & Katagi, 1982] rotate one element's phase at a time and measure broadside power
4) gauss_newton_calibration : amplitude-only measurement + physics-model nonlinear least squares (joint phase/amplitude estimate)
                               (multistart_calibration: the same from several starting points)
5) robust_ls_weights        : amplitude-only diagnosis - all element weights by robust least squares, then a threshold (s08)
"""
import numpy as np
from scipy.optimize import least_squares
import config as C
from array_model import quantize_phase


# ------------------------------------------------------------------
# 1) Complex-measurement inversion (upper-bound baseline when phase can be measured)
# ------------------------------------------------------------------
def backprojection_diagnosis(E_complex, A, taper, amp_thr=0.75, ph_thr_deg=20.0):
    """E_complex: (B,M) complex measurement in state 0.  Returns: (B,N) 0/1 decision, (B,N) recovered weight ratio."""
    w_est = np.linalg.lstsq(A, E_complex.T, rcond=None)[0].T        # (B,N)
    r = w_est / taper[None, :]
    r = r / np.median(r.real, axis=1, keepdims=True)                  # remove common gain and phase
    bad = (np.abs(r) < amp_thr) | (np.abs(np.angle(r, deg=True)) > ph_thr_deg)
    return bad.astype(np.int8), r


# ------------------------------------------------------------------
# 2) Model-based greedy search from amplitude only
# ------------------------------------------------------------------
def greedy_diagnosis(y, A, codes, taper, ref_peak, tau=0.05, max_steps=6):
    """y: (K*M,) amplitude measurement (normalized).  Returns: (N,) 0/1 decision.

    At each step, exhaustively evaluate 'which element, changed to which fault, best fits the measurement',
    and accept it only if the residual drops by at least the fraction tau.
    """
    K = codes.shape[0]
    M, N = A.shape
    y = y.reshape(K, M)
    cmd = quantize_phase(codes)
    W = taper[None, :] * np.exp(1j * cmd)                  # current hypothesis (K,N)
    E = (A @ W.T).T / ref_peak                              # (K,M)
    An = A / ref_peak                                       # (M,N)
    L = 2**C.PHASE_BITS
    stuck_ph = np.arange(1, L) * (2 * np.pi / L)
    # new weights per hypothesis (N, H, K): dead, weak, stuck x 63
    H = 2 + len(stuck_ph)
    newW = np.zeros((N, H, K), dtype=complex)
    newW[:, 1, :] = (W * 10 ** (C.WEAK_DB / 20)).T
    newW[:, 2:, :] = taper[:, None, None] * np.exp(1j * stuck_ph)[None, :, None]
    alive = np.ones(N, dtype=bool)
    res = np.sum((np.abs(E) - y) ** 2)
    pred = np.zeros(N, dtype=np.int8)
    # process elements in chunks so large arrays do not run out of memory (about 50 MB or less per chunk)
    chunk = max(1, int(3e6 // (H * K * M)))
    for _ in range(max_steps):
        dW = newW - W.T[:, None, :]                         # (N,H,K)
        r = np.full((N, H), np.inf)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            # E_cand[n,h,k,m] = E[k,m] + A[m,n]*dW[n,h,k]
            Ec = E[None, None, :, :] + An.T[s:e, None, None, :] * dW[s:e, :, :, None]
            r[s:e] = np.sum((np.abs(Ec) - y[None, None]) ** 2, axis=(2, 3))
        r[~alive] = np.inf
        n, h = np.unravel_index(np.argmin(r), r.shape)
        if (res - r[n, h]) / res < tau:
            break
        E = E + An[:, n][None, :] * dW[n, h][:, None]
        W[:, n] = newW[n, h]
        res = r[n, h]
        alive[n] = False
        pred[n] = 1
    return pred


# ------------------------------------------------------------------
# 3) REV calibration
# ------------------------------------------------------------------
def rev_calibration(w_true, a_bore, rng, ref_peak, n_steps=8, snr_db=C.SNR_DB):
    """w_true: (N,) actual element weights (state 0),  a_bore: (N,) broadside steering vector.
    Step element n's phase through Δ_p (p=0..n_steps-1) and measure broadside power |E|² (N*n_steps measurements in total).
    Returns: relative phase estimate per element [rad] (N,), relative amplitude (N,)
    """
    delta = quantize_phase(np.arange(n_steps) * 2 * np.pi / n_steps)        # (P,)
    E0 = a_bore @ w_true
    contrib = a_bore * w_true                                              # (N,)
    E = E0 + contrib[:, None] * (np.exp(1j * delta)[None, :] - 1)          # (N,P)
    sigma = ref_peak * 10 ** (-snr_db / 20)
    E = E + (rng.normal(size=E.shape) + 1j * rng.normal(size=E.shape)) * sigma / np.sqrt(2)
    Pw = np.abs(E) ** 2
    # least-squares fit of P(Δ) = a + b cosΔ + c sinΔ
    G = np.stack([np.ones_like(delta), np.cos(delta), np.sin(delta)], axis=1)  # (P,3)
    coef = np.linalg.lstsq(G, Pw.T, rcond=None)[0]                          # (3,N)
    a, b, c = coef
    Bm = np.sqrt(b**2 + c**2)
    alpha = -np.arctan2(c, b)                         # arg(w) - arg(sum of the rest)
    ratio = np.clip(Bm / np.maximum(a, 1e-30), 0, 1)
    k = (1 - np.sqrt(1 - ratio**2)) / np.maximum(ratio, 1e-12)   # |w|/|rest| (smaller root)
    z = 1 + k * np.exp(1j * alpha)
    rel_phase = alpha - np.angle(z)                   # arg(w) - arg(E0)
    rel_amp = k / np.abs(z)
    return rel_phase, rel_amp


# ------------------------------------------------------------------
# 4) Amplitude-only measurement + physics-model nonlinear least squares (Gauss-Newton family)
# ------------------------------------------------------------------
def gauss_newton_calibration(y, A, codes, taper, ref_peak, init_phase=None, max_nfev=100, return_cost=False):
    """y: (K*M,) amplitude measurement.  Unknowns: per-element phase error φ_n and log-amplitude error α_n (2N total).
    Returns: φ estimate [rad] (N,), before removing the mean"""
    K = codes.shape[0]
    M, N = A.shape
    y = y.reshape(K, M)
    cmd = quantize_phase(codes)                                   # (K,N)
    base = (A / ref_peak)[None, :, :] * (taper[None, None, :] * np.exp(1j * cmd)[:, None, :])  # (K,M,N)
    x0 = np.zeros(2 * N)
    if init_phase is not None:
        x0[:N] = init_phase

    def fun_jac(x):
        g = np.exp(np.clip(x[N:], -3, 1) + 1j * x[:N])           # (N,)
        Bk = base * g[None, None, :]                              # (K,M,N)
        E = Bk.sum(axis=2)                                        # (K,M)
        mag = np.maximum(np.abs(E), 1e-12)
        s = (np.conj(E) / mag)[:, :, None]
        J_ph = np.real(s * 1j * Bk).reshape(K * M, N)
        J_am = np.real(s * Bk).reshape(K * M, N)
        return (mag - y).ravel(), np.hstack([J_ph, J_am])

    sol = least_squares(lambda x: fun_jac(x)[0], x0, jac=lambda x: fun_jac(x)[1], method="lm", max_nfev=max_nfev)
    return (sol.x[:N], sol.cost) if return_cost else sol.x[:N]


def wrap_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def phase_rms_deg(est_rad, true_rad):
    """RMS error [deg] after removing the common phase. Input (B,N) or (N,)."""
    d = np.angle(np.exp(1j * (np.atleast_2d(est_rad) - np.atleast_2d(true_rad))))
    d = d - np.angle(np.mean(np.exp(1j * d), axis=1, keepdims=True))
    d = np.angle(np.exp(1j * d))
    return np.rad2deg(np.sqrt(np.mean(d**2, axis=1)))


# ------------------------------------------------------------------
# 5) Amplitude-only diagnosis by robust least squares (stronger physics baseline)
# ------------------------------------------------------------------
def robust_ls_weights(y, A, codes, taper, ref_peak, snr_db=C.SNR_DB, n_iter=12, c=3.0):
    """Estimate every complex element weight from amplitude data only.

    Gauss-Newton on |E| with a prior that says 'healthy elements deviate only by the manufacturing spread'.
    The prior is re-weighted at each step (Cauchy-type, scale c sigma), so a few elements may deviate a lot: those are
    the faults. No training data; needs only the array model and the spread / noise levels.
    y: (K*M,).  Returns (N,) complex weights relative to the design weights.
    """
    K, N = codes.shape[0], A.shape[1]
    F = ((A / ref_peak)[None] * (taper * np.exp(1j * quantize_phase(codes)))[:, None, :]).reshape(K * A.shape[0], N)
    sa, sp = np.log(10) / 20 * C.AMP_ERR_DB, np.deg2rad(C.PHASE_ERR_DIAG_DEG)
    sn = 10 ** (-snr_db / 20) / np.sqrt(2)
    w = np.ones(N, complex)
    pa, pp = np.full(N, 1 / sa**2), np.full(N, 1 / sp**2)
    for _ in range(n_iter):
        E = F @ w
        mag = np.maximum(np.abs(E), 1e-9)
        s = (np.conj(E) / mag)[:, None] * F
        J = np.hstack([s.real, -s.imag]) / sn
        x, P = np.concatenate([w.real - 1, w.imag]), np.concatenate([pa, pp])
        dx = np.linalg.solve(J.T @ J + np.diag(P), J.T @ ((y - mag) / sn) - P * x)
        dx *= min(1.0, 1.05 / (np.abs(dx).max() + 1e-9))              # step limit
        w = w + dx[:N] + 1j * dx[N:]
        d2 = ((w.real - 1) / sa) ** 2 + (w.imag / sp) ** 2
        f = 1 / np.maximum(1.0, d2 / c**2)
        pa, pp = f / sa**2, f / sp**2
    return w


def weights_to_faults(W, amp_thr, ph_thr_deg):
    """(B,N) complex relative weights -> (B,N) 0/1 decision (common phase removed)."""
    W = np.atleast_2d(W)
    W = W * np.exp(-1j * np.angle(np.median(W.real, 1) + 1j * np.median(W.imag, 1)))[:, None]
    return ((np.abs(W) < amp_thr) | (np.abs(np.angle(W, deg=True)) > ph_thr_deg)).astype(np.int8)


def multistart_calibration(y, A, codes, taper, ref_peak, sigma_deg, rng, n_starts=8, max_nfev=100):
    """gauss_newton_calibration from several starting points (first zero, then random with the expected spread);
    the start with the smallest measurement residual wins. Returns (n_starts, N): the choice after 1, 2, ... starts."""
    N = A.shape[1]
    F = ((A / ref_peak)[None] * (taper * np.exp(1j * quantize_phase(codes)))[:, None, :]).reshape(-1, N)
    best, best_cost, out = None, np.inf, []
    for s in range(n_starts):
        x0 = np.zeros(N) if s == 0 else np.deg2rad(rng.normal(0, sigma_deg, N))
        p = gauss_newton_calibration(y, A, codes, taper, ref_peak, init_phase=x0, max_nfev=max_nfev, return_cost=True)
        if p[1] < best_cost:
            best, best_cost = p
        out.append(best)
    return np.array(out)
