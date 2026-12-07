# -*- coding: utf-8 -*-
"""
impairments.py - random element errors (manufacturing spread) and faults

Fault codes: 0 = ok, 1 = dead (no output), 2 = weak (-6 dB), 3 = stuck (phase stuck)
All functions generate B arrays at once (shape B x N).
"""
import numpy as np
import config as C
from array_model import quantize_phase

FAULT_NAMES = {0: "ok", 1: "dead", 2: "weak", 3: "stuck"}


def sample_errors(rng, B, N, amp_db=C.AMP_ERR_DB, phase_deg=C.PHASE_ERR_DIAG_DEG):
    """Amplitude error (linear factor) and phase error [rad]."""
    amp = 10 ** (rng.normal(0, amp_db, (B, N)) / 20)
    ph = np.deg2rad(rng.normal(0, phase_deg, (B, N)))
    return amp, ph


def sample_faults(rng, B, N, max_faults=C.MAX_FAULTS_TRAIN, min_faults=0,
                  probs=C.FAULT_TYPES):
    """Fault type (B,N) int and the stuck phase of stuck elements (B,N) [rad]."""
    ftype = np.zeros((B, N), dtype=np.int8)
    stuck_ph = np.zeros((B, N))
    names = list(probs.keys())
    p = np.array([probs[k] for k in names])
    p = p / p.sum()
    code_of = {"dead": 1, "weak": 2, "stuck": 3}
    nf = rng.integers(min_faults, max_faults + 1, size=B)
    for b in range(B):
        if nf[b] == 0:
            continue
        idx = rng.choice(N, size=nf[b], replace=False)
        kinds = rng.choice(len(names), size=nf[b], p=p)
        for i, k in zip(idx, kinds):
            ftype[b, i] = code_of[names[k]]
            if ftype[b, i] == 3:
                # stuck phase: any state except 0° (stuck at 0° is indistinguishable from ok in state 0)
                stuck_ph[b, i] = rng.integers(1, 2**C.PHASE_BITS) * (2 * np.pi / 2**C.PHASE_BITS)
    return ftype, stuck_ph


def build_weights(taper, amp, ph, ftype, stuck_ph, codes, steer=None):
    """Actual element weights per state (B, K, N) complex.

    taper   : (N,) design amplitude
    amp, ph : (B,N) amplitude factor and phase error
    ftype   : (B,N) fault codes,  stuck_ph: (B,N)
    codes   : (K,N) phase command per state [rad]  (diversity codes)
    steer   : (N,) beam-steering phase [rad] (broadside if None)
    """
    B, N = amp.shape
    K = codes.shape[0]
    cmd = codes[None, :, :] + (0 if steer is None else steer[None, None, :])
    cmd = quantize_phase(cmd)                                  # (1,K,N)
    cmd = np.broadcast_to(cmd, (B, K, N)).copy()
    stuck = (ftype == 3)
    cmd = np.where(stuck[:, None, :], stuck_ph[:, None, :], cmd)  # stuck elements ignore the command
    a = taper[None, :] * amp
    a = np.where(ftype == 1, 0.0, a)
    a = np.where(ftype == 2, a * 10 ** (C.WEAK_DB / 20), a)
    return a[:, None, :] * np.exp(1j * (ph[:, None, :] + cmd))
