# -*- coding: utf-8 -*-
"""
measure.py - simulation of amplitude-only far-field measurement

Real-world setting: a single probe in a chamber (or far-field range) records received power in M directions.
Phase is not measured (phase needs a near-field scanner or a phase reference, which is expensive).
For each 'state' a different code is loaded into the phase shifters and the same M directions are measured again.
"""
import numpy as np
import config as C
from array_model import steering_matrix


def reference_peak(A_bore, taper):
    """Broadside peak |E| of the ideal, fault-free array (normalization reference)."""
    return np.abs(A_bore @ taper).max()


def measure_fields(W, A):
    """Complex field (B,K,M) = Σ_n A[m,n] W[b,k,n]"""
    return np.einsum("mn,bkn->bkm", A, W, optimize=True)


def add_noise(E, rng, ref_peak, snr_db=C.SNR_DB):
    sigma = ref_peak * 10 ** (-snr_db / 20)
    noise = (rng.normal(size=E.shape) + 1j * rng.normal(size=E.shape)) * sigma / np.sqrt(2)
    return E + noise


def amplitude_features(W, A, rng, ref_peak, snr_db=C.SNR_DB):
    """Amplitude-only feature vector (B, K*M), normalized to the ideal array peak."""
    E = add_noise(measure_fields(W, A), rng, ref_peak, snr_db)
    return (np.abs(E) / ref_peak).reshape(E.shape[0], -1).astype(np.float32)
