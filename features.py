# -*- coding: utf-8 -*-
"""
features.py - physics-informed features

Instead of feeding raw amplitudes to the network, the residual against 'the amplitude an ideal array would give'
is projected onto each element's sensitivity direction (matched filter), giving two features per element.

  residual          r_km   = y_km - |E0_km|                     (y: measured amplitude, E0: ideal-array prediction)
  amp sensitivity   Ga_kmn = Re( conj(E0)/|E0| · A_mn · c_kn )    (change of |E| for a small amplitude change of element n)
  phase sensitivity Gp_kmn = Re( conj(E0)/|E0| · j·A_mn · c_kn )  (change of |E| for a small phase change of element n)
  features          z_n    = Σ_km Ga_kmn r_km / ||Ga_n||,   z_(N+n) = Σ_km Gp_kmn r_km / ||Gp_n||

With many elements, one element's effect on any single measurement falls below the noise (16x16).
This projection gathers the small signal spread over hundreds to thousands of measurements back onto each element.
Implemented as a scikit-learn transformer so it can sit inside a pipeline.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from array_model import quantize_phase


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, A=None, codes=None, taper=None, ref=1.0, K=3):
        self.A = A
        self.codes = codes
        self.taper = taper
        self.ref = ref
        self.K = K

    def fit(self, X=None, y=None):
        K = self.K
        c = np.exp(1j * quantize_phase(self.codes[:K]))                 # (K,N)
        B = (self.A / self.ref)[None, :, :] * (self.taper[None, None, :] * c[:, None, :])  # (K,M,N)
        E0 = B.sum(axis=2)                                               # (K,M)
        s = (np.conj(E0) / np.maximum(np.abs(E0), 1e-12))[:, :, None]
        Ga = np.real(s * B).reshape(-1, B.shape[2])                      # (K*M, N)
        Gp = np.real(s * 1j * B).reshape(-1, B.shape[2])
        Ga = Ga / np.linalg.norm(Ga, axis=0, keepdims=True)
        Gp = Gp / np.linalg.norm(Gp, axis=0, keepdims=True)
        self.y0_ = np.abs(E0).ravel().astype(np.float32)
        self.G_ = np.hstack([Ga, Gp]).astype(np.float32)                 # (K*M, 2N)
        return self

    def transform(self, X):
        r = np.asarray(X, dtype=np.float32) - self.y0_[None, :]
        Z = r @ self.G_
        return np.hstack([Z, np.sqrt(np.mean(r**2, axis=1, keepdims=True))])   # last column: residual magnitude
