"""Sensor noise profile:  var(x) = a * x + b  on black-level-normalised RAW.

With analog gain g:  a(g) = a0 * g  (shot noise),  b(g) = b0 * g^2 + b1
(pre-gain read noise scales with g^2, post-gain ADC noise does not).
Fitted from photon-transfer (flat-field) captures – README Phase 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from camera_isp.raw.bayer import split_planes


@dataclass
class NoiseProfile:
    a0: float
    b0: float
    b1: float

    def ab(self, gain: float) -> tuple[float, float]:
        return self.a0 * gain, self.b0 * gain ** 2 + self.b1

    def sigma(self, x: np.ndarray, gain: float) -> np.ndarray:
        a, b = self.ab(gain)
        return np.sqrt(np.clip(a * x + b, 1e-12, None))


def ptc_points(frames_norm: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mean/variance per CFA site per flat frame. Variance from the difference
    of horizontally adjacent same-colour samples (removes residual gradients)."""
    means, vars_ = [], []
    for f in frames_norm:
        for p in split_planes(f):
            d = p[:, 1:] - p[:, :-1]
            means.append(p.mean()); vars_.append(d.var() / 2)
    return np.array(means), np.array(vars_)


def fit_noise_profile(points_by_gain: dict[float, tuple[np.ndarray, np.ndarray]]) -> NoiseProfile:
    """Joint least squares of var = a0*g*x + b0*g^2 + b1 over all gains."""
    rows, rhs = [], []
    for g, (m, v) in points_by_gain.items():
        for mi, vi in zip(m, v):
            rows.append([g * mi, g ** 2, 1.0]); rhs.append(vi)
    A, y = np.array(rows), np.array(rhs)
    w = 1 / np.maximum(y, 1e-9)  # relative error weighting
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    return NoiseProfile(*[float(max(c, 0.0)) for c in coef])
