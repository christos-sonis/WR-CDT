"""Uniform and covariance-canonical projection angles (Julia: ``src/CanonicalAngles.jl``)."""

from __future__ import annotations

import math

import numpy as np

from ._compat import ArgumentError

__all__ = ["uniform_angles", "canonical_angles"]


def uniform_angles(K: int, full_circle: bool = False) -> np.ndarray:
    """``K`` measured directions in [0, pi); antipodal completion supplies the other half."""
    if K <= 0:
        raise ArgumentError("K must be positive")
    return np.arange(K) * ((2 * math.pi if full_circle else math.pi) / K)


def canonical_angles(K: int, W) -> np.ndarray:
    """Oriented canonical angles ``arg(W theta_phi)``, in the original phi-query order.

    Never sorted or folded mod pi.
    """
    W = np.asarray(W, dtype=float)
    if W.shape != (2, 2) or not np.all(np.isfinite(W)) or np.linalg.det(W) == 0:
        raise ArgumentError("Expected a finite invertible 2x2 whitening matrix")
    out = np.empty(K)
    for k, phi in enumerate(uniform_angles(K)):
        v = W @ np.array([math.cos(phi), math.sin(phi)])
        out[k] = math.atan2(v[1], v[0]) % (2 * math.pi)
    return out
