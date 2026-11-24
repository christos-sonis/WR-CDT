"""Exact directional quantiles of point measures (Julia: ``src/RadonCDTCore.jl``)."""

from __future__ import annotations

import math

import numpy as np

from ._compat import ArgumentError, DimensionMismatch, linrange
from .whitening import as_measure, image_moments, whitening_matrix

__all__ = ["radon_transform", "cdt_1d", "nrcdt_matrix", "max_nrcdt", "quantile_levels",
           "weighted_quantiles", "complete_circle"]


def quantile_levels(n: int) -> np.ndarray:
    """Midpoint levels ``(k + 1/2) / n``, ``k = 0, ..., n-1``."""
    if n < 2:
        raise ArgumentError("At least two quantile levels required")
    return (np.arange(n) + 0.5) / n


def weighted_quantiles(values, weights, levels) -> np.ndarray:
    """Generalised-inverse quantiles ``inf{x : F(x) > u}`` of a weighted atomic law."""
    values = np.asarray(values, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    levels = np.asarray(levels, dtype=float).reshape(-1)
    if not (values.shape[0] == weights.shape[0] > 0):
        raise DimensionMismatch("Values and weights must match")
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(weights)) and np.all(weights >= 0)):
        raise ArgumentError("Invalid scalar law")
    if not np.all(np.isfinite(levels) & (levels > 0) & (levels < 1)):
        raise ArgumentError("Levels must lie strictly in (0,1)")
    total = weights.sum()
    if not (np.isfinite(total) and total > 0):
        raise ArgumentError("Positive finite mass required")
    keep = np.flatnonzero(weights > 0)
    idx = keep[np.argsort(values[keep], kind="stable")]  # Julia's sortperm is stable
    cdf = np.cumsum(weights[idx] / total)
    cdf[-1] = 1.0
    # Julia: idx[min(searchsortedlast(cdf, u) + 1, n)] in 1-based indexing.
    pos = np.minimum(np.searchsorted(cdf, levels, side="right"), idx.shape[0] - 1)
    return values[idx[pos]]


def cdt_1d(sig, n_quantiles: int, coordinates=None) -> np.ndarray:
    """CDT of atomic bin masses on explicit coordinates; no added artificial mass."""
    sig = np.asarray(sig, dtype=float).reshape(-1)
    if coordinates is None:
        coordinates = linrange(-1, 1, sig.shape[0])
    return weighted_quantiles(coordinates, sig, quantile_levels(n_quantiles))


def _check_angles(angles) -> np.ndarray:
    angles = np.asarray(angles, dtype=float).reshape(-1)
    if angles.size == 0 or not np.all(np.isfinite(angles)):
        raise ArgumentError("Finite nonempty angles required")
    return angles


def nrcdt_matrix(input, angles, n_quantiles: int = 64, levels=None) -> np.ndarray:
    """Exact directional quantiles of the input measure, normalised by its moments.

    Column ``j`` holds the quantiles of ``<x - m, theta_j> / sqrt(theta_j' Sigma theta_j)``.
    No sinogram interpolation, radial truncation or sample-std normalisation is used.
    """
    levels = quantile_levels(n_quantiles) if levels is None else np.asarray(levels, dtype=float)
    mu = as_measure(input)
    m, S = image_moments(mu)
    whitening_matrix(S)  # validate non-degeneracy consistently
    angles = _check_angles(angles)
    centered = mu.points - m[:, None]
    out = np.empty((levels.shape[0], angles.shape[0]))
    for j, a in enumerate(angles):
        theta = np.array([math.cos(a), math.sin(a)])
        scale = math.sqrt(float(theta @ (S @ theta)))
        z = (theta @ centered) / scale
        out[:, j] = weighted_quantiles(z, mu.weights, levels)
    return out


def complete_circle(X) -> np.ndarray:
    """Antipodal completion for a symmetric quantile grid: ``X(a + pi, u) = -X(a, 1 - u)``."""
    X = np.asarray(X, dtype=float)
    return np.hstack([X, -X[::-1, :]])


def max_nrcdt(input, angles, n_quantiles: int = 64) -> np.ndarray:
    """Finite full-circle max baseline from measured angles and their antipodes.

    This is a discretisation, not an exact continuous-angle oracle.
    """
    X = nrcdt_matrix(input, angles, n_quantiles=n_quantiles)
    return np.max(complete_circle(X), axis=1)


def radon_transform(input, angles, n_radii: int = 128, return_grid: bool = False):
    """Mass-preserving projection histograms, for visualisation only.

    With ``return_grid=True`` returns ``(radii, mass)``. Features use exact weighted quantiles.
    """
    mu = as_measure(input)
    if n_radii < 2:
        raise ArgumentError("At least two radii required")
    angles = _check_angles(angles)
    bound = max(float(np.max(np.sqrt(np.sum(mu.points * mu.points, axis=0)))), np.finfo(float).eps)
    radii = linrange(-bound, bound, n_radii)
    mass = np.zeros((n_radii, angles.shape[0]))
    for j, a in enumerate(angles):
        t = math.cos(a) * mu.points[0] + math.sin(a) * mu.points[1]
        k = np.clip(np.rint((t + bound) / (2 * bound) * (n_radii - 1)).astype(int), 0, n_radii - 1)
        np.add.at(mass[:, j], k, mu.weights)
    return (radii, mass) if return_grid else mass

