"""Orbit distance min over O(2) of RMS(X - O.Y): grid search by FFT, continuous refinement.

All profiles are full-circle ``q x n`` arrays on the directions ``alpha_c = 2 pi c / n``.  The grid group is
the dihedral group of the ``n`` directions: the rotations by ``2 pi s / n`` (``roll(Y, s)``) and the reflections
``roll(Y[:, ::-1], s)``.  Distances are RMS over the grid (quantile levels x directions).

``orbit_search`` evaluates all ``2n`` grid candidates with one circular cross-correlation per branch,
``||X - Z||^2 = ||X||^2 + ||Y||^2 - 2 <X, Z>``, in ``O(q n log n)``; ``orbit_distance_bruteforce`` is the
direct ``O(q n^2)`` reference used in the tests.  ``SpectralBank`` / ``pairwise_orbit_distances`` do the same
for all pairs of two stacks of profiles.  ``refine_orbit`` replaces the grid by a continuous search over the
rotation / reflection angle, re-evaluating the second profile at shifted directions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

__all__ = ["OrbitResult", "RefinedResult", "orbit_search", "orbit_distance", "orbit_distance_bruteforce",
           "apply_group", "SpectralBank", "pairwise_orbit_distances", "refine_orbit", "rms", "golden_section",
           "uniform_angles"]


def uniform_angles(n: int) -> np.ndarray:
    """``n`` equispaced angles 2 pi c / n on [0, 2 pi)."""
    return np.arange(n) * (2 * math.pi / n)


def rms(X) -> float:
    X = np.asarray(X, dtype=float)
    return math.sqrt(float(np.sum(X * X)) / X.size)


def _check_pair(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or X.shape != Y.shape:
        raise ValueError("two full-circle profiles of equal shape (q, n) required")
    return X, Y


def apply_group(Y, shift: int, reflected: bool) -> np.ndarray:
    """The grid element ``(shift, reflected)`` applied to a full-circle profile."""
    Z = Y[:, ::-1] if reflected else Y
    return np.roll(Z, int(shift), axis=1)


@dataclass
class OrbitResult:
    distance: float
    shift: int
    reflected: bool
    rotations: np.ndarray    # RMS distance for every rotation shift s
    reflections: np.ndarray  # RMS distance for every reflection shift s

    @property
    def angle(self) -> float:
        """Grid angle beta of the minimiser: X(alpha) ~ Y(alpha - beta) (rotation) or Y(beta - alpha) (reflection)."""
        n = self.rotations.size
        return 2 * math.pi * ((self.shift - 1) if self.reflected else self.shift) / n


def _correlation(X, Y) -> np.ndarray:
    """``c[s] = sum_{j,c} X[j, c] Y[j, (c - s) mod n]`` via the FFT."""
    n = X.shape[1]
    return sfft.irfft((sfft.rfft(X, axis=1) * np.conj(sfft.rfft(Y, axis=1))).sum(axis=0), n=n)


def orbit_search(X, Y) -> OrbitResult:
    """Exact minimum over the grid dihedral group, all ``2n`` candidates via two FFT correlations."""
    X, Y = _check_pair(X, Y)
    q, n = X.shape
    base = float(np.sum(X * X) + np.sum(Y * Y))
    curves = []
    for Z in (Y, Y[:, ::-1]):
        d2 = (base - 2 * _correlation(X, Z)) / (q * n)
        curves.append(np.sqrt(np.maximum(d2, 0.0)))
    flat = np.concatenate(curves)
    i = int(np.argmin(flat))
    reflected, s = divmod(i, n)
    return OrbitResult(float(flat[i]), s, bool(reflected), curves[0], curves[1])


def orbit_distance(X, Y) -> float:
    return orbit_search(X, Y).distance


def orbit_distance_bruteforce(X, Y):
    """Direct evaluation of all ``2n`` candidates; returns ``(distance, shift, reflected)``."""
    X, Y = _check_pair(X, Y)
    best = (math.inf, 0, False)
    for reflected in (False, True):
        for s in range(X.shape[1]):
            d = rms(X - apply_group(Y, s, reflected))
            if d < best[0]:
                best = (d, s, reflected)
    return best


class SpectralBank:
    """FFTs of a stack of full-circle profiles (M, q, n), for fast pairwise orbit distances."""

    def __init__(self, profiles):
        P = np.asarray(profiles, dtype=float)
        if P.ndim != 3:
            raise ValueError("stack of profiles (M, q, n) required")
        self.M, self.q, self.n = P.shape
        self.F = sfft.rfft(P, axis=2, workers=-1)
        self.Fr = sfft.rfft(P[:, :, ::-1], axis=2, workers=-1)
        self.norm2 = np.einsum("ijk,ijk->i", P, P)


def pairwise_orbit_distances(A: SpectralBank, B: SpectralBank | None = None, return_alignment: bool = False,
                             memory_budget: float = 4e8):
    """``D[i, j] = min_{g in grid group} RMS(A_i - g B_j)``; optionally the minimising ``(shift, reflected)``."""
    B = A if B is None else B
    if (A.q, A.n) != (B.q, B.n):
        raise ValueError("profile shapes differ")
    q, n = A.q, A.n
    nf = n // 2 + 1
    Bc = [np.ascontiguousarray(np.conj(F).transpose(2, 1, 0)) for F in (B.F, B.Fr)]  # (f, r, j)
    block = max(1, int(memory_budget / (max(nf, n) * B.M * 16)))
    D = np.empty((A.M, B.M))
    S = np.empty((A.M, B.M), dtype=np.int32) if return_alignment else None
    R = np.empty((A.M, B.M), dtype=bool) if return_alignment else None
    for i0 in range(0, A.M, block):
        sl = slice(i0, min(i0 + block, A.M))
        Ab = np.ascontiguousarray(A.F[sl].transpose(2, 0, 1))  # (f, i, r)
        best = None
        for Bm in Bc:
            corr = sfft.irfft(np.matmul(Ab, Bm), n=n, axis=0, workers=-1)  # (n, i, j)
            mx = corr.max(axis=0)
            if return_alignment:
                arg = corr.argmax(axis=0)
            if best is None:
                best = mx
                if return_alignment:
                    S[sl], R[sl] = arg, False
            else:
                better = mx > best
                best = np.where(better, mx, best)
                if return_alignment:
                    S[sl] = np.where(better, arg, S[sl])
                    R[sl] = better
        d2 = (A.norm2[sl, None] + B.norm2[None, :] - 2 * best) / (q * n)
        D[sl] = np.sqrt(np.maximum(d2, 0.0))
    return (D, S, R) if return_alignment else D


def golden_section(f, lo: float, hi: float, tol: float = 1e-12, maxiter: int = 200):
    """Minimise a unimodal function on ``[lo, hi]``; returns ``(x, f(x))``."""
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(maxiter):
        if b - a < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (c, fc) if fc < fd else (d, fd)


@dataclass
class RefinedResult:
    distance: float       # continuous minimum (quadrature on the grid of X)
    angle: float          # beta of the minimiser
    reflected: bool
    grid: OrbitResult     # the grid search it started from

    @property
    def grid_distance(self) -> float:
        return self.grid.distance


def refine_orbit(X, profile_fn, candidates: int = 3, scan: int = 16, tol: float = 1e-12) -> RefinedResult:
    """Continuous minimisation over O(2) of ``RMS(X - O.Y)``.

    ``X`` is the full-circle reference profile (``q x n``); ``profile_fn(angles)`` returns the other measure's
    profile at arbitrary angles (``q x len(angles)``).  The rotation family is ``Y(alpha_c - beta)``, the
    reflection family ``Y(beta - alpha_c)``.  Starting from the best ``candidates`` grid elements of each family,
    ``beta`` is scanned on a ``2 scan + 1`` point grid over one grid step on either side and then refined by
    golden-section search.
    """
    X = np.asarray(X, dtype=float)
    q, n = X.shape
    alpha = uniform_angles(n)
    step = 2 * math.pi / n
    grid = orbit_search(X, profile_fn(alpha))

    def f(beta, reflected):
        angles = (beta - alpha) if reflected else (alpha - beta)
        return rms(X - profile_fn(np.mod(angles, 2 * math.pi)))

    best = (grid.distance, grid.angle, grid.reflected)
    for reflected, curve in ((False, grid.rotations), (True, grid.reflections)):
        for s in np.argsort(curve, kind="stable")[:candidates]:
            beta0 = step * ((int(s) - 1) if reflected else int(s))
            betas = beta0 + np.linspace(-step, step, 2 * scan + 1)
            vals = np.array([f(b, reflected) for b in betas])
            i = int(np.argmin(vals))
            lo, hi = betas[max(i - 1, 0)], betas[min(i + 1, betas.size - 1)]
            b, v = golden_section(lambda t: f(t, reflected), lo, hi, tol)
            if vals[i] < v:
                b, v = betas[i], vals[i]
            if v < best[0]:
                best = (v, b, reflected)
    return RefinedResult(float(best[0]), float(best[1] % (2 * math.pi)), bool(best[2]), grid)
