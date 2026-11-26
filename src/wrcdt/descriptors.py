"""The five descriptors of the paper and their distances.

Every profile is computed once on 256 full-circle directions 2 pi c / 256 with 64 quantile levels; the profile
on N = 2, 4, ..., 128 directions is every (256 / N)-th column (``subsample``).

Profiles per image (64 x 256):
  ``Q``    nrcdt's R-CDT at the equispaced angles: RadonCDT(64, RadonTransform(radii, 256))
  ``WR``   the WR-CDT profile at the adapted directions (``wrcdt.wr_cdt``)

Descriptors for N directions (``Q_N = Q[:, ::256 / N]``) and their distances:
  R-CDT      Q_N flattened                                                    Euclidean
  mNR-CDT    max over the N columns of nrcdt.normalization(Q_N)               Euclidean
  tvNR-CDT   sum_c |N_c - N_{c-1}| (periodic) of nrcdt.normalization(Q_N)     Euclidean
  aNR-CDT    mean over the N columns of nrcdt.normalization(Q_N)              Euclidean
  WR-CDT     WR[:, ::256 / N]                                                 orbit distance (``wrcdt.orbit``)
nrcdt.normalization standardises every column with the sample mean and standard deviation (ddof = 1) of its 64
quantiles.
"""

from __future__ import annotations

import numpy as np

from nrcdt import RadonCDT, max_normalization, mean_normalization, normalization
from radon_transform import RadonTransform
from .wr_cdt import N_FULL, NQ, wr_cdt

ANGLES = (2, 4, 8, 16, 32, 64, 128, 256)

# (name, profile key, kind): kind "rcdt" / "m" / "tv" / "a" = Euclidean distance of the descriptor,
# "orbit" = orbit distance over the grid dihedral group of the N directions.  Order of the paper's tables.
METHODS = [
    ("R-CDT", "Q", "rcdt"),
    ("mNR-CDT", "Q", "m"),
    ("tvNR-CDT", "Q", "tv"),
    ("aNR-CDT", "Q", "a"),
    ("WR-CDT", "WR", "orbit"),
]
METHOD_NAMES = [m[0] for m in METHODS]

__all__ = ["ANGLES", "N_FULL", "NQ", "METHODS", "METHOD_NAMES", "rcdt", "profiles", "subsample", "pooled",
           "descriptor"]


def rcdt(image, radii: int, n: int = N_FULL) -> np.ndarray:
    """nrcdt's R-CDT (64 levels) at n equispaced full-circle angles.  (angle_block=1 gives the identical
    sinogram and is faster.)"""
    rc = RadonCDT(NQ, RadonTransform(radii, n, 0.0))
    return rc.from_sinogram(rc.radon(np.asarray(image, dtype=float), angle_block=1))


def profiles(image, radii: int) -> dict:
    """Both profiles of one image on 256 directions: ``{"Q": R-CDT, "WR": WR-CDT}`` (64 x 256 each)."""
    return {"Q": rcdt(image, radii), "WR": wr_cdt(image, radii)}


def subsample(X, n: int) -> np.ndarray:
    """Columns 0, m, 2m, ... (m = 256 / n) of a (..., q, 256) array: the n-direction profile."""
    return X[..., :: N_FULL // n]


def _tv(Nm):
    return np.abs(Nm - np.roll(Nm, 1, axis=-1)).sum(axis=-1)


def pooled(Q_n):
    """``(mNR, aNR, tvNR)`` of an n-direction R-CDT; Q_n has shape (..., q, n)."""
    X = np.asarray(Q_n, dtype=float)
    if X.ndim == 2:  # nrcdt's own functions for a single profile
        return max_normalization(X), mean_normalization(X), _tv(normalization(X))
    # a stack: the same column standardisation as nrcdt.normalization (sample std, ddof = 1)
    Nm = (X - X.mean(axis=-2, keepdims=True)) / X.std(axis=-2, ddof=1, keepdims=True)
    return Nm.max(axis=-1), Nm.mean(axis=-1), _tv(Nm)


def descriptor(P, method, n: int) -> np.ndarray:
    """Descriptors of a stack of 256-direction profiles ``P`` (M, q, 256) for n directions:
    (M, d) for the Euclidean methods, (M, q, n) profiles for WR-CDT."""
    _, _, kind = method
    Pn = subsample(np.asarray(P, dtype=float), n)
    if kind == "orbit":
        return Pn
    if kind == "rcdt":
        return Pn.reshape(len(Pn), -1)
    m, a, tv = pooled(Pn)
    return {"m": m, "a": a, "tv": tv}[kind]
