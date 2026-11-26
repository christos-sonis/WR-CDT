"""WR-CDT: the whitened Radon cumulative distribution transform, computed with nrcdt's raster pipeline.

For an image with mass distribution mu, mean m and covariance Sigma, column k of the WR-CDT profile is the
quantile function of the projection of mu onto the adapted direction theta_k, normalised exactly:

    phi_k   = (cos 2 pi k / N, sin 2 pi k / N),                     k = 0, ..., N - 1 (full circle)
    theta_k = Sigma^{-1/2} phi_k / || Sigma^{-1/2} phi_k ||           (kept in the order of k, not sorted)
    X[:, k] = (Q_k + Dr / 2 - <m, theta_k>) / sqrt(theta_k' Sigma theta_k)

* Frame: nrcdt's own.  An h x w image is embedded with pixel side ps = sqrt(2) / max(h, w); pixel (row r,
  column c), 0-based, has centre x = (c - (w - 1) / 2) ps, y = ((h - 1) / 2 - r) ps (x right, y UP); the Radon
  transform at angle theta integrates along {x cos theta + y sin theta = t}.
* Moments m, Sigma: of the image as a sum of uniformly filled pixel squares, i.e. weighted moments of the pixel
  centres plus (ps^2 / 12) I in Sigma.
* Q_k: nrcdt's R-CDT at the angle of theta_k -- nrcdt's Radon transform (``radon_transform``, explicit angles) on
  ``radii`` radii in [-1, 1] and nrcdt's CDT, 64 quantile levels k / 65.
* Half-step correction: nrcdt's CDT assigns the cumulative mass of radial sample j to the grid point t_j and
  interpolates, so its quantiles lie exactly half a radial step Dr = 2 / (radii - 1) below the exact ones.
  Adding Dr / 2 removes this offset.
* Exact normalisation: subtract <m, theta_k> and divide by sqrt(theta_k' Sigma theta_k) (not the sample mean and
  standard deviation of the 64 quantiles, as nrcdt's ``normalization`` does).

The profile on N = 2, 4, ..., 128 directions is every (256 / N)-th column of the 256-direction profile: the
adapted directions coincide exactly, and every column is computed independently.
"""

from __future__ import annotations

import math

import numpy as np

from nrcdt import RadonCDT
from radon_transform import RadonTransform

NQ = 64
N_FULL = 256

__all__ = ["NQ", "N_FULL", "nrcdt_frame", "moments", "inv_sqrt", "adapted_angles", "radial_step", "raw_profile",
           "normalise", "wr_cdt"]


def nrcdt_frame(shape):
    """Pixel-centre coordinates ``(X, Y, ps)`` of nrcdt's embedding; ``X[r, c] = x_c``, ``Y[r, c] = y_r``."""
    h, w = shape
    ps = math.sqrt(2) / max(h, w)
    x = (np.arange(w) - (w - 1) / 2) * ps
    y = ((h - 1) / 2 - np.arange(h)) * ps
    X, Y = np.meshgrid(x, y)
    return X, Y, ps


def moments(image, pixel_squares: bool = True):
    """Mean ``m`` and covariance ``Sigma`` of the image in nrcdt's frame (pixels as uniformly filled squares)."""
    img = np.asarray(image, dtype=float)
    X, Y, ps = nrcdt_frame(img.shape)
    w = img / img.sum()
    m = np.array([np.sum(w * X), np.sum(w * Y)])
    dx, dy = X - m[0], Y - m[1]
    S = np.array([[np.sum(w * dx * dx), np.sum(w * dx * dy)], [np.sum(w * dx * dy), np.sum(w * dy * dy)]])
    if pixel_squares:
        S = S + (ps * ps / 12.0) * np.eye(2)
    return m, S


def inv_sqrt(S) -> np.ndarray:
    """``Sigma^{-1/2}`` of a symmetric positive definite 2 x 2 matrix."""
    lam, V = np.linalg.eigh(np.asarray(S, dtype=float))
    if not lam.min() > 0:
        raise ValueError("singular covariance")
    return (V / np.sqrt(lam)) @ V.T


def adapted_angles(S, n: int = N_FULL) -> np.ndarray:
    """Angles of theta_k = Sigma^{-1/2} phi_k / ||.||, phi_k = 2 pi k / n (k = 0, ..., n - 1), in the order of k."""
    phi = np.arange(n) * (2 * math.pi / n)
    V = inv_sqrt(S) @ np.vstack([np.cos(phi), np.sin(phi)])
    return np.mod(np.arctan2(V[1], V[0]), 2 * math.pi)


def radial_step(radii: int) -> float:
    """Spacing Dr = 2 / (radii - 1) of nrcdt's radial grid t_j = 2 j / (radii - 1) - 1 (strip width 0)."""
    return 2.0 / (radii - 1)


def raw_profile(image, radii: int, n: int = N_FULL):
    """``(Q, m, Sigma, theta)``: nrcdt's R-CDT (64 levels) at the n adapted angles theta, not normalised."""
    img = np.asarray(image, dtype=float)
    m, S = moments(img)
    theta = adapted_angles(S, n)
    rc = RadonCDT(NQ, RadonTransform(radii, theta, 0.0))
    Q = rc.from_sinogram(rc.radon(img, angle_block=1))
    return Q, m, S, theta


def normalise(Q, m, S, theta, radii: int) -> np.ndarray:
    """Exact normalisation with half-step correction, column by column:
    (Q_k - <m, theta_k>) / sigma_k + (Dr / 2) / sigma_k,  sigma_k = sqrt(theta_k' Sigma theta_k)."""
    U = np.vstack([np.cos(theta), np.sin(theta)])                  # 2 x n unit vectors
    mean = m @ U
    sigma = np.sqrt(np.einsum("in,ij,jn->n", U, S, U))
    exact = (np.asarray(Q, dtype=float) - mean[None, :]) / sigma[None, :]
    return exact + (0.5 * radial_step(radii) / sigma)[None, :]


def wr_cdt(image, radii: int, n: int = N_FULL) -> np.ndarray:
    """The WR-CDT profile of an image: 64 quantile levels x n full-circle directions (float64)."""
    Q, m, S, theta = raw_profile(image, radii, n)
    return normalise(Q, m, S, theta, radii)
