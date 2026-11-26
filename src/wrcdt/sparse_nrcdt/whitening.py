"""Point measures, moments, whitening and rasterisation (Julia: ``src/Whitening.jl``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._compat import ArgumentError, DimensionMismatch, linrange, vec

__all__ = ["DiscreteMeasure", "RasterImage", "as_measure", "image_moments", "whitening_matrix",
           "whiten_measure", "whiten_image", "rasterize", "affine_pushforward"]


class DiscreteMeasure:
    """A normalised, non-negative weighted point measure.

    ``points`` is a 2 x N array whose columns are (x, y); ``weights`` has length N.
    Zero-weight atoms are dropped and the weights are divided by their sum.
    """

    __slots__ = ("points", "weights")

    def __init__(self, points, weights):
        x = np.array(points, dtype=float)
        w = np.array(weights, dtype=float).reshape(-1) if np.ndim(weights) <= 1 else None
        if w is None or x.ndim != 2 or x.shape[0] != 2 or x.shape[1] != w.shape[0]:
            raise DimensionMismatch("Expected 2xN points and N weights")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(w >= 0)):
            raise ArgumentError("Coordinates and weights must be finite; weights nonnegative")
        total = w.sum()
        if not (np.isfinite(total) and total > 0):
            raise ArgumentError("Positive finite total mass required")
        keep = w > 0
        self.points = x[:, keep]
        self.weights = w[keep] / total

    def __len__(self):
        return self.weights.shape[0]

    def __repr__(self):
        return f"DiscreteMeasure({len(self)} atoms)"


@dataclass
class RasterImage:
    """Raster with its physical coordinates (``values[i, j]`` sits at ``(xs[j], ys[i])``)."""

    values: np.ndarray
    xs: np.ndarray
    ys: np.ndarray

    @property
    def shape(self):
        return self.values.shape

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)


def as_measure(img) -> DiscreteMeasure:
    """Interpret a measure, a :class:`RasterImage` or a matrix of pixel masses as a measure.

    Plain matrices get the coordinates ``range(-1, 1)`` along both axes.
    """
    if isinstance(img, DiscreteMeasure):
        return img
    values = np.asarray(img.values if isinstance(img, RasterImage) else img, dtype=float)
    if values.ndim != 2:
        raise ArgumentError("Expected a measure or a matrix of pixel masses")
    h, w = values.shape
    if min(h, w) < 2:
        raise ArgumentError("Images need at least 2 rows and 2 columns")
    if isinstance(img, RasterImage):
        xs, ys = np.asarray(img.xs, dtype=float), np.asarray(img.ys, dtype=float)
    else:
        xs, ys = linrange(-1, 1, w), linrange(-1, 1, h)
    X, Y = np.meshgrid(xs, ys)  # X[i, j] = xs[j], Y[i, j] = ys[i]
    return DiscreteMeasure(np.vstack([vec(X), vec(Y)]), vec(values))


def image_moments(input):
    """Mean vector and covariance matrix of a measure (or image)."""
    mu = as_measure(input)
    m = mu.points @ mu.weights
    centered = mu.points - m[:, None]
    S = (centered * mu.weights[None, :]) @ centered.T
    S[1, 0] = S[0, 1]  # Julia: Matrix(Symmetric(S)) uses the upper triangle
    return m, S


def whitening_matrix(S, reg: float = 0.0, rtol: float = 1e-12) -> np.ndarray:
    """Return ``S^(-1/2)``. No ridge is used by default; singular measures are rejected."""
    if not (reg >= 0 and np.isfinite(reg)):
        raise ArgumentError("reg must be finite and nonnegative")
    if not (rtol >= 0 and np.isfinite(rtol)):
        raise ArgumentError("rtol must be finite and nonnegative")
    S = np.asarray(S, dtype=float)
    if S.shape != (2, 2) or not np.all(np.isfinite(S)):
        raise ArgumentError("Expected finite 2x2 covariance")
    lam, V = np.linalg.eigh(S + reg * np.eye(2), UPLO="U")
    if not (lam.min() > rtol * lam.max() and lam.min() > 0):
        raise ArgumentError("Covariance is singular or too ill-conditioned for whitening")
    return (V * (1.0 / np.sqrt(lam))[None, :]) @ V.T


def affine_pushforward(input, A, b=None) -> DiscreteMeasure:
    """Exact pushforward ``x -> A x + b`` of a measure."""
    A = np.asarray(A, dtype=float)
    b = np.zeros(2) if b is None else np.asarray(b, dtype=float).reshape(-1)
    if A.shape != (2, 2) or b.shape != (2,):
        raise DimensionMismatch("Expected 2x2 A and length-2 b")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b)) and np.linalg.det(A) != 0):
        raise ArgumentError("Finite invertible affine map required")
    mu = as_measure(input)
    return DiscreteMeasure(A @ mu.points + b[:, None], mu.weights)


def whiten_measure(input, reg: float = 0.0, rtol: float = 1e-12):
    """Return ``(whitened measure, W)`` with ``W = Sigma^(-1/2)``."""
    mu = as_measure(input)
    m, S = image_moments(mu)
    W = whitening_matrix(S, reg=reg, rtol=rtol)
    return DiscreteMeasure(W @ (mu.points - m[:, None]), mu.weights), W


def rasterize(input, output_size=(128, 128), extent=None) -> RasterImage:
    """Mass-conserving bilinear deposition with an adaptive, uncropped physical domain.

    Rasterisation approximates the measure; exact features should use the measure itself.
    """
    mu = as_measure(input)
    h, w = output_size
    if min(h, w) < 2:
        raise ArgumentError("Output dimensions must be at least two")
    biggest = float(np.max(np.abs(mu.points)))
    bound = max(biggest * 1.05, 1e-6) if extent is None else float(extent)
    if not (np.isfinite(bound) and bound > 0):
        raise ArgumentError("Positive finite extent required")
    if biggest > bound:
        raise ArgumentError("Raster extent would crop mass")
    px = np.clip((mu.points[0] + bound) / (2 * bound) * (w - 1), 0, w - 1)
    py = np.clip((mu.points[1] + bound) / (2 * bound) * (h - 1), 0, h - 1)
    j = np.minimum(np.floor(px).astype(int), w - 2)
    i = np.minimum(np.floor(py).astype(int), h - 2)
    dx, dy = px - j, py - i
    # Same accumulation order as the Julia loop: atom by atom, corners (a, b) in
    # the order (0,0), (0,1), (1,0), (1,1).
    rows = np.stack([i, i + 1, i, i + 1], axis=1).ravel()
    cols = np.stack([j, j, j + 1, j + 1], axis=1).ravel()
    fx = np.stack([1 - dx, 1 - dx, dx, dx], axis=1)
    fy = np.stack([1 - dy, dy, 1 - dy, dy], axis=1)
    mass = ((mu.weights[:, None] * fx) * fy).ravel()
    values = np.zeros((h, w))
    np.add.at(values, (rows, cols), mass)
    return RasterImage(values, linrange(-bound, bound, w), linrange(-bound, bound, h))


def whiten_image(img, output_size=None, reg: float = 0.0):
    """Visualise whitened mass without cropping. Returns ``(RasterImage, W)``.

    Feature extraction uses exact canonical projections and never calls this helper.
    """
    mu, W = whiten_measure(img, reg=reg)
    if output_size is None:
        output_size = np.shape(img) if not isinstance(img, DiscreteMeasure) else (128, 128)
    return rasterize(mu, output_size=tuple(output_size)), W
