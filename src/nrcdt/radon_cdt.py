"""Radon cumulative distribution transform (R-CDT) and its normalisations.

Python port of ``src/RadonCDT.jl``.

* :class:`RadonCDT` applies the cumulative distribution transform (CDT) to
  every column (angle) of the sinogram produced by a
  :class:`~radon_transform.equispaced.RadonTransform`.
* :class:`NormRadonCDT` standardises every quantile function (zero mean,
  unit standard deviation per angle).
* :class:`MaxNormRadonCDT` / :class:`MeanNormRadonCDT` reduce the normalised
  R-CDT to a single quantile function by taking the point-wise maximum / mean
  over all angles.
* :func:`normalization`, :func:`max_normalization` and
  :func:`mean_normalization` are the corresponding functions acting on an
  already computed R-CDT, and :func:`filter_angles` selects an equispaced
  subset of the angles of an R-CDT.
"""

from __future__ import annotations

import numpy as np

from radon_transform.equispaced import RadonTransform

__all__ = [
    "RadonCDT",
    "NormRadonCDT",
    "MaxNormRadonCDT",
    "MeanNormRadonCDT",
    "normalization",
    "max_normalization",
    "mean_normalization",
    "filter_angles",
]


class RadonCDT:
    """Radon cumulative distribution transform.

    Parameters
    ----------
    quantiles:
        Number of equispaced quantile levels in ``(0, 1)`` at which the
        quantile function of every projection is sampled.
    radon:
        The :class:`RadonTransform` used to compute the sinogram.
    signal_raising:
        Positive constant ``epsilon`` added to every projection before it is
        normalised to a probability density.  Guarantees strictly positive
        densities (and hence strictly increasing distribution functions).

    Calling the object with an image returns an array of shape
    ``(quantiles, radon.angles)`` whose column ``k`` is the quantile function
    of the projection for angle ``theta_k``.
    """

    def __init__(self, quantiles: int, radon: RadonTransform, signal_raising: float = 1e-10):
        if quantiles <= 0:
            raise ValueError("non-positive number of quantiles")
        if signal_raising <= 0:
            raise ValueError("non-positive signal raising")
        self.quantiles = int(quantiles)
        self.radon = radon
        self.signal_raising = float(signal_raising)

    # Julia field names for convenience / familiarity
    @property
    def Radon(self) -> RadonTransform:  # noqa: N802
        return self.radon

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RadonCDT(quantiles={self.quantiles}, radon={self.radon!r}, signal_raising={self.signal_raising})"

    def quantile_grid(self) -> np.ndarray:
        """The quantile levels ``k/(quantiles+1)``, ``k = 1, ..., quantiles``."""
        return np.linspace(0, 1, self.quantiles + 2)[1:-1]

    def __call__(self, image) -> np.ndarray:
        S = self.radon(image)
        return self.from_sinogram(S)

    def from_sinogram(self, S: np.ndarray) -> np.ndarray:
        """Apply the CDT to every column of an already computed sinogram."""
        S = np.asarray(S, dtype=float)
        Q = np.empty((self.quantiles, S.shape[1]))
        for k in range(S.shape[1]):
            Q[:, k] = self.cdt(S[:, k])
        return Q

    def cdt(self, s: np.ndarray) -> np.ndarray:
        """Cumulative distribution transform of a single 1-D signal ``s``.

        The signal is interpreted as samples on the equispaced grid
        ``[-1 - width/2, 1 + width/2]`` of the underlying Radon transform.  The
        distribution function is inverted by linear interpolation exactly as
        ``Interpolations.LinearInterpolation`` does in the Julia code.
        """
        s = np.asarray(s, dtype=float)
        p = signal_to_density(s, self.signal_raising)
        P = np.cumsum(p)
        w = self.radon.width
        s_grid = np.linspace(-1 - w / 2, 1 + w / 2, len(s))
        q_grid = self.quantile_grid()
        # np.interp needs increasing sample points; P is strictly increasing
        # because p > 0.  (Julia throws for quantile levels outside
        # [P[0], P[-1]]; np.interp clamps instead.  Both cases never occur for
        # non-negative images with the default parameters.)
        return np.interp(q_grid, P, s_grid)


def signal_to_density(s: np.ndarray, eps: float) -> np.ndarray:
    """Shift a signal by ``eps`` and normalise it to unit mass."""
    p = np.asarray(s, dtype=float) + eps
    return p / p.sum()


class NormRadonCDT:
    """Normalised R-CDT: every quantile function gets mean 0 and std 1."""

    def __init__(self, rcdt: RadonCDT):
        self.rcdt = rcdt

    @property
    def RCDT(self) -> RadonCDT:  # noqa: N802
        return self.rcdt

    def __call__(self, image) -> np.ndarray:
        return normalization(self.rcdt(image))


class MaxNormRadonCDT:
    """Max-normalised R-CDT: point-wise maximum of the normalised R-CDT over all angles."""

    def __init__(self, rcdt: RadonCDT):
        self.rcdt = rcdt

    @property
    def RCDT(self) -> RadonCDT:  # noqa: N802
        return self.rcdt

    def __call__(self, image) -> np.ndarray:
        return max_normalization(self.rcdt(image))


class MeanNormRadonCDT:
    """Mean-normalised R-CDT: point-wise mean of the normalised R-CDT over all angles."""

    def __init__(self, rcdt: RadonCDT):
        self.rcdt = rcdt

    @property
    def RCDT(self) -> RadonCDT:  # noqa: N802
        return self.rcdt

    def __call__(self, image) -> np.ndarray:
        return mean_normalization(self.rcdt(image))


def normalization(rcdt: np.ndarray) -> np.ndarray:
    """Standardise every column (angle) of an R-CDT.

    Uses the sample standard deviation (``ddof=1``) like ``Statistics.std`` in
    Julia.  Works for 1-D input as well (then the whole vector is
    standardised).
    """
    rcdt = np.asarray(rcdt, dtype=float)
    mean = rcdt.mean(axis=0, keepdims=True)
    std = rcdt.std(axis=0, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rcdt - mean) / std


def max_normalization(rcdt: np.ndarray) -> np.ndarray:
    """Max-normalised R-CDT of an R-CDT array of shape ``(quantiles, angles)``."""
    return normalization(rcdt).max(axis=1)


def mean_normalization(rcdt: np.ndarray) -> np.ndarray:
    """Mean-normalised R-CDT of an R-CDT array of shape ``(quantiles, angles)``."""
    return normalization(rcdt).mean(axis=1)


def filter_angles(rcdt: np.ndarray, num_angle: int, angles: int) -> np.ndarray:
    """Select ``num_angle`` equispaced angles out of ``angles`` columns.

    Mirrors the Julia implementation, which requires ``angles / num_angle``
    to be an integer (otherwise the conversion to integers fails).
    """
    rcdt = np.asarray(rcdt)
    choice = angles + 1 - np.linspace(0, angles, num_angle + 1)
    if not np.allclose(choice, np.round(choice)):
        raise ValueError("angles must be an integer multiple of num_angle")
    choice_angles = np.sort(np.round(choice).astype(int))[:num_angle]
    return rcdt[:, choice_angles - 1]
