"""Discrete Radon transform of grey-value images.

This is a Python port of ``src/RadonTransform.jl``.  The image is embedded in
the square ``[-1/sqrt(2), 1/sqrt(2)]^2`` (so that it is inscribed in the unit
disc) and the Radon transform is sampled for equispaced radii ``t`` in
``[-1 - width/2, 1 + width/2]`` and equispaced angles ``theta`` in ``[0, 2*pi)``.

For ``width == 0`` every sample is the exact line integral of the piecewise
constant image along the ray.  For ``width > 0`` every sample is the exact area
integral over a strip of the given width around the ray, divided by the width.

The Julia original loops over every ray and pixel; here the computation is
vectorised over radii and image rows/columns (and over blocks of angles) with
NumPy, but the arithmetic is the same, so both implementations agree up to
floating point rounding.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["RadonTransform"]


class RadonTransform:
    """Sampled Radon transform.

    Parameters
    ----------
    radii:
        Number of equispaced radii ``t`` (rows of the sinogram).
    angles:
        Number of equispaced angles ``theta`` in ``[0, 2*pi)`` (columns of the
        sinogram).
    width:
        Width of the integration strip.  ``0.0`` gives classical line
        integrals.

    Calling the object with a 2-D array returns the sinogram of shape
    ``(radii, angles)``.

    Examples
    --------
    >>> R = RadonTransform(101, 4)
    >>> S = R(np.ones((10, 10)))
    >>> S.shape
    (101, 4)
    """

    def __init__(self, radii: int, angles: int, width: float = 0.0):
        if radii <= 0:
            raise ValueError("non-positive number of radii")
        if angles <= 0:
            raise ValueError("non-positive number of angles")
        if width < 0.0:
            raise ValueError("negative width")
        self.radii = int(radii)
        self.angles = int(angles)
        self.width = float(width)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RadonTransform(radii={self.radii}, angles={self.angles}, width={self.width})"

    # ------------------------------------------------------------------
    def radii_grid(self) -> np.ndarray:
        """The sampled radii ``t_j``, ``j = 0, ..., radii - 1``."""
        j = np.arange(self.radii, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (2 + self.width) * j / (self.radii - 1) - 1 - self.width / 2

    def angles_grid(self) -> np.ndarray:
        """The sampled angles ``theta_k = 2*pi*k/angles``."""
        k = np.arange(self.angles, dtype=float)
        return 2 * np.pi * k / self.angles

    # ------------------------------------------------------------------
    def __call__(self, image, angle_block: int = 16) -> np.ndarray:
        """Compute the sinogram of ``image``.

        Parameters
        ----------
        image:
            2-D array (rows = y, columns = x).  Any real dtype is accepted and
            converted to ``float64``.
        angle_block:
            Number of angles processed at once.  Only affects speed and
            memory, not the result.
        """
        data = np.asarray(image, dtype=float)
        if data.ndim != 2:
            raise ValueError("image must be a 2-D array")
        phantom = _Phantom(data)

        t = self.radii_grid()
        theta = self.angles_grid()
        S = np.zeros((self.radii, self.angles))

        horizontal = ((np.pi / 4 <= theta) & (theta < 3 * np.pi / 4)) | (
            (5 * np.pi / 4 < theta) & (theta <= 7 * np.pi / 4)
        )
        for is_horizontal, idx in ((False, np.flatnonzero(~horizontal)), (True, np.flatnonzero(horizontal))):
            for start in range(0, len(idx), max(1, angle_block)):
                block = idx[start : start + angle_block]
                if is_horizontal:
                    S[:, block] = _integrate_horizontal_rays(phantom, t, theta[block], self.width)
                else:
                    S[:, block] = _integrate_vertical_rays(phantom, t, theta[block], self.width)
        return S


# ----------------------------------------------------------------------
class _Phantom:
    """Image together with its embedding into the unit disc."""

    def __init__(self, data: np.ndarray):
        self.data = data
        self.dim_y, self.dim_x = data.shape
        self.pixel_size = math.sqrt(2) / max(data.shape)

    # 1-based index <-> coordinate conversions (as in the Julia code)
    def index_to_x(self, k):
        return (k - (self.dim_x + 1) / 2) * self.pixel_size

    def x_to_index(self, x):
        return x / self.pixel_size + (self.dim_x + 1) / 2

    def index_to_y(self, j):
        return ((self.dim_y + 1) / 2 - j) * self.pixel_size

    def y_to_index(self, y):
        return (self.dim_y + 1) / 2 - y / self.pixel_size


def _integrate_vertical_rays(P: _Phantom, t: np.ndarray, theta: np.ndarray, w: float) -> np.ndarray:
    """Rays that are closer to vertical: iterate over image rows."""
    cos_t = np.cos(theta)[:, None, None]  # (A,1,1)
    sin_t = np.sin(theta)[:, None, None]
    T = t[None, :, None]  # (1,R,1)
    rows = np.arange(1, P.dim_y + 1)
    y = P.index_to_y(rows)[None, None, :]  # (1,1,Y)

    tau = (T * sin_t - y) / cos_t
    x = T * cos_t + tau * sin_t
    x_width = np.abs(w / cos_t / 2)
    first = np.floor(P.x_to_index(x - x_width)).astype(np.int64)
    last = np.ceil(P.x_to_index(x + x_width)).astype(np.int64)
    lo = np.maximum(first, 1)
    hi = np.minimum(last, P.dim_x)

    S = np.zeros((len(theta), len(t)))
    n_off = int(max(0, (hi - lo).max() + 1)) if hi.size else 0
    scale = P.pixel_size if w == 0.0 else P.pixel_size**2 / w
    unit_theta = _unit_angle(theta)[:, None, None]
    for off in range(n_off):
        k = lo + off
        valid = k <= hi
        kk = np.clip(k, 1, P.dim_x)
        t_pixel = P.index_to_x(kk) * cos_t + y * sin_t
        unit_t = (T - t_pixel) / P.pixel_size
        weight = _integrate_unit_pixel(unit_t, unit_theta, w / P.pixel_size)
        vals = P.data[rows[None, None, :] - 1, kk - 1]
        S += np.sum(np.where(valid, weight * vals, 0.0), axis=2) * scale
    return S.T


def _integrate_horizontal_rays(P: _Phantom, t: np.ndarray, theta: np.ndarray, w: float) -> np.ndarray:
    """Rays that are closer to horizontal: iterate over image columns."""
    cos_t = np.cos(theta)[:, None, None]
    sin_t = np.sin(theta)[:, None, None]
    T = t[None, :, None]
    cols = np.arange(1, P.dim_x + 1)
    x = P.index_to_x(cols)[None, None, :]

    tau = (x - T * cos_t) / sin_t
    y = T * sin_t - tau * cos_t
    y_width = np.abs(w / sin_t / 2)
    first = np.floor(P.y_to_index(y + y_width)).astype(np.int64)
    last = np.ceil(P.y_to_index(y - y_width)).astype(np.int64)
    lo = np.maximum(first, 1)
    hi = np.minimum(last, P.dim_y)

    S = np.zeros((len(theta), len(t)))
    n_off = int(max(0, (hi - lo).max() + 1)) if hi.size else 0
    scale = P.pixel_size if w == 0.0 else P.pixel_size**2 / w
    unit_theta = _unit_angle(theta)[:, None, None]
    for off in range(n_off):
        j = lo + off
        valid = j <= hi
        jj = np.clip(j, 1, P.dim_y)
        t_pixel = x * cos_t + P.index_to_y(jj) * sin_t
        unit_t = (T - t_pixel) / P.pixel_size
        weight = _integrate_unit_pixel(unit_t, unit_theta, w / P.pixel_size)
        vals = P.data[jj - 1, cols[None, None, :] - 1]
        S += np.sum(np.where(valid, weight * vals, 0.0), axis=2) * scale
    return S.T


def _unit_angle(theta: np.ndarray) -> np.ndarray:
    """Reduce an angle to ``[0, pi/4]`` using the symmetries of the unit pixel."""
    u = np.mod(theta, np.pi / 2)
    return np.where((0 <= u) & (u < np.pi / 4), u, np.pi / 2 - u)


def _integrate_unit_pixel(t, theta, w):
    if w == 0.0:
        return _line_integral_unit_pixel(t, theta)
    return _area_integral_unit_pixel(t, theta, w)


def _line_integral_unit_pixel(t, theta):
    """Length of the intersection of the line ``{x cos + y sin = t}`` with the unit pixel."""
    c, s = np.cos(theta), np.sin(theta)
    line = 1 / c
    t1 = -(c + s) / 2
    t2 = (s - c) / 2
    t3 = -t2
    t4 = -t1
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = line * (t - t1) / (t2 - t1)
        fall = line * (t4 - t) / (t4 - t3)
    line_b = np.broadcast_to(line, np.broadcast(t, theta).shape)
    return np.select(
        [t <= t1, t <= t2, t <= t3, t <= t4],
        [np.zeros_like(rise), rise, line_b, fall],
        default=0.0,
    )


def _area_integral_unit_pixel(t, theta, w):
    return _anti_derivative_area_integral(t + w / 2, theta) - _anti_derivative_area_integral(t - w / 2, theta)


def _anti_derivative_area_integral(t, theta):
    area_triangle = np.tan(theta) / 2
    area_parallelogram = 1 - np.tan(theta)
    c, s = np.cos(theta), np.sin(theta)
    t1 = -(c + s) / 2
    t2 = (s - c) / 2
    t3 = -t2
    t4 = -t1
    with np.errstate(divide="ignore", invalid="ignore"):
        a = area_triangle * ((t - t1) / (t2 - t1)) ** 2
        b = area_triangle + area_parallelogram * (t - t2) / (t3 - t2)
        d = 1 - area_triangle * ((t - t4) / (t4 - t3)) ** 2
    shape = np.broadcast(t, theta).shape
    return np.select(
        [t <= t1, t <= t2, t <= t3, t <= t4],
        [np.zeros(shape), a, np.broadcast_to(b, shape), np.broadcast_to(d, shape)],
        default=1.0,
    )
