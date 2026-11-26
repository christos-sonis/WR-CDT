"""Random affine transformations and noise models for grey-value images.

Python port of ``src/DataTransformations.jl``.  All transformations are
callable objects; their constructor arguments are ``(low, high)`` tuples that
describe the interval from which the actual parameter is drawn uniformly at
random every time the object is applied to an image.

The affine part reproduces the behaviour of the Julia package ``Augmentor``
(``Zoom``, ``Rotate``, ``ShearX``/``ShearY`` followed by ``CropSize``):

* every operation acts about the image centre,
* the image is re-sampled with bilinear interpolation,
* values outside the image are obtained by clamping the sampling coordinates
  to the image (``Flat()`` extrapolation),
* scaling, rotation and the (combined) shearing are applied one after the
  other, each re-sampling the previous result, and finally the image is
  shifted circularly.

Noise models (Mikado sticks, salt dots, dark bars) are rendered with Cairo in
the same way as the academic shapes; elastic noise re-samples the image along
sinusoidally displaced rows and columns with periodic bilinear interpolation.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from ._random import get_rng
from .test_images import _new_drawing, stroke_device, surface_to_gray

__all__ = [
    "RandomAffineTransformation",
    "MikadoNoise",
    "SaltNoise",
    "BarNoise",
    "ElasticNoise",
    "affine_warp",
    "zoom",
    "rotate",
    "shear",
    "translate",
]

Interval = Tuple[float, float]
IntInterval = Tuple[int, int]


def _randu(bounds: Interval, rng) -> float:
    a, b = bounds
    return (b - a) * rng.random() + a


def _randi(bounds: IntInterval, rng) -> int:
    a, b = bounds
    return int(rng.integers(a, b + 1))


# ----------------------------------------------------------------------
# Affine transformations (Augmentor semantics)
# ----------------------------------------------------------------------
def affine_warp(image: np.ndarray, linear: np.ndarray) -> np.ndarray:
    """Re-sample ``image`` under the linear map ``linear`` acting about the centre.

    ``linear`` is a 2x2 matrix acting on ``(row, col)`` offsets from the image
    centre.  The output pixel ``p`` takes the value of the input at
    ``inv(linear) @ (p - c) + c``, sampled with bilinear interpolation and
    clamped coordinates (this is exactly what Augmentor's ``InvWarpedView``
    with ``Flat()`` extrapolation computes).
    """
    image = np.asarray(image, dtype=float)
    n, m = image.shape
    # Augmentor rounds the coefficients of the transformation to 15 digits
    linear = np.round(np.asarray(linear, dtype=float), 15)
    inv = np.linalg.inv(linear)
    c = np.array([(n - 1) / 2.0, (m - 1) / 2.0])
    rows, cols = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    d0 = rows - c[0]
    d1 = cols - c[1]
    src0 = inv[0, 0] * d0 + inv[0, 1] * d1 + c[0]
    src1 = inv[1, 0] * d0 + inv[1, 1] * d1 + c[1]
    return map_coordinates(image, [src0, src1], order=1, mode="nearest")


def zoom(image, sx: float, sy: float) -> np.ndarray:
    """``augment(I, Zoom(sy, sx))``: scale columns by ``sx`` and rows by ``sy`` about the centre."""
    return affine_warp(image, np.array([[sy, 0.0], [0.0, sx]]))


def rotate(image, degrees: float) -> np.ndarray:
    """``augment(I, Rotate(deg) |> CropSize(size(I)))``: rotate about the centre (angle in degrees)."""
    a = math.radians(degrees)
    return affine_warp(image, np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]))


def shear(image, deg_x: float, deg_y: float) -> np.ndarray:
    """``augment(I, ShearX(a) |> ShearY(b) |> CropSize(size(I)))`` (angles in degrees)."""
    tx = math.tan(-math.radians(deg_x))
    ty = math.tan(-math.radians(deg_y))
    shear_x = np.array([[1.0, 0.0], [tx, 1.0]])
    shear_y = np.array([[1.0, ty], [0.0, 1.0]])
    return affine_warp(image, shear_y @ shear_x)


def translate(image, x: int, y: int) -> np.ndarray:
    """``circshift(I, (-y, x))``: circular shift by ``x`` pixels right and ``y`` pixels up."""
    return np.roll(np.asarray(image, dtype=float), shift=(-y, x), axis=(0, 1))


class RandomAffineTransformation:
    """Random anisotropic scaling, rotation, shearing and circular shift.

    Parameters (all intervals ``(low, high)``):

    scale_x, scale_y:
        Scaling factors (``>= 0``).
    rotate:
        Rotation angle in degrees.
    shear_x, shear_y:
        Shearing angles in degrees.
    shift_x, shift_y:
        Integer circular shifts in pixels.

    Calling the object with an image draws fresh random parameters and
    returns the transformed image.
    """

    def __init__(
        self,
        scale_x: Interval = (1.0, 1.0),
        scale_y: Interval = (1.0, 1.0),
        rotate: Interval = (0.0, 0.0),
        shear_x: Interval = (0.0, 0.0),
        shear_y: Interval = (0.0, 0.0),
        shift_x: IntInterval = (0, 0),
        shift_y: IntInterval = (0, 0),
    ):
        if not (0 <= scale_x[0] <= scale_x[1]):
            raise ValueError("inconsistent x scaling")
        if not (0 <= scale_y[0] <= scale_y[1]):
            raise ValueError("inconsistent y scaling")
        if not (rotate[0] <= rotate[1]):
            raise ValueError("inconsistent rotating")
        if not (shear_x[0] <= shear_x[1]):
            raise ValueError("inconsistent x shearing")
        if not (shear_y[0] <= shear_y[1]):
            raise ValueError("inconsistent y shearing")
        if not (shift_x[0] <= shift_x[1]):
            raise ValueError("inconsistent x translating")
        if not (shift_y[0] <= shift_y[1]):
            raise ValueError("inconsistent y translating")
        self.scaling_x = tuple(map(float, scale_x))
        self.scaling_y = tuple(map(float, scale_y))
        self.rotating = tuple(map(float, rotate))
        self.shearing_x = tuple(map(float, shear_x))
        self.shearing_y = tuple(map(float, shear_y))
        self.translating_x = tuple(map(int, shift_x))
        self.translating_y = tuple(map(int, shift_y))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"RandomAffineTransformation(scale_x={self.scaling_x}, scale_y={self.scaling_y}, "
            f"rotate={self.rotating}, shear_x={self.shearing_x}, shear_y={self.shearing_y}, "
            f"shift_x={self.translating_x}, shift_y={self.translating_y})"
        )

    def __call__(self, image, rng=None) -> np.ndarray:
        rng = get_rng(rng)
        I = np.asarray(image, dtype=float)
        I = zoom(I, _randu(self.scaling_x, rng), _randu(self.scaling_y, rng))
        I = rotate(I, _randu(self.rotating, rng))
        I = shear(I, _randu(self.shearing_x, rng), _randu(self.shearing_y, rng))
        I = translate(I, _randi(self.translating_x, rng), _randi(self.translating_y, rng))
        return I


# ----------------------------------------------------------------------
# Cairo-rendered noise
# ----------------------------------------------------------------------
def _noise_drawing(size: tuple[int, int]):
    """``initiate_luxor_drawing(size)`` of the Julia noise code: ``size = (rows, cols)``."""
    y, x = size
    surface, cr = _new_drawing(x, y)
    cr.set_source_rgb(1, 1, 1)
    cr.scale(x / 2.0, y / 2.0)
    return surface, cr


class _Noise:
    def render(self, size: tuple[int, int], rng=None) -> np.ndarray:
        """Render only the noise pattern (white on black) for an image of ``size = (rows, cols)``."""
        rng = get_rng(rng)
        surface, cr = _noise_drawing(size)
        self._draw(cr, rng)
        return surface_to_gray(surface)

    def _draw(self, cr, rng):  # pragma: no cover - abstract
        raise NotImplementedError


class MikadoNoise(_Noise):
    """Random short line segments ("sticks") added to the image (by point-wise maximum).

    Parameters
    ----------
    sticks:
        Interval for the number of sticks.
    length:
        Interval for the stick length in normalised units (image = ``[-1, 1]``).
    width:
        Interval for the line width in pixels.
    """

    def __init__(self, sticks: IntInterval = (10, 15), length: Interval = (0.125, 0.25), width: Interval = (2.0, 2.0)):
        if not (0 <= sticks[0] <= sticks[1]):
            raise ValueError("inconsistent stick number")
        if not (0 <= length[0] <= length[1]):
            raise ValueError("inconsistent length")
        if not (0 <= width[0] <= width[1]):
            raise ValueError("inconsistent width")
        self.sticks = tuple(map(int, sticks))
        self.length = tuple(map(float, length))
        self.width = tuple(map(float, width))

    def __call__(self, image, rng=None) -> np.ndarray:
        I = np.asarray(image, dtype=float)
        E = self.render(I.shape, rng)
        return np.maximum(I, E)

    def _draw(self, cr, rng):
        for _ in range(_randi(self.sticks, rng)):
            direction = ("vertical", "horizontal", "diagonal_up", "diagonal_down")[int(rng.integers(0, 4))]
            length = _randu(self.length, rng)
            cr.set_line_width(_randu(self.width, rng))
            _stick_path(cr, direction, length, rng)
            stroke_device(cr)


def _stick_path(cr, direction: str, length: float, rng) -> None:
    x, y = (2 - length) * (rng.random(2) - 0.5)
    h = length / (2 * math.sqrt(2))
    cr.new_path()
    if direction == "vertical":
        cr.move_to(x, y + length / 2)
        cr.line_to(x, y - length / 2)
    elif direction == "horizontal":
        cr.move_to(x + length / 2, y)
        cr.line_to(x - length / 2, y)
    elif direction == "diagonal_up":
        cr.move_to(x - h, y - h)
        cr.line_to(x + h, y + h)
    elif direction == "diagonal_down":
        cr.move_to(x - h, y + h)
        cr.line_to(x + h, y - h)


class SaltNoise(_Noise):
    """Random white dots added to the image (by point-wise maximum).

    Parameters
    ----------
    dots:
        Interval for the number of dots.
    width:
        Interval for the dot diameter in normalised units (image = ``[-1, 1]``,
        so ``3/128`` is a 3 pixel dot on a 256 pixel image).
    """

    def __init__(self, dots: IntInterval = (10, 15), width: Interval = (1e-5, 1e-5)):
        if not (0 <= dots[0] <= dots[1]):
            raise ValueError("inconsistent dot number")
        if not (0 <= width[0] <= width[1]):
            raise ValueError("inconsistent width")
        self.dots = tuple(map(int, dots))
        self.width = tuple(map(float, width))

    def __call__(self, image, rng=None) -> np.ndarray:
        I = np.asarray(image, dtype=float)
        E = self.render(I.shape, rng)
        return np.maximum(I, E)

    def _draw(self, cr, rng):
        for _ in range(_randi(self.dots, rng)):
            width = _randu(self.width, rng)
            x, y = (2 - width) * (rng.random(2) - 0.5)
            cr.new_path()
            cr.arc(x, y, width / 2, 0, math.pi / 2)
            cr.arc(x, y, width / 2, math.pi / 2, math.pi)
            cr.arc(x, y, width / 2, math.pi, 3 * math.pi / 2)
            cr.arc(x, y, width / 2, 3 * math.pi / 2, 2 * math.pi)
            cr.close_path()
            cr.fill()


class BarNoise(_Noise):
    """Random vertical black bars occluding the image (by point-wise minimum).

    Parameters
    ----------
    bars:
        Interval for the number of bars.
    width:
        Interval for the bar width in pixels.
    """

    def __init__(self, bars: IntInterval = (2, 5), width: Interval = (2.0, 2.0)):
        if not (0 <= bars[0] <= bars[1]):
            raise ValueError("inconsistent bar number")
        if not (0 <= width[0] <= width[1]):
            raise ValueError("inconsistent width")
        self.bars = tuple(map(int, bars))
        self.width = tuple(map(float, width))

    def __call__(self, image, rng=None) -> np.ndarray:
        I = np.asarray(image, dtype=float)
        E = 1.0 - self.render(I.shape, rng)
        return np.minimum(I, E)

    def _draw(self, cr, rng):
        for _ in range(_randi(self.bars, rng)):
            width = _randu(self.width, rng)
            x = (2 - width) * (rng.random() - 0.5)
            cr.set_line_width(width)
            cr.new_path()
            cr.move_to(x, 1.0)
            cr.line_to(x, -1.0)
            stroke_device(cr)


# ----------------------------------------------------------------------
# Elastic noise
# ----------------------------------------------------------------------
class ElasticNoise:
    """Small non-linear deformation: rows and columns are shifted sinusoidally.

    ``J[j, k] = I(k + a_x sin(2 pi f_x j / n_y + p_x), j + a_y cos(2 pi f_y k / n_x + p_y))``
    with periodic bilinear interpolation (1-based ``j``, ``k`` as in Julia).
    Amplitudes are in pixels, frequencies in cycles per image, phases in radians.
    """

    def __init__(
        self,
        amplitude_x: Interval = (0.0, 0.0),
        amplitude_y: Interval = (0.0, 0.0),
        frequency_x: Interval = (1.0, 1.0),
        frequency_y: Interval = (1.0, 1.0),
        phase_x: Interval = (0.0, 0.0),
        phase_y: Interval = (0.0, 0.0),
    ):
        if not (0 <= amplitude_x[0] <= amplitude_x[1]):
            raise ValueError("inconsistent x amplitude")
        if not (0 <= amplitude_y[0] <= amplitude_y[1]):
            raise ValueError("inconsistent y amplitude")
        if not (0 <= frequency_x[0] <= frequency_x[1]):
            raise ValueError("inconsistent x frequency")
        if not (0 <= frequency_y[0] <= frequency_y[1]):
            raise ValueError("inconsistent y frequency")
        if not (phase_x[0] <= phase_x[1]):
            raise ValueError("inconsistent x phase")
        if not (phase_y[0] <= phase_y[1]):
            raise ValueError("inconsistent y phase")
        self.amplitude_x = tuple(map(float, amplitude_x))
        self.amplitude_y = tuple(map(float, amplitude_y))
        self.frequency_x = tuple(map(float, frequency_x))
        self.frequency_y = tuple(map(float, frequency_y))
        self.phase_x = tuple(map(float, phase_x))
        self.phase_y = tuple(map(float, phase_y))

    def __call__(self, image, rng=None) -> np.ndarray:
        rng = get_rng(rng)
        I = np.asarray(image, dtype=float)
        dim_y, dim_x = I.shape
        ax = _randu(self.amplitude_x, rng)
        ay = _randu(self.amplitude_y, rng)
        fx = _randu(self.frequency_x, rng)
        fy = _randu(self.frequency_y, rng)
        px = _randu(self.phase_x, rng)
        py = _randu(self.phase_y, rng)
        j = np.arange(1, dim_y + 1)[:, None]
        k = np.arange(1, dim_x + 1)[None, :]
        x = k + ax * np.sin(2 * np.pi * fx * j / dim_y + px)
        y = j + ay * np.cos(2 * np.pi * fy * k / dim_x + py)
        return periodic_bilinear_interpolation(x, y, I)


def periodic_bilinear_interpolation(x, y, I: np.ndarray) -> np.ndarray:
    """Bilinear interpolation at 1-based coordinates ``(x, y)`` with periodic boundary."""
    dim_y, dim_x = I.shape
    x1 = np.floor(x).astype(int)
    x2 = x1 + 1
    y1 = np.floor(y).astype(int)
    y2 = y1 + 1
    px1, px2 = np.mod(x1 - 1, dim_x), np.mod(x2 - 1, dim_x)
    py1, py2 = np.mod(y1 - 1, dim_y), np.mod(y2 - 1, dim_y)
    z = (x2 - x) * (y2 - y) * I[py1, px1]
    z = z + (x2 - x) * (y - y1) * I[py2, px1]
    z = z + (x - x1) * (y2 - y) * I[py1, px2]
    z = z + (x - x1) * (y - y1) * I[py2, px2]
    return z
