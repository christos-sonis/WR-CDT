"""Rendering of academic test images and helpers for building datasets.

Python port of ``src/TestImages.jl``.  Shapes are described by small classes
and rendered to grey-value images with Cairo (via ``pycairo``), exactly like
the Julia code does with Luxor.  Two conventions of Luxor/Cairo.jl are
reproduced deliberately:

* Coordinates are normalised so that the image covers ``[-1, 1]^2`` (after
  ``scale(width/2, height/2)``), the origin is the image centre and the
  ``y``-axis points downwards.
* Line widths are given in **device pixels**: Cairo.jl resets the current
  transformation to the identity before every stroke, so the pen is always a
  circle of ``width`` pixels regardless of the current scaling/rotation.

The rendered images are ``float64`` arrays in ``[0, 1]`` with ``image[row,
col]`` (row = ``y``, col = ``x``), black background and white shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cairo
import numpy as np

from ._random import get_rng

__all__ = [
    "Shape",
    "BaseShape",
    "ComposedShape",
    "Circle",
    "Polygon",
    "Triangle",
    "Square",
    "Star",
    "Empty",
    "OrbAndCross",
    "Shield",
    "render",
    "extend_image",
    "generate_academic_classes",
    "generate_ml_classes",
    "shuffle_data",
    "imresize",
    "stroke_device",
    "surface_to_gray",
]


# ----------------------------------------------------------------------
# Cairo helpers
# ----------------------------------------------------------------------
def stroke_device(cr: cairo.Context) -> None:
    """Stroke the current path with the line width measured in device pixels.

    This mimics ``Cairo.stroke`` of Cairo.jl (used by Luxor's ``strokepath``),
    which temporarily resets the transformation matrix before stroking.
    """
    cr.save()
    cr.identity_matrix()
    cr.stroke()
    cr.restore()


def surface_to_gray(surface: cairo.ImageSurface) -> np.ndarray:
    """Convert an ARGB32 Cairo surface to a grey-value ``float64`` image.

    The conversion follows ``Gray{Float64}.(image_as_matrix())`` in Julia:
    ``0.299 R + 0.587 G + 0.114 B`` of the (non-premultiplied) 8-bit colour
    channels.
    """
    surface.flush()
    w, h = surface.get_width(), surface.get_height()
    stride = surface.get_stride()
    buf = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape(h, stride)[:, : 4 * w]
    px = buf.reshape(h, w, 4).astype(np.float64)
    # Cairo stores ARGB32 as native-endian 32-bit words; on little endian
    # machines the byte order is B, G, R, A.
    if np.little_endian:
        b, g, r, a = px[..., 0], px[..., 1], px[..., 2], px[..., 3]
    else:  # pragma: no cover
        a, r, g, b = px[..., 0], px[..., 1], px[..., 2], px[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        # undo alpha premultiplication (alpha is 255 everywhere for our drawings)
        scale = np.where(a > 0, 255.0 / np.maximum(a, 1), 0.0)
    r, g, b = (np.minimum(c * scale, 255.0) / 255.0 for c in (r, g, b))
    return 0.299 * r + 0.587 * g + 0.114 * b


def _new_drawing(width_px: int, height_px: int) -> tuple[cairo.ImageSurface, cairo.Context]:
    """``Drawing(w, h, :png)`` + ``origin()`` + ``background("black")``."""
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(width_px), int(height_px))
    cr = cairo.Context(surface)
    cr.translate(width_px / 2.0, height_px / 2.0)
    cr.save()
    cr.set_source_rgb(0.0, 0.0, 0.0)
    cr.paint()
    cr.restore()
    return surface, cr


def _circle_path(cr: cairo.Context, x: float, y: float, r: float) -> None:
    """Luxor's ``circle``: four quarter arcs and ``closepath``."""
    cr.new_path()
    cr.arc(x, y, r, 0, math.pi / 2)
    cr.arc(x, y, r, math.pi / 2, math.pi)
    cr.arc(x, y, r, math.pi, 3 * math.pi / 2)
    cr.arc(x, y, r, 3 * math.pi / 2, 2 * math.pi)
    cr.close_path()


def _ngon_path(cr: cairo.Context, x: float, y: float, radius: float, sides: int) -> None:
    """Luxor's ``ngon`` with orientation 0: vertices at angles ``n*2pi/sides``."""
    pts = [
        (x + math.cos(n * 2 * math.pi / sides) * radius, y + math.sin(n * 2 * math.pi / sides) * radius)
        for n in range(1, sides + 1)
    ]
    cr.new_path()
    cr.move_to(*pts[0])
    for p in pts[1:]:
        cr.line_to(*p)
    cr.close_path()


# ----------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------
class Shape:
    """Base class of all shapes."""

    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def draw(self, cr: cairo.Context) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    # local transform helpers (Luxor: rotate(-phi); scale(x, y) and inverse)
    def _apply_local_transform(self, cr: cairo.Context) -> None:
        x, y = self.scale
        cr.rotate(-self.rotation)
        cr.scale(x, y)

    def _annul_local_transform(self, cr: cairo.Context) -> None:
        x, y = self.scale
        cr.scale(1 / x, 1 / y)
        cr.rotate(self.rotation)


class BaseShape(Shape):
    """Marker base class for elementary shapes."""


class ComposedShape(Shape):
    """Marker base class for shapes composed of base shapes."""


@dataclass(frozen=True)
class Circle(BaseShape):
    """Circle of radius 0.75 (in normalised coordinates)."""

    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def draw(self, cr: cairo.Context) -> None:
        self._apply_local_transform(cr)
        cr.set_source_rgb(0, 0, 0)
        _circle_path(cr, 0, 0, 0.75)
        cr.fill()
        cr.set_source_rgb(1, 1, 1)
        _circle_path(cr, 0, 0, 0.75)
        stroke_device(cr)
        self._annul_local_transform(cr)


@dataclass(frozen=True)
class Polygon(BaseShape):
    """Regular polygon with ``edges`` vertices on the circle of radius 0.75."""

    edges: int
    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self):
        if self.edges <= 0:
            raise ValueError("negative edges")

    def draw(self, cr: cairo.Context) -> None:
        self._apply_local_transform(cr)
        cr.set_source_rgb(0, 0, 0)
        _ngon_path(cr, 0, 0, 0.75, self.edges)
        cr.fill()
        cr.set_source_rgb(1, 1, 1)
        _ngon_path(cr, 0, 0, 0.75, self.edges)
        stroke_device(cr)
        self._annul_local_transform(cr)


def Triangle(rotation: float = 0.0, scale: tuple[float, float] = (1.0, 1.0)) -> Polygon:  # noqa: N802
    """Regular triangle (a :class:`Polygon` with 3 edges, one vertex pointing up)."""
    return Polygon(3, rotation + math.pi / 2, scale)


def Square(rotation: float = 0.0, scale: tuple[float, float] = (1.0, 1.0)) -> Polygon:  # noqa: N802
    """Axis-aligned square (a :class:`Polygon` with 4 edges)."""
    return Polygon(4, rotation + math.pi / 4, scale)


@dataclass(frozen=True)
class Star(BaseShape):
    """Star made of ``rays`` line segments from the centre to the circle of radius 0.75."""

    rays: int
    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self):
        if self.rays <= 0:
            raise ValueError("negative rays")

    def draw(self, cr: cairo.Context) -> None:
        self._apply_local_transform(cr)
        if self.rays > 0:
            cr.set_source_rgb(1, 1, 1)
            cr.new_path()
            for k in range(1, self.rays + 1):
                cr.move_to(0, 0)
                cr.line_to(0.75 * math.sin(k * 2 * math.pi / self.rays), -0.75 * math.cos(k * 2 * math.pi / self.rays))
            stroke_device(cr)
        self._annul_local_transform(cr)


@dataclass(frozen=True)
class Empty(BaseShape):
    """Draws nothing; useful as a placeholder component."""

    def draw(self, cr: cairo.Context) -> None:
        return None


@dataclass(frozen=True)
class OrbAndCross(ComposedShape):
    """A vertical crosspiece with an ``orb`` (bottom) and a ``cross`` (top) shape."""

    orb: BaseShape
    cross: BaseShape
    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def draw(self, cr: cairo.Context) -> None:
        self._apply_local_transform(cr)
        # crosspiece
        cr.set_source_rgb(1, 1, 1)
        cr.new_path()
        cr.move_to(0, -0.5)
        cr.line_to(0, 0.5)
        stroke_device(cr)
        # orb
        cr.translate(0, 0.5)
        cr.scale(0.5, 0.5)
        self.orb.draw(cr)
        cr.scale(2, 2)
        cr.translate(0, -0.5)
        # cross
        cr.translate(0, -0.5)
        cr.scale(0.5, 0.5)
        self.cross.draw(cr)
        cr.scale(2, 2)
        cr.translate(0, 0.5)
        self._annul_local_transform(cr)


@dataclass(frozen=True)
class Shield(ComposedShape):
    """A shield outline with an ``emblem`` shape inside."""

    emblem: BaseShape
    rotation: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)

    def draw(self, cr: cairo.Context) -> None:
        self._apply_local_transform(cr)
        cr.set_source_rgb(1, 1, 1)
        cr.new_path()
        cr.move_to(-0.75, -0.75)
        cr.line_to(-0.75, -0.5)
        cr.curve_to(-0.75, 0.5, 0, 0.75, 0, 0.75)
        cr.curve_to(0, 0.75, 0.75, 0.5, 0.75, -0.5)
        cr.line_to(0.75, -0.75)
        cr.close_path()
        stroke_device(cr)
        # emblem
        cr.translate(0, -0.125)
        cr.scale(0.5, 0.5)
        self.emblem.draw(cr)
        cr.scale(2, 2)
        cr.translate(0, 0.125)
        self._annul_local_transform(cr)


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
def render(shape: Shape, size: tuple[int, int] = (128, 128), width: float = 2) -> np.ndarray:
    """Render ``shape`` to a grey-value image.

    Parameters
    ----------
    shape:
        Any :class:`Shape`.
    size:
        ``(x, y)`` = (width, height) of the drawing in pixels, as in the Julia
        code (``Drawing(x, y)``).  The returned array has shape ``(y, x)``.
    width:
        Line width in pixels.
    """
    x, y = size
    surface, cr = _new_drawing(x, y)
    cr.set_line_width(width)
    cr.scale(x / 2.0, y / 2.0)
    shape.draw(cr)
    return surface_to_gray(surface)


# ----------------------------------------------------------------------
# Dataset helpers
# ----------------------------------------------------------------------
def extend_image(image, shape) -> np.ndarray:
    """Embed ``image`` into a black image of the given ``shape`` (int or ``(rows, cols)``).

    The placement follows the Julia code, which computes the 1-based start
    index ``max((new - old) ÷ 2, 1)``; consequently the image is placed one
    pixel up/left of the exact centre whenever the padding is at least two
    pixels.  This is kept for compatibility with the published experiments.
    """
    if isinstance(shape, (int, np.integer)):
        shape = (int(shape), int(shape))
    image = np.asarray(image, dtype=float)
    dim_y, dim_x = image.shape
    if dim_y > shape[0] or dim_x > shape[1]:
        raise ValueError("dimension mismatch")
    out = np.zeros(shape)
    id_x = max((shape[1] - dim_x) // 2, 1) - 1
    id_y = max((shape[0] - dim_y) // 2, 1) - 1
    out[id_y : id_y + dim_y, id_x : id_x + dim_x] = image
    return out


def generate_academic_classes(images: Sequence[np.ndarray], labels: Sequence, class_size: int = 10, shuffle: bool = False, rng=None):
    """Duplicate every template ``class_size`` times.

    Returns ``(classes, labels)`` where ``classes`` is a list of images (copies
    of the templates, ordered class by class) and ``labels`` the matching
    array of labels.  With ``shuffle=True`` both are permuted jointly.
    """
    classes, out_labels = [], []
    for img, lab in zip(images, labels):
        for _ in range(class_size):
            classes.append(np.array(img, dtype=float, copy=True))
            out_labels.append(lab)
    out_labels = np.asarray(out_labels)
    if shuffle:
        return shuffle_data(classes, out_labels, rng=rng)
    return classes, out_labels


def shuffle_data(classes: Sequence[np.ndarray], labels, rng=None):
    """Jointly permute a list of images and its labels."""
    rng = get_rng(rng)
    p = rng.permutation(len(classes))
    return [classes[i] for i in p], np.asarray(labels)[p]


def imresize(image, ratio: float = 2.0) -> np.ndarray:
    """``ImageTransformations.imresize(img; ratio)`` with bilinear interpolation.

    New size is ``ceil(size * ratio)``; the outer corners of both images are
    mapped onto each other and the values are obtained by bilinear
    interpolation (coordinates clamped to the image when down-scaling, as in
    the Julia implementation).
    """
    from scipy.ndimage import map_coordinates

    image = np.asarray(image, dtype=float)
    old = np.array(image.shape)
    new = np.ceil(old * ratio).astype(int)
    sf = old / new
    coords = []
    for d in range(2):
        i = np.arange(1, new[d] + 1)
        # 1-based coordinate in the original image
        c = sf[d] * i + (1 - 0.5 - sf[d] * (1 - 0.5))
        if not np.all(sf >= 1):
            c = np.clip(c, 1, old[d])
        coords.append(c - 1)  # 0-based
    grid = np.meshgrid(*coords, indexing="ij")
    return map_coordinates(image, grid, order=1, mode="nearest")


def generate_ml_classes(trainset, labels: Sequence[int], size_classes: int, thres: float = 0.5, target_size: int = 128, ratio: float = 2.0):
    """Build the (untransformed) LinMNIST-style dataset from an MNIST split.

    Parameters
    ----------
    trainset:
        Object with attributes ``features`` (array ``(N, 28, 28)`` of floats in
        ``[0, 1]``) and ``targets`` (array ``(N,)``), e.g. the result of
        :func:`nrcdt.datasets.load_mnist`.
    labels:
        Digits to select, e.g. ``[1, 5, 7]``.
    size_classes:
        Number of samples per digit (the first ones in dataset order).
    thres:
        Pixels below this threshold are set to zero.
    target_size, ratio:
        Every digit is up-scaled by ``ratio`` (bilinear) and embedded into a
        ``target_size x target_size`` black image.

    Returns ``(images, targets)`` where ``images`` is a list of arrays.
    """
    targets = np.asarray(trainset.targets)
    pos = []
    for lab in labels:
        idx = np.flatnonzero(targets == lab)
        if len(idx) < size_classes:
            raise ValueError(f"not enough samples of class {lab}")
        pos.extend(idx[:size_classes].tolist())
    pos = np.asarray(pos)
    feats = np.asarray(trainset.features, dtype=float)[pos]
    feats = np.where(feats < thres, 0.0, feats)
    images = [extend_image(imresize(f, ratio=ratio), target_size) for f in feats]
    return images, targets[pos]
