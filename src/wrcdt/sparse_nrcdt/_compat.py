"""Helpers that reproduce the Julia semantics the translation relies on.

* ``linrange`` mirrors ``collect(range(a, b; length=n))``.  Julia evaluates such
  ranges in twice precision, so every element is the correctly rounded value of
  ``a + (b - a) * i / (n - 1)``.  ``numpy.linspace`` can be one ulp off; using
  exact rational arithmetic reproduces Julia's grid points.
* ``vec`` / ``unvec`` are Julia's column-major ``vec`` and ``reshape``.
* ``julia_string`` formats scalars like Julia's ``string`` so that exported CSV
  files have the same text format as the Julia exports (``true``, ``1.0e-5``).
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


class ArgumentError(ValueError):
    """Julia ``ArgumentError``."""


class DimensionMismatch(ValueError):
    """Julia ``DimensionMismatch``."""


def linrange(start: float, stop: float, length: int) -> np.ndarray:
    """``collect(range(start, stop; length=length))`` with Julia's rounding."""
    length = int(length)
    if length < 1:
        return np.empty(0)
    if length == 1:
        return np.array([float(start)])
    a, b, d = Fraction(float(start)), Fraction(float(stop)), length - 1
    return np.array([float((a * (d - i) + b * i) / d) for i in range(length)])


def vec(x) -> np.ndarray:
    """Julia ``vec``: column-major flattening."""
    return np.asarray(x).ravel(order="F")


def unvec(x, shape) -> np.ndarray:
    """Julia ``reshape``: column-major reshaping."""
    return np.asarray(x).reshape(shape, order="F")


def rms(x) -> float:
    """``norm(x) / sqrt(length(x))``."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.sum(x * x)) / math.sqrt(x.size))


def julia_string(x) -> str:
    """Format a scalar like Julia's ``string(x)``."""
    if isinstance(x, (bool, np.bool_)):
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "Inf" if x > 0 else "-Inf"
        text = repr(x)
        if "e" in text:
            mantissa, exponent = text.split("e")
            if "." not in mantissa:
                mantissa += ".0"
            return f"{mantissa}e{int(exponent)}"
        return text
    return str(x)
