"""Global random number generator used by the random transformations.

Julia's original code draws from the global RNG (``Random.seed!(42)`` in the
notebooks).  Here a module-level :class:`numpy.random.Generator` plays this
role; :func:`seed` resets it.  Every random transformation also accepts an
explicit ``rng`` argument.

Note that the *sequence* of random numbers differs from Julia even for equal
seeds, so randomly generated datasets are statistically, not bit-wise,
equivalent to the Julia ones.
"""

from __future__ import annotations

import numpy as np

_GLOBAL_RNG = np.random.default_rng()


def seed(value=None) -> np.random.Generator:
    """Re-seed the global generator (analogue of ``Random.seed!``)."""
    global _GLOBAL_RNG
    _GLOBAL_RNG = np.random.default_rng(value)
    return _GLOBAL_RNG


def get_rng(rng=None) -> np.random.Generator:
    """Return ``rng`` if given, otherwise the global generator."""
    if rng is None:
        return _GLOBAL_RNG
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)
