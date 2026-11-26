"""nrcdt's Radon transform at explicit angles.

:class:`radon_transform.equispaced.RadonTransform` (= :class:`nrcdt.RadonTransform`) only takes the *number* of equispaced angles 2 pi k / n.  WR-CDT needs the
same transform at arbitrary (adapted) directions.  :class:`RadonTransform` below accepts either a number of
angles (then it is the original class) or an array of angles in radians.  Only the constructor and
``angles_grid`` differ; the ray integration is inherited unchanged, because it already works for any angle.
With equispaced angles both classes give identical sinograms (``tests/test_radon.py``).
"""

from __future__ import annotations

import numpy as np

from .equispaced import RadonTransform as _NrcdtRadonTransform

__all__ = ["RadonTransform"]


class RadonTransform(_NrcdtRadonTransform):
    """nrcdt's sampled Radon transform; ``angles`` is a number of equispaced angles or an array of angles."""

    def __init__(self, radii: int, angles, width: float = 0.0):
        if np.ndim(angles) == 0:
            super().__init__(radii, angles, width)
            self._theta = None
        else:
            theta = np.asarray(angles, dtype=float).reshape(-1)
            if theta.size == 0 or not np.all(np.isfinite(theta)):
                raise ValueError("finite non-empty angles required")
            super().__init__(radii, theta.size, width)
            self._theta = np.mod(theta, 2 * np.pi)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        if self._theta is None:
            return super().__repr__()
        return f"RadonTransform(radii={self.radii}, angles=<{self.angles} explicit angles>, width={self.width})"

    def angles_grid(self) -> np.ndarray:
        """The sampled angles: ``2 pi k / angles`` or the explicit angles mod 2 pi."""
        if self._theta is None:
            return super().angles_grid()
        return self._theta.copy()
