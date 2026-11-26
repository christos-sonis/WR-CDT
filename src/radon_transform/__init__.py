"""radon_transform -- the sampled Radon transform of grey-value images, shared by the R-CDT, the NR-CDTs and the WR-CDT.

Modules
  equispaced   ``RadonTransform`` of NormalizedRadonCDT.jl's Python port ``nrcdt`` 0.1.0 (Beckmann, Beinert, Bresch;
               MIT licence, see LICENSE in this folder), at a number of equispaced angles 2 pi k / n; copied
               unchanged from ``nrcdt/radon_transform.py``
  explicit     ``RadonTransform`` at a number of equispaced angles or at an array of explicit angles (a subclass
               of the former; the WR-CDT needs the transform at adapted directions)

``radon_transform.RadonTransform`` is the class of ``explicit``: with a number of angles it gives the same
sinograms as the original class (``tests/test_radon.py``).  The package ``nrcdt`` uses the original class.
"""

from .equispaced import RadonTransform as EquispacedRadonTransform
from .explicit import RadonTransform

__all__ = ["RadonTransform", "EquispacedRadonTransform"]
