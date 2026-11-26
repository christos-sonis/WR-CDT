"""nrcdt -- Normalized Radon Cumulative Distribution Transforms (Python port).

Python translation of the Julia package ``NormalizedRadonCDT`` accompanying

1. M. Beckmann, R. Beinert, J. Bresch, *Max-Normalized Radon Cumulative
   Distribution Transform for Limited Data Classification*, SSVM 2025.
2. M. Beckmann, R. Beinert, J. Bresch, *Normalized Radon Cumulative
   Distribution Transforms for Invariance and Robustness in Optimal Transport
   Based Image Classification*, arXiv:2506.08761, 2025.

Sub-modules (mirroring the Julia files in ``src/``):

* :mod:`radon_transform.equispaced` -- ``RadonTransform`` (a separate package of this repository, see below)
* :mod:`nrcdt.radon_cdt`            -- ``RadonCDT`` and normalisations
* :mod:`nrcdt.test_images`          -- academic shapes, ``render``, dataset helpers
* :mod:`nrcdt.data_transformations` -- random affine transformations and noise
* :mod:`nrcdt.datasets`             -- MNIST download and CASIA selection loader

WR-CDT repository: this package is a copy of the Python port ``nrcdt`` 0.1.0 (MIT licence, see LICENSE in
this folder) with two changes.  (1) The module ``classify`` (nearest-neighbour / SVM evaluation and plots of
the earlier papers) is not used by the WR-CDT experiments and was left out, so its import and its entry in
``__all__`` were removed from this file.  (2) The module ``radon_transform`` is the separate package
``radon_transform`` of this repository (module ``equispaced``, code unchanged), shared with the WR-CDT; this
file and ``radon_cdt.py`` import ``RadonTransform`` from there instead of from ``.radon_transform``.
"""

from ._random import get_rng, seed
from radon_transform.equispaced import RadonTransform
from .radon_cdt import (
    MaxNormRadonCDT,
    MeanNormRadonCDT,
    NormRadonCDT,
    RadonCDT,
    filter_angles,
    max_normalization,
    mean_normalization,
    normalization,
)
from . import test_images, data_transformations, datasets

__version__ = "0.1.0"

__all__ = [
    "seed",
    "get_rng",
    "RadonTransform",
    "RadonCDT",
    "NormRadonCDT",
    "MaxNormRadonCDT",
    "MeanNormRadonCDT",
    "normalization",
    "max_normalization",
    "mean_normalization",
    "filter_angles",
    "test_images",
    "data_transformations",
    "datasets",
]
