"""nrcdt -- Normalized Radon Cumulative Distribution Transforms (Python port).

Python translation of the Julia package ``NormalizedRadonCDT`` accompanying

1. M. Beckmann, R. Beinert, J. Bresch, *Max-Normalized Radon Cumulative
   Distribution Transform for Limited Data Classification*, SSVM 2025.
2. M. Beckmann, R. Beinert, J. Bresch, *Normalized Radon Cumulative
   Distribution Transforms for Invariance and Robustness in Optimal Transport
   Based Image Classification*, arXiv:2506.08761, 2025.

Sub-modules (mirroring the Julia files in ``src/``):

* :mod:`nrcdt.radon_transform`      -- ``RadonTransform``
* :mod:`nrcdt.radon_cdt`            -- ``RadonCDT`` and normalisations
* :mod:`nrcdt.test_images`          -- academic shapes, ``render``, dataset helpers
* :mod:`nrcdt.data_transformations` -- random affine transformations and noise
* :mod:`nrcdt.classify`             -- nearest-neighbour / SVM evaluation, plots
* :mod:`nrcdt.datasets`             -- MNIST download and CASIA selection loader
"""

from ._random import get_rng, seed
from .radon_transform import RadonTransform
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
from . import test_images, data_transformations, classify, datasets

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
    "classify",
    "datasets",
]
