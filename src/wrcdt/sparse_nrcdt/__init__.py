"""Sparse canonical NR-CDT with exact empirical-measure projections and discrete orbit matching.

Python translation of the Julia package ``SparseNRCDT`` 0.3.0 (Jonas Bresch). Module mapping:

=========================  ==========================
Julia (``src/``)           Python (``sparse_nrcdt/``)
=========================  ==========================
``Whitening.jl``           ``whitening.py``
``CanonicalAngles.jl``     ``canonical_angles.py``
``RadonCDTCore.jl``        ``radon_cdt_core.py``
``SparseFeatures.jl``      ``sparse_features.py``
``OrbitClassifier.jl``     ``orbit_classifier.py``
``TestData.jl``            ``test_data.py``
=========================  ==========================

WR-CDT repository: the modules below are copied unchanged; ``orbit_classifier.py`` and
``test_data.py`` are not used by the WR-CDT experiments and were left out, so this file no
longer imports them.  The point-measure implementation is used for the recovery of affine
maps (``wrcdt.recovery``); the classification experiments use the raster pipeline of
``wrcdt.nrcdt``.

Conventions: point clouds are 2 x N arrays (columns are points), quantile profiles are
``q x K`` arrays (rows = quantile levels, columns = directions), and feature vectors are
the column-major (Julia ``vec``) flattening of these profiles.
"""

from ._compat import ArgumentError, DimensionMismatch, julia_string, linrange, rms, unvec, vec
from .canonical_angles import canonical_angles, uniform_angles
from .radon_cdt_core import (cdt_1d, complete_circle, max_nrcdt, nrcdt_matrix, quantile_levels, radon_transform,
                             weighted_quantiles)
from .sparse_features import (DENSE_ORACLE, SPARSE_UNIFORM, SPARSE_WHITENED, FeatureType, SparseConfig,
                              extract_features, feature_vector)
from .whitening import (DiscreteMeasure, RasterImage, affine_pushforward, as_measure, image_moments, rasterize,
                        whiten_image, whiten_measure, whitening_matrix)

__version__ = "0.3.0"

__all__ = ["DiscreteMeasure", "RasterImage", "as_measure", "image_moments", "whitening_matrix",
           "whiten_measure", "whiten_image", "rasterize", "affine_pushforward",
           "uniform_angles", "canonical_angles", "radon_transform", "cdt_1d", "nrcdt_matrix",
           "max_nrcdt", "quantile_levels", "weighted_quantiles", "complete_circle",
           "SparseConfig", "FeatureType", "DENSE_ORACLE", "SPARSE_UNIFORM", "SPARSE_WHITENED",
           "extract_features", "feature_vector",
           "ArgumentError", "DimensionMismatch", "linrange", "vec", "unvec", "rms", "julia_string"]
