"""Sparse canonical NR-CDT with exact empirical-measure projections and discrete orbit matching.

Python translation of the Julia package ``SparseNRCDT`` 0.3.0 (Jonas Bresch), whose
unmodified source is ``affine_metric_pluto/affine_metric_pluto/src/``. Module mapping:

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

Conventions: point clouds are 2 x N arrays (columns are points), quantile profiles are
``q x K`` arrays (rows = quantile levels, columns = directions), and feature vectors are
the column-major (Julia ``vec``) flattening of these profiles.
"""

from ._compat import ArgumentError, DimensionMismatch, julia_string, linrange, rms, unvec, vec
from .canonical_angles import canonical_angles, uniform_angles
from .orbit_classifier import (OrbitTemplate, accuracy, build_templates, classify_1nn, classify_orbit_nn,
                               confusion_matrix, orbit_distance)
from .radon_cdt_core import (cdt_1d, complete_circle, max_nrcdt, nrcdt_matrix, quantile_levels, radon_transform,
                             weighted_quantiles)
from .sparse_features import (DENSE_ORACLE, SPARSE_UNIFORM, SPARSE_WHITENED, FeatureType, SparseConfig,
                              extract_features, feature_vector)
from .test_data import AffineParams, generate_dataset, generate_measure_dataset, render_shape
from .whitening import (DiscreteMeasure, RasterImage, affine_pushforward, as_measure, image_moments, rasterize,
                        whiten_image, whiten_measure, whitening_matrix)

__version__ = "0.3.0"

__all__ = ["DiscreteMeasure", "RasterImage", "as_measure", "image_moments", "whitening_matrix",
           "whiten_measure", "whiten_image", "rasterize", "affine_pushforward",
           "uniform_angles", "canonical_angles", "radon_transform", "cdt_1d", "nrcdt_matrix",
           "max_nrcdt", "quantile_levels", "weighted_quantiles", "complete_circle",
           "SparseConfig", "FeatureType", "DENSE_ORACLE", "SPARSE_UNIFORM", "SPARSE_WHITENED",
           "extract_features", "feature_vector", "OrbitTemplate", "build_templates",
           "classify_orbit_nn", "classify_1nn", "orbit_distance", "accuracy", "confusion_matrix",
           "AffineParams", "render_shape", "generate_dataset", "generate_measure_dataset",
           "ArgumentError", "DimensionMismatch", "linrange", "vec", "unvec", "rms", "julia_string"]
