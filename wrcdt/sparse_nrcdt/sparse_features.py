"""Sparse canonical feature extraction (Julia: ``src/SparseFeatures.jl``)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ._compat import ArgumentError, vec
from .canonical_angles import canonical_angles, uniform_angles
from .radon_cdt_core import max_nrcdt, nrcdt_matrix
from .whitening import as_measure, image_moments, whitening_matrix

__all__ = ["SparseConfig", "FeatureType", "DENSE_ORACLE", "SPARSE_UNIFORM", "SPARSE_WHITENED",
           "extract_features", "feature_vector"]


class FeatureType(Enum):
    """Feature families. ``DENSE_ORACLE`` is kept as an API name; it is a finite-angle baseline."""

    DENSE_ORACLE = 0
    SPARSE_UNIFORM = 1
    SPARSE_WHITENED = 2


DENSE_ORACLE = FeatureType.DENSE_ORACLE
SPARSE_UNIFORM = FeatureType.SPARSE_UNIFORM
SPARSE_WHITENED = FeatureType.SPARSE_WHITENED


@dataclass(frozen=True)
class SparseConfig:
    """``K`` measured half-circle directions, ``n_quantiles`` levels, dense-baseline angle count."""

    K: int
    n_quantiles: int
    n_dense_angles: int = 180

    def __post_init__(self):
        if self.K < 2:
            raise ArgumentError("Sparse K must be at least 2 (K=1 is reserved for pooled classifier features)")
        if self.n_quantiles < 2 or self.n_dense_angles < 2:
            raise ArgumentError("At least two levels and dense angles required")


def extract_features(input, cfg: SparseConfig, method: FeatureType) -> np.ndarray:
    """Canonical sparse extraction without any image warp or resampling.

    Returns a ``q x K`` matrix for the sparse modes and ``q`` entries for the pooled baseline.
    """
    mu = as_measure(input)
    if method == DENSE_ORACLE:
        return max_nrcdt(mu, uniform_angles(cfg.n_dense_angles), n_quantiles=cfg.n_quantiles)
    if method == SPARSE_UNIFORM:
        return nrcdt_matrix(mu, uniform_angles(cfg.K), n_quantiles=cfg.n_quantiles)
    _, S = image_moments(mu)
    angles = canonical_angles(cfg.K, whitening_matrix(S))
    return nrcdt_matrix(mu, angles, n_quantiles=cfg.n_quantiles)


def feature_vector(input, cfg: SparseConfig, method: FeatureType) -> np.ndarray:
    """Column-major ``vec`` of :func:`extract_features` (direction blocks are contiguous)."""
    return vec(extract_features(input, cfg, method))
