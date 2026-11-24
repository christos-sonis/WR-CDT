"""Distance matrices: Euclidean for the pooled descriptors and the R-CDT, orbit distance for WR-CDT."""

from __future__ import annotations

import numpy as np

from .orbit import SpectralBank, pairwise_orbit_distances

__all__ = ["euclidean", "bank", "distance_matrix"]


def euclidean(A, B) -> np.ndarray:
    """``D[i, j] = ||A_i - B_j||`` of flattened descriptors."""
    A = np.asarray(A, dtype=float).reshape(len(A), -1)
    B = np.asarray(B, dtype=float).reshape(len(B), -1)
    D2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.maximum(D2, 0.0))


def bank(X) -> SpectralBank:
    return SpectralBank(np.asarray(X, dtype=float))


def distance_matrix(A, B, kind: str, bank_a=None, bank_b=None) -> np.ndarray:
    """``D[i, j]`` between descriptors A[i] and B[j] (B = None: within A); kind "orbit" or a Euclidean kind."""
    if kind == "orbit":
        ba = bank_a if bank_a is not None else bank(A)
        bb = ba if B is None and bank_b is None else (bank_b if bank_b is not None else bank(B))
        return pairwise_orbit_distances(ba, bb)
    return euclidean(A, A if B is None else B)
