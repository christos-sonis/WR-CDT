"""1-NN classification with repeated random class splits (the protocol of the earlier papers)."""

from __future__ import annotations

import numpy as np

__all__ = ["random_class_splits", "nearest", "mean_std"]


def random_class_splits(labels, samp: int, parts: int, rng):
    """``parts`` splits with ``samp`` random training samples of every class (the rest is test).
    Yields ``(train indices, test indices)``; classes in the order of their first occurrence."""
    labels = np.asarray(labels)
    classes = list(dict.fromkeys(labels.tolist()))
    for _ in range(parts):
        train = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:samp] for c in classes])
        mask = np.ones(labels.size, dtype=bool)
        mask[train] = False
        yield train, np.flatnonzero(mask)


def nearest(D) -> np.ndarray:
    """Index of the nearest column of every row of ``D`` (ties: the first one, i.e. the first entry of a stable
    sort)."""
    return np.argmin(D, axis=1)


def mean_std(values):
    """Mean and sample standard deviation (ddof = 1)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
