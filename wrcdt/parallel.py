"""Process-pool map with one BLAS thread per worker (results in input order)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

__all__ = ["pmap", "default_jobs"]


def default_jobs() -> int:
    return max(1, (os.cpu_count() or 2) - 2)


def _init_worker():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def pmap(fn, items, jobs: int = 1, chunksize: int | None = None):
    items = list(items)
    if jobs <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    chunksize = chunksize or max(1, len(items) // (4 * jobs))
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker) as ex:
        return list(ex.map(fn, items, chunksize=chunksize))
