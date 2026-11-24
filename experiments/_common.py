"""Shared helpers of the experiment scripts: folders, BLAS-thread cap, logging, CSV and cache files, estimates."""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "cache"

# OpenBLAS with one busy-waiting thread per core can become many times slower when other jobs occupy a few cores
# of the machine; the main process therefore uses at most 16 BLAS threads (the pool workers use one each).
BLAS_THREADS = int(os.environ.get("WRCDT_BLAS_THREADS", "16"))
_blas_limit = threadpool_limits(BLAS_THREADS)

import numpy as np  # noqa: E402

__all__ = ["ROOT", "RESULTS", "FIGURES", "CACHE", "log", "parser", "write_csv", "read_csv", "save_npz_atomic",
           "hms", "Progress"]


def log(*parts):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *parts, flush=True)


def hms(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    return f"{h} h {rest // 60:02d} min" if h else f"{rest // 60} min {rest % 60:02d} s"


def parser(doc: str, jobs: int) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=jobs, help=f"worker processes (default {jobs})")
    p.add_argument("--estimate-only", action="store_true", help="print the run-time estimate and stop")
    return p


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def write_csv(path: Path, rows) -> Path:
    """Rows (dicts) to CSV; floats with full precision (shortest repr that round-trips)."""
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
    os.replace(tmp, path)
    return path


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_npz_atomic(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class Progress:
    """Progress lines with the expected end time, for loops over stored chunks."""

    def __init__(self, total: int, label: str):
        self.total, self.label, self.done, self.t0 = total, label, 0, time.time()

    def step(self, what: str, count: int = 1):
        self.done += count
        el = time.time() - self.t0
        rest = el / self.done * (self.total - self.done)
        log(f"{self.label} {what}: {self.done}/{self.total} done, elapsed {hms(el)}, remaining about {hms(rest)} "
            f"(expected end {time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + rest))})")
