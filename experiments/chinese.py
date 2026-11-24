"""Chinese characters: nearest template among 1000 for the five methods against the number N of directions.

Data: the 1000 CASIA templates (128 x 128) and random affine copies of them as queries,
``wrcdt.data.chinese_stream(templates, k, 42)``: k = 5 copies per character (5000 queries) or k = 50 (50 000
queries); the two query sets are generated independently with the same seed.  Profiles: R-CDT and WR-CDT on 256
directions, 850 radii, 64 quantile levels; N = 2, 4, ..., 256 by subsampling.  Each query is assigned the template
at the smallest distance; accuracy with the binomial standard error sqrt(p (1 - p) / queries).

Outputs: results/chinese/accuracy_<queries>.csv.  Template profiles in cache/chinese/templates.npz; per chunk of
1000 queries the nearest template and its distance for every method and N in cache/chinese/q<queries>/
(resumable: a restarted run continues after the last stored chunk).

    python experiments/chinese.py --queries 5000  [--jobs 12] [--estimate-only]
    python experiments/chinese.py --queries 50000 [--jobs 12] [--estimate-only]
"""

from __future__ import annotations

import math
import time
from functools import partial

import numpy as np

from _common import CACHE, RESULTS, Progress, hms, log, parser, save_npz_atomic, write_csv
from wrcdt.data import chinese_stream, chinese_templates
from wrcdt.descriptors import ANGLES, METHODS, descriptor, profiles
from wrcdt.distances import bank, distance_matrix
from wrcdt.parallel import default_jobs, pmap

SEED, RADII, CHUNK = 42, 850, 1000
COPIES = {5000: 5, 50000: 50}
OUT = RESULTS / "chinese"
CDIR = CACHE / "chinese"


def template_profiles(templates, jobs):
    f = CDIR / "templates.npz"
    if not f.exists():
        t0 = time.time()
        res = pmap(partial(profiles, radii=RADII), templates, jobs)
        save_npz_atomic(f, Q=np.stack([r["Q"] for r in res]), WR=np.stack([r["WR"] for r in res]))
        log(f"template profiles: {time.time() - t0:.0f} s")
    z = np.load(f)
    TP = {"Q": z["Q"], "WR": z["WR"]}
    tdesc = {(m[0], n): descriptor(TP[m[1]], m, n) for m in METHODS for n in ANGLES}
    tbank = {n: bank(tdesc[(METHODS[-1][0], n)]) for n in ANGLES}
    return tdesc, tbank


def nearest_templates(QP, tdesc, tbank):
    """``argmin`` (methods x N x queries, int16: 0-based template) and ``mind`` (its distance)."""
    nq = len(QP["Q"])
    argmin = np.zeros((len(METHODS), len(ANGLES), nq), dtype=np.int16)
    mind = np.zeros((len(METHODS), len(ANGLES), nq))
    for mi, m in enumerate(METHODS):
        for ni, n in enumerate(ANGLES):
            D = distance_matrix(descriptor(QP[m[1]], m, n), tdesc[(m[0], n)], m[2],
                                bank_b=tbank[n] if m[2] == "orbit" else None)
            argmin[mi, ni] = np.argmin(D, axis=1)
            mind[mi, ni] = D[np.arange(nq), argmin[mi, ni]]
    return argmin, mind


def stack(res):
    return {"Q": np.stack([r["Q"] for r in res]), "WR": np.stack([r["WR"] for r in res])}


def main(argv=None):
    p = parser(__doc__, min(12, default_jobs()))
    p.add_argument("--queries", type=int, choices=sorted(COPIES), required=True)
    a = p.parse_args(argv)
    t_start = time.time()
    total_q = a.queries
    qdir = CDIR / f"q{total_q}"
    n_chunks = math.ceil(total_q / CHUNK)
    done = [i for i in range(n_chunks) if (qdir / f"chunk_{i:03d}.npz").exists()]
    templates = chinese_templates(1000)
    t0 = time.time()
    have_templates = (CDIR / "templates.npz").exists()
    tdesc, tbank = template_profiles(templates, a.jobs)
    t_templates = 0.0 if have_templates else time.time() - t0

    # ------------------------------------------------------------------ run-time estimate on a sample of queries
    imgs, _ = next(chinese_stream(templates, COPIES[total_q], SEED, chunk=4 * a.jobs))
    t0 = time.perf_counter()
    QP = stack(pmap(partial(profiles, radii=RADII), imgs, a.jobs, chunksize=1))
    t_prof = (time.perf_counter() - t0) / len(imgs)
    t0 = time.perf_counter()
    nearest_templates(QP, tdesc, tbank)
    t_dist = (time.perf_counter() - t0) / len(imgs)
    remaining = (n_chunks - len(done)) * CHUNK
    est = remaining * (t_prof + t_dist)
    log(f"estimate ({total_q} queries): template profiles {'cached' if have_templates else hms(t_templates)}; "
        f"per query {t_prof:.3f} s profiles ({a.jobs} processes) + {t_dist:.4f} s distances; {len(done)} of {n_chunks} "
        f"chunks stored, {remaining} queries to go -> about {hms(est)} (expected end "
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + est))})")
    if a.estimate_only:
        return

    # ------------------------------------------------------------------ chunks of 1000 queries (resumable)
    prog = Progress(n_chunks - len(done), f"{total_q} queries:")
    for i, (imgs, labs) in enumerate(chinese_stream(templates, COPIES[total_q], SEED, chunk=CHUNK)):
        f = qdir / f"chunk_{i:03d}.npz"
        if f.exists():
            continue
        QP = stack(pmap(partial(profiles, radii=RADII), imgs, a.jobs))
        argmin, mind = nearest_templates(QP, tdesc, tbank)
        save_npz_atomic(f, labels=labs, argmin=argmin, mind=mind)
        prog.step(f"chunk {i + 1}/{n_chunks} (WR-CDT, N = 256, chunk accuracy {np.mean(argmin[-1, -1] + 1 == labs):.4f})")

    # ------------------------------------------------------------------ accuracy
    files = [qdir / f"chunk_{i:03d}.npz" for i in range(n_chunks)]
    labels = np.concatenate([np.load(f)["labels"] for f in files])
    argmin = np.concatenate([np.load(f)["argmin"] for f in files], axis=2)
    if labels.size != total_q:
        raise RuntimeError(f"{labels.size} queries stored, {total_q} expected")
    rows = []
    for mi, m in enumerate(METHODS):
        for ni, n in enumerate(ANGLES):
            correct = argmin[mi, ni] + 1 == labels
            pr = float(np.mean(correct))
            rows.append(dict(method=m[0], N=n, queries=total_q, accuracy=pr,
                             binomial_se=math.sqrt(pr * (1 - pr) / total_q), errors=int(np.sum(~correct))))
    write_csv(OUT / f"accuracy_{total_q}.csv", rows)
    for r in rows:
        if r["N"] == 256:
            log(f"N = 256: {r['method']:9s} {100 * r['accuracy']:.2f} ± {100 * r['binomial_se']:.2f} % "
                f"({r['errors']} errors)")
    log(f"Chinese characters, {total_q} queries, done in {hms(time.time() - t_start)}; results in {OUT}")


if __name__ == "__main__":
    main()
