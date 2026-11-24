"""Recovery of a known affine map x -> A x + y from the WR-CDT profiles of a template and its rasterised copy.

Templates: the 1000 CASIA characters, of which the (nearly) symmetric ones are excluded: the symmetry gap of a
template (min over all grid reflections and the grid rotations >= 15 degrees from 0 of the RMS distance between
its WR-CDT profile and the transformed profile) must be at least 0.05.
Pairs: 5000, 1250 for each condition number kappa = 1, 2, 4, 8.  A = s R(a1) diag(sqrt kappa, 1/sqrt kappa) R(a2) F
with a1, a2 ~ U[0, 2 pi), s ~ U[0.5, 0.8], F = diag(1, -1) with probability 1/2 (reflection), else I; y ~ U[-10, 10]^2
px; per kappa rng = default_rng([2026, kappa]), templates used cyclically in a random order; a map is redrawn while
less than 99.9 % of the template mass lands inside the 256 x 256 canvas.  The query is the template on the canvas
resampled under the map (bilinear, zero outside).  Profiles: point-measure WR-CDT (sparse_nrcdt), N = 256
directions, 64 levels.  Estimates: FFT grid search over O(2) and its continuous refinement (wrcdt.recovery).

Errors per pair (D = A_hat - A, d = y_hat - y): relative RMS error of the mapped template points
sqrt(trace(D Sigma D') + ||D m + d||^2) / sqrt(trace(A Sigma A')), relative matrix error ||D||_F / ||A||_F, and
the RMS point error in px (m, Sigma: mean and covariance of the template).

Outputs (results/recovery/): templates.csv (symmetry gap, kept), per_pair.csv (true map, both estimates, errors),
summary.csv (per kappa and estimate: median, 95th percentile, mean of the errors; share of relative RMS errors
below 2 %; reflections identified).  Pairs are computed in chunks of 250 in cache/recovery/ (resumable).

    python experiments/recovery.py [--jobs 30] [--estimate-only]
"""

from __future__ import annotations

import time

import numpy as np

from _common import CACHE, RESULTS, Progress, hms, log, parser, read_csv, write_csv
from wrcdt.data import chinese_templates
from wrcdt.parallel import default_jobs, pmap
from wrcdt.recovery import (GAP_MIN_ROTATION_DEG, GAP_THRESHOLD, KAPPAS, draw_maps, errors, pixel_measure, recover,
                            symmetry_gap, wr_profile)
from wrcdt.sparse_nrcdt import image_moments

CHUNK = 250
ERRS = ("rel_rms", "rel_frob", "rms_px")
STAGES = ("grid", "refined")
OUT = RESULTS / "recovery"
CDIR = CACHE / "recovery"


def gap_of(img):
    g, r, f = symmetry_gap(wr_profile(pixel_measure(img)))
    return dict(gap=g, gap_rotations=r, gap_reflections=f)


def work(task):
    """Both estimates and their errors for one pair (raster mode)."""
    pair, template = task
    A = np.array([[pair["A11"], pair["A12"]], [pair["A21"], pair["A22"]]])
    y = np.array([pair["y1"], pair["y2"]])
    mu = pixel_measure(template)
    m, S = image_moments(mu)
    r = recover(template, A, y, "raster", X_mu=wr_profile(mu), moments_mu=(m, S))
    row = dict(pair=pair["pair"], atoms_query=r.atoms_nu)
    for stage, Ah, yh, dist, refl, beta in (
            ("grid", r.A_grid, r.y_grid, r.grid.distance, r.grid.reflected, r.grid.angle),
            ("refined", r.A_ref, r.y_ref, r.refined.distance, r.refined.reflected, r.refined.angle)):
        p = f"{stage}_"
        row.update({p + k: v for k, v in errors(Ah, yh, A, y, m, S).items()})
        row.update({p + "orbit_distance": dist, p + "reflected": bool(refl), p + "beta": beta,
                    p + "A11": Ah[0, 0], p + "A12": Ah[0, 1], p + "A21": Ah[1, 0], p + "A22": Ah[1, 1],
                    p + "y1": yh[0], p + "y2": yh[1]})
    return row


def select_templates(templates, jobs):
    rows = [dict(template=i, character=i + 1, **r) for i, r in enumerate(pmap(gap_of, templates, jobs))]
    for r in rows:
        r["kept"] = bool(r["gap"] >= GAP_THRESHOLD)
    write_csv(OUT / "templates.csv", rows)
    kept = [r["template"] for r in rows if r["kept"]]
    log(f"template selection: symmetry gap >= {GAP_THRESHOLD} (rotations >= {GAP_MIN_ROTATION_DEG:g} deg from 0, all "
        f"reflections): {len(kept)} of {len(rows)} templates kept")
    return kept


def as_value(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def summarise(rows):
    out = []
    for stage in STAGES:
        for kappa in list(KAPPAS) + ["all"]:
            sub = [r for r in rows if kappa == "all" or r["kappa"] == kappa]
            p = f"{stage}_"
            s = dict(estimate=stage, kappa=kappa, pairs=len(sub))
            for e in ERRS:
                v = np.array([r[p + e] for r in sub])
                s[f"{e}_median"], s[f"{e}_p95"], s[f"{e}_mean"] = (float(np.median(v)), float(np.percentile(v, 95)),
                                                                  float(v.mean()))
            s["share_rel_rms_below_2pct"] = float(np.mean([r[p + "rel_rms"] < 0.02 for r in sub]))
            s["reflection_identified"] = float(np.mean([r[p + "reflected"] == r["reflected"] for r in sub]))
            out.append(s)
    return out


def main(argv=None):
    a = parser(__doc__, default_jobs()).parse_args(argv)
    t_start = time.time()
    templates = chinese_templates(1000)
    kept = select_templates(templates, a.jobs)
    maps = draw_maps(kept, {t: pixel_measure(templates[t]) for t in kept})
    log(f"{len(maps)} pairs; maps redrawn because less than 99.9 % of the mass was inside the canvas: "
        f"{sum(m['redraws'] for m in maps)}")
    n_chunks = -(-len(maps) // CHUNK)
    todo = [c for c in range(n_chunks) if not (CDIR / f"chunk_{c:03d}.csv").exists()]

    # ------------------------------------------------------------------ run-time estimate: one round of pairs
    sample = maps[:a.jobs]
    t0 = time.perf_counter()
    pmap(work, [(m, templates[m["template"]]) for m in sample], a.jobs, chunksize=1)
    t_pair = (time.perf_counter() - t0) / len(sample)
    est = t_pair * sum(len(maps[c * CHUNK:(c + 1) * CHUNK]) for c in todo)
    log(f"estimate: {t_pair:.2f} s per pair (wall clock, {a.jobs} processes); {n_chunks - len(todo)} of {n_chunks} "
        f"chunks stored -> about {hms(est)} (expected end "
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + est))})")
    if a.estimate_only:
        return

    prog = Progress(len(todo), "recovery:")
    for c in todo:
        chunk = maps[c * CHUNK:(c + 1) * CHUNK]
        rows = pmap(work, [(m, templates[m["template"]]) for m in chunk], a.jobs, chunksize=1)
        write_csv(CDIR / f"chunk_{c:03d}.csv", rows)
        prog.step(f"pairs {c * CHUNK + 1}-{c * CHUNK + len(chunk)}")

    est_rows = {}
    for c in range(n_chunks):
        for r in read_csv(CDIR / f"chunk_{c:03d}.csv"):
            est_rows[int(r["pair"])] = {k: as_value(v) for k, v in r.items() if k != "pair"}
    head = ("pair", "kappa", "template", "reflected", "s", "a1", "a2", "y1", "y2", "A11", "A12", "A21", "A22",
            "mass_inside", "redraws")
    rows = []
    for m in maps:
        e = est_rows[m["pair"]]
        rows.append({**{k: m[k] for k in head}, "character": m["template"] + 1, "atoms_query": int(e["atoms_query"]),
                     **{k: v for k, v in e.items() if k != "atoms_query"}})
    write_csv(OUT / "per_pair.csv", rows)
    summ = summarise(rows)
    write_csv(OUT / "summary.csv", summ)
    for s in summ:
        log(f"{s['estimate']:8s} kappa {str(s['kappa']):4s}: relative RMS median {100 * s['rel_rms_median']:.3f} %, "
            f"95 % {100 * s['rel_rms_p95']:.3f} %; below 2 %: {100 * s['share_rel_rms_below_2pct']:.1f} %")
    log(f"recovery done in {hms(time.time() - t_start)}; results in {OUT}")


if __name__ == "__main__":
    main()
