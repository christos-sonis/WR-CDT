"""LinMNIST: 1-NN accuracy of the five methods against the number N of directions, and merged classes.

Data: ``wrcdt.data.linmnist(500, 42)``: 10 digits x 500 images, 128 x 128, each under its own random affine map.
Profiles: R-CDT and WR-CDT of every image on 256 directions, 300 radii, 64 quantile levels; N = 2, 4, ..., 256
directions by subsampling.  Protocol: 1-NN with 11, 25 and 50 random training images per class, the rest is test;
20 random splits per training size (rng = default_rng([42, size])), the same for all methods and all N.
Merged classes (all N, 11, 25 and 50 training images per original digit, the same 20 splits): training and test
labels relabelled before 1-NN, (i) 6 and 9 merged (9 classes), (ii) 6 and 9 as well as 2 and 5 merged (8 classes).
Relabelling does not change the nearest neighbour, so the merged results come from the same 1-NN decisions.

Outputs (results/linmnist/): accuracy.csv (mean and std over the splits), accuracy_per_split.csv (10 classes);
merged.csv, merged_per_split.csv (9 and 8 classes).  Profiles are cached in cache/linmnist/ (resumable, chunks of
500 images).

    python experiments/linmnist.py [--jobs 12] [--estimate-only]
"""

from __future__ import annotations

import time
from functools import partial

import numpy as np

from _common import CACHE, RESULTS, hms, log, parser, save_npz_atomic, write_csv
from wrcdt.data import linmnist
from wrcdt.descriptors import ANGLES, METHODS, descriptor, profiles
from wrcdt.distances import distance_matrix
from wrcdt.knn import mean_std, nearest, random_class_splits
from wrcdt.parallel import default_jobs, pmap

CLASS_SIZE, SEED, RADII, SPLITS = 500, 42, 300, 20
TRAIN = (11, 25, 50)
CHUNK = 500
MERGED = (("6&9 merged (9 classes)", {9: 6}), ("6&9 and 2&5 merged (8 classes)", {9: 6, 5: 2}))
OUT = RESULTS / "linmnist"
CDIR = CACHE / "linmnist"


def chunk_file(i: int):
    return CDIR / f"profiles_{i:02d}.npz"


def compute_profiles(images, jobs):
    n_chunks = -(-len(images) // CHUNK)
    for i in range(n_chunks):
        f = chunk_file(i)
        if f.exists():
            continue
        t0 = time.time()
        res = pmap(partial(profiles, radii=RADII), images[i * CHUNK:(i + 1) * CHUNK], jobs)
        save_npz_atomic(f, Q=np.stack([r["Q"] for r in res]), WR=np.stack([r["WR"] for r in res]))
        log(f"profiles of images {i * CHUNK + 1}-{min((i + 1) * CHUNK, len(images))}: {time.time() - t0:.0f} s")
    parts = [np.load(chunk_file(i)) for i in range(n_chunks)]
    return {k: np.concatenate([z[k] for z in parts]) for k in ("Q", "WR")}


def estimate(images, jobs):
    """Measured on a sample: profiles per image (with ``jobs`` processes) and the distance matrices."""
    done = sum(chunk_file(i).exists() for i in range(-(-len(images) // CHUNK)))
    sample = images[:2 * jobs]
    t0 = time.perf_counter()
    P = pmap(partial(profiles, radii=RADII), sample, jobs, chunksize=1)
    t_img = (time.perf_counter() - t0) / len(sample)
    M = len(images)
    WR = np.tile(np.stack([p["WR"] for p in P]), (-(-500 // len(P)), 1, 1))[:500]
    t0 = time.perf_counter()
    for n in ANGLES:
        distance_matrix(descriptor(WR, METHODS[-1], n), None, "orbit")
    t_orbit = (time.perf_counter() - t0) * (M / 500) ** 2
    Q = np.tile(np.stack([p["Q"] for p in P]), (-(-500 // len(P)), 1, 1))[:500]
    t0 = time.perf_counter()
    for m in METHODS[:4]:
        for n in ANGLES:
            distance_matrix(descriptor(Q, m, n), None, m[2])
    t_eucl = (time.perf_counter() - t0) * (M / 500) ** 2
    t_prof = t_img * max(0, M - done * CHUNK)
    D = np.random.default_rng(0).random((M, M))
    labels = np.repeat(np.arange(10), M // 10)
    t0 = time.perf_counter()
    for s in TRAIN:
        train, test = next(random_class_splits(labels, s, 1, np.random.default_rng(0)))
        nearest(D[np.ix_(test, train)])
    t_knn = (time.perf_counter() - t0) * len(METHODS) * len(ANGLES) * SPLITS
    total = t_prof + t_orbit + t_eucl + t_knn
    log(f"estimate: profiles {t_img:.3f} s per image with {jobs} processes, {M - done * CHUNK} images to go "
        f"-> {hms(t_prof)}; distance matrices (5000 x 5000, 8 N) orbit {hms(t_orbit)}, Euclidean {hms(t_eucl)}; "
        f"1-NN {hms(t_knn)}; TOTAL about {hms(total)}")
    return total


def main(argv=None):
    a = parser(__doc__, min(12, default_jobs())).parse_args(argv)
    t_start = time.time()
    images, labels = linmnist(CLASS_SIZE, SEED)
    labels = np.asarray(labels)
    estimate(images, a.jobs)
    if a.estimate_only:
        return
    P = compute_profiles(images, a.jobs)
    del images
    splits = {s: list(random_class_splits(labels, s, SPLITS, np.random.default_rng([SEED, s]))) for s in TRAIN}
    rows, per_split, merged_split = [], [], []
    relabel = {setting: np.array([mapping.get(int(c), int(c)) for c in range(10)]) for setting, mapping in MERGED}
    for method in METHODS:
        name, key, kind = method
        t0 = time.time()
        for n in ANGLES:
            D = distance_matrix(descriptor(P[key], method, n), None, kind)
            for s in TRAIN:
                accs = []
                for i, (train, test) in enumerate(splits[s]):
                    pred = labels[train][nearest(D[np.ix_(test, train)])]
                    acc = float(np.mean(pred == labels[test]))
                    accs.append(acc)
                    per_split.append(dict(method=name, N=n, train_per_class=s, split=i, accuracy=acc))
                    for setting, f in relabel.items():
                        merged_split.append(dict(method=name, N=n, train_per_class=s, classes=setting, split=i,
                                                 accuracy=float(np.mean(f[pred] == f[labels[test]]))))
                m, sd = mean_std(accs)
                rows.append(dict(method=name, N=n, train_per_class=s, mean=m, std=sd, splits=len(accs)))
            del D
        log(f"{name}: distances and 1-NN for all N in {time.time() - t0:.0f} s")
    write_csv(OUT / "accuracy.csv", rows)
    write_csv(OUT / "accuracy_per_split.csv", per_split)
    groups = {}
    for r in merged_split:
        groups.setdefault((r["classes"], r["method"], r["N"], r["train_per_class"]), []).append(r["accuracy"])
    order = lambda k: ([st for st, _ in MERGED].index(k[0]), [m[0] for m in METHODS].index(k[1]), k[2], k[3])  # noqa: E731
    merged = []
    for (setting, name, n, s), accs in sorted(groups.items(), key=lambda kv: order(kv[0])):
        m, sd = mean_std(accs)
        merged.append(dict(method=name, N=n, train_per_class=s, classes=setting, mean=m, std=sd, splits=len(accs)))
    write_csv(OUT / "merged.csv", merged)
    write_csv(OUT / "merged_per_split.csv", merged_split)
    for setting, table in [("10 classes", rows)] + [(st, [r for r in merged if r["classes"] == st]) for st, _ in MERGED]:
        for name, _, _ in METHODS:
            r = {s: next(x for x in table if x["method"] == name and x["N"] == 256 and x["train_per_class"] == s)
                 for s in TRAIN}
            log(f"N = 256, {setting}: {name:9s} "
                + "  ".join(f"{s}/class {100 * r[s]['mean']:.2f} ± {100 * r[s]['std']:.2f}" for s in TRAIN))
    log(f"LinMNIST done in {hms(time.time() - t_start)}; results in {OUT}")


if __name__ == "__main__":
    main()
