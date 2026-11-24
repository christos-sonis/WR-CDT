"""Orbit distance: FFT search = direct enumeration; an affinely distorted copy is close in the orbit distance."""

import numpy as np

from wrcdt.distances import bank
from wrcdt.nrcdt.data_transformations import affine_warp
from wrcdt.orbit import apply_group, orbit_distance_bruteforce, orbit_search, pairwise_orbit_distances
from wrcdt.wr_cdt import wr_cdt


def test_fft_search_equals_direct_enumeration():
    rng = np.random.default_rng(2)
    for n in (2, 8, 33, 64):
        for _ in range(5):
            X, Y = rng.normal(size=(2, 16, n))
            r = orbit_search(X, Y)
            d, s, refl = orbit_distance_bruteforce(X, Y)
            assert abs(r.distance - d) < 1e-12
            assert (r.shift, r.reflected) == (s, refl)
            np.testing.assert_allclose(r.distance, np.sqrt(np.mean((X - apply_group(Y, s, refl)) ** 2)), atol=1e-12)
    A, B = rng.normal(size=(4, 16, 32)), rng.normal(size=(5, 16, 32))
    D, S, R = pairwise_orbit_distances(bank(A), bank(B), return_alignment=True)
    for i in range(len(A)):
        for j in range(len(B)):
            d, s, refl = orbit_distance_bruteforce(A[i], B[j])
            assert abs(D[i, j] - d) < 1e-12 and (S[i, j], R[i, j]) == (s, refl)


def shapes(size=64):
    """Three asymmetric test images (block letters F, L, P-like with a tail), centred on a 64 x 64 canvas."""
    out = []
    for spec in ([(14, 50, 22, 28), (14, 20, 28, 46), (30, 35, 28, 40)],
                 [(14, 50, 20, 27), (43, 50, 27, 46), (14, 22, 36, 40)],
                 [(14, 50, 22, 28), (14, 20, 28, 42), (28, 34, 28, 42), (20, 28, 38, 44), (44, 50, 28, 34)]):
        img = np.zeros((size, size))
        for r0, r1, c0, c1 in spec:
            img[r0:r1, c0:c1] = 1.0
        out.append(img)
    return out


def test_affinely_distorted_copy_is_close():
    """Own copy (anisotropic scaling, shear, rotation and a reflection) much closer than any other image."""
    imgs = shapes()
    a = np.radians(35)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    maps = [rot @ np.diag([0.9, 0.6]) @ np.array([[1, 0.4], [0, 1]]),
            np.diag([1.0, -1.0]) @ rot.T @ np.diag([0.7, 0.95]),
            np.array([[0.8, -0.3], [0.2, 0.7]]) @ np.diag([-1.0, 1.0])]
    X = [wr_cdt(im, 150, 64) for im in imgs]
    Y = [wr_cdt(affine_warp(im, L), 150, 64) for im, L in zip(imgs, maps)]
    for i in range(len(imgs)):
        own = orbit_search(X[i], Y[i]).distance
        others = [orbit_search(X[i], Z).distance for j in range(len(imgs)) if j != i for Z in (X[j], Y[j])]
        assert own < 0.5 * min(others), (i, own, min(others))
