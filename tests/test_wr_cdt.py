"""WR-CDT profile: half-step correction on centred symmetric images; subsampling of the directions."""

import numpy as np

from wrcdt.descriptors import rcdt
from wrcdt.wr_cdt import normalise, radial_step, raw_profile, wr_cdt


def centred_images(size=64):
    c = (size - 1) / 2
    r, col = np.mgrid[:size, :size]
    disc = (np.hypot(r - c, col - c) <= 20).astype(float)
    rect = np.zeros((size, size))
    rect[size // 2 - 8:size // 2 + 8, size // 2 - 20:size // 2 + 20] = 1.0    # 40 x 16 px, anisotropic
    return disc, rect


def test_half_step_on_centred_symmetric_images():
    """Every projection of an image symmetric about its centre is symmetric about 0, so the exact mean of the 64
    (symmetric) quantile levels is 0.  nrcdt's quantiles have mean -Dr/2; the WR-CDT columns have mean 0."""
    for img in centred_images():
        for radii in (150, 300):
            Q, m, S, theta = raw_profile(img, radii, 16)
            assert np.abs(m).max() < 1e-12
            offset = (Q.mean(axis=0) - m @ np.vstack([np.cos(theta), np.sin(theta)])) / radial_step(radii)
            np.testing.assert_allclose(offset, -0.5, atol=1e-7)
            X = normalise(Q, m, S, theta, radii)
            np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-8)


def test_subsampled_profile_equals_direct_computation():
    img = np.random.default_rng(1).random((32, 32)) * centred_images(32)[0]
    for f in (wr_cdt, rcdt):
        P256 = f(img, 100, 256)
        for n in (2, 8, 32):
            np.testing.assert_array_equal(f(img, 100, n), P256[:, ::256 // n])
