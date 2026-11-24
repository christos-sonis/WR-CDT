"""nrcdt's Radon transform with explicit angles equals the original on equispaced angles."""

import numpy as np

from wrcdt.nrcdt import RadonTransform as OriginalRadonTransform
from wrcdt.radon import RadonTransform


def test_explicit_angles_equal_equispaced_angles():
    img = np.random.default_rng(0).random((24, 32))          # non-square on purpose
    for n in (4, 7, 16):
        theta = 2 * np.pi * np.arange(n, dtype=float) / n
        for block in (16, 1):
            S0 = OriginalRadonTransform(51, n)(img, angle_block=block)
            np.testing.assert_array_equal(RadonTransform(51, theta)(img, angle_block=block), S0)
            np.testing.assert_array_equal(RadonTransform(51, n)(img, angle_block=block), S0)
