"""Recovery of an affine map is exact (machine precision) for a point-measure copy of the template."""

import numpy as np

from wrcdt.recovery import errors, linear_map, pixel_measure, recover
from wrcdt.sparse_nrcdt import image_moments


def test_recovery_exact_for_point_measure_copy():
    rng = np.random.default_rng(3)
    tpl = np.zeros((24, 24))
    tpl[3:20, 4:9] = rng.random((17, 5))          # an asymmetric, F-like template with random grey values
    tpl[3:8, 9:19] = rng.random((5, 10))
    tpl[11:15, 9:15] = rng.random((4, 6))
    m, S = image_moments(pixel_measure(tpl))
    for kappa, reflected in ((1, True), (4, False)):
        A = linear_map(0.7, 0.8, 2.1, kappa, reflected)
        y = np.array([3.0, -2.5])
        r = recover(tpl, A, y, "exact")
        assert r.refined.reflected == reflected
        assert errors(r.A_ref, r.y_ref, A, y, m, S)["rel_rms"] < 1e-9
        assert errors(r.A_grid, r.y_grid, A, y, m, S)["rel_rms"] < 0.02          # grid quantisation: about 2 sin(pi / 512) = 1.2 %
