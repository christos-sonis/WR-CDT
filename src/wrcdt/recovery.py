"""Recovery of a known affine map from WR-CDT profiles, with the point-measure implementation (``sparse_nrcdt``).

Frame: one frame for everything, in pixel units, origin at the centre of the 256 x 256 canvas; x = column
direction, y = row direction (rows grow downwards).  A canvas pixel (r, c) has centre (c - 127.5, r - 127.5);
the 128 x 128 template sits in the middle of the canvas, so template pixel (r, c) has centre (c - 63.5, r - 63.5).
All means m and covariances Sigma are those of the point measure of the pixel atoms (weights = grey values) in
this frame (``sparse_nrcdt.image_moments``).

Template mu: the template's pixel atoms.  Query nu = (A x + y) # mu, in one of two modes:
  * raster  the template on the canvas resampled under the map with bilinear interpolation, zero outside the
            canvas, no prefilter: nu_img(p) = template_canvas(A^{-1}(p - y)); nu = its pixel atoms (the paper's
            experiment);
  * exact   the map applied to the pixel atoms: nu = sum_i w_i delta_{A p_i + y} (used in the tests).

Profiles: sparse_nrcdt WR-CDT (exact quantiles of the point measure at the adapted directions, whitening on), 128
half-circle directions completed to 256 full-circle directions by antipodal symmetry, 64 midpoint levels.

Estimate: FFT grid search of X_nu ~ O . X_mu over the 512 grid elements; the rotation family X_nu(alpha) ~
X_mu(alpha - beta) gives O = R(beta), the reflection family X_nu(alpha) ~ X_mu(beta - alpha) gives
O = S(beta) = [[cos b, sin b], [sin b, -cos b]].  Refinement: ``refine_orbit`` with the template's profile
evaluated at arbitrary directions.  Then
    A_hat = Sigma_nu^{1/2} O Sigma_mu^{-1/2},      y_hat = m_nu - A_hat m_mu.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .orbit import orbit_search, refine_orbit
from .sparse_nrcdt import (SPARSE_WHITENED, DiscreteMeasure, SparseConfig, complete_circle, extract_features,
                           image_moments, nrcdt_matrix, whitening_matrix)

TEMPLATE = 128
CANVAS = 256
N_DIR = 256
NQ = 64
KAPPAS = (1, 2, 4, 8)
PAIRS_PER_KAPPA = 1250
MAP_SEED = 2026
GAP_THRESHOLD = 0.05
GAP_MIN_ROTATION_DEG = 15.0
MASS_INSIDE = 0.999

__all__ = ["TEMPLATE", "CANVAS", "N_DIR", "NQ", "KAPPAS", "PAIRS_PER_KAPPA", "MAP_SEED", "GAP_THRESHOLD",
           "GAP_MIN_ROTATION_DEG", "MASS_INSIDE", "pixel_measure", "wr_profile", "symmetry_gap", "rot",
           "reflection_matrix", "linear_map", "mass_inside", "draw_maps", "embed", "raster_query", "sqrtm_psd",
           "estimate", "errors", "template_profile_fn", "Recovery", "recover"]


# --------------------------------------------------------------------------------------------- measures
def pixel_measure(img) -> DiscreteMeasure:
    """Pixel atoms of a square image in the common frame (origin = image centre; zero pixels are dropped)."""
    img = np.asarray(img, dtype=float)
    h, w = img.shape
    X, Y = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    return DiscreteMeasure(np.vstack([X.ravel(), Y.ravel()]), img.ravel())


def wr_profile(mu) -> np.ndarray:
    """sparse_nrcdt WR-CDT profile, 64 x 256 full circle (128 measured directions + antipodal completion)."""
    return complete_circle(extract_features(mu, SparseConfig(N_DIR // 2, NQ), SPARSE_WHITENED))


def symmetry_gap(X, min_rotation_deg: float = GAP_MIN_ROTATION_DEG):
    """``(gap, rotation part, reflection part)``: min over all grid reflections and over the grid rotations at least
    ``min_rotation_deg`` from 0 of RMS(X - g X).  Templates with a small gap are (nearly) symmetric, and their
    map is not identifiable."""
    g = orbit_search(X, X)
    n = X.shape[1]
    s = np.arange(n)
    circ = np.minimum(s, n - s) * 360.0 / n
    rot_min = float(g.rotations[circ >= min_rotation_deg].min())
    ref_min = float(g.reflections.min())
    return min(rot_min, ref_min), rot_min, ref_min


# --------------------------------------------------------------------------------------------- maps
def rot(a) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def reflection_matrix(b) -> np.ndarray:
    """S(b) = [[cos b, sin b], [sin b, -cos b]]: S(b) phi_alpha = phi_{b - alpha}."""
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, s], [s, -c]])


def linear_map(s, a1, a2, kappa, reflected) -> np.ndarray:
    """A = s R(a1) diag(sqrt k, 1/sqrt k) R(a2) F, F = diag(1, -1) if reflected else I (condition number k)."""
    F = np.diag([1.0, -1.0]) if reflected else np.eye(2)
    return s * rot(a1) @ np.diag([math.sqrt(kappa), 1 / math.sqrt(kappa)]) @ rot(a2) @ F


def mass_inside(mu: DiscreteMeasure, A, y) -> float:
    """Fraction of the template mass whose image A p + y lies in the canvas square [-128, 128]^2."""
    P = np.asarray(A) @ mu.points + np.asarray(y)[:, None]
    inside = np.all(np.abs(P) <= CANVAS / 2, axis=0)
    return float(mu.weights[inside].sum())


def draw_maps(kept, measures, seed: int = MAP_SEED, kappas=KAPPAS, per_kappa: int = PAIRS_PER_KAPPA):
    """The pairs.  Per kappa: rng = default_rng([seed, kappa]); templates cyclically from rng.permutation(kept);
    per pair a1, a2 ~ U[0, 2 pi), s ~ U[0.5, 0.8], reflection with probability 1/2, y ~ U[-10, 10]^2 px, all five
    redrawn while less than 99.9 % of the template mass lands inside the canvas."""
    rows = []
    for kappa in kappas:
        rng = np.random.default_rng([seed, kappa])
        perm = rng.permutation(np.asarray(kept))
        for j in range(per_kappa):
            t = int(perm[j % perm.size])
            redraws = 0
            while True:
                a1, a2 = rng.uniform(0, 2 * math.pi, 2)
                s = rng.uniform(0.5, 0.8)
                refl = bool(rng.random() < 0.5)
                y = rng.uniform(-10, 10, 2)
                A = linear_map(s, a1, a2, kappa, refl)
                frac = mass_inside(measures[t], A, y)
                if frac >= MASS_INSIDE:
                    break
                redraws += 1
            rows.append(dict(pair=len(rows), kappa=kappa, template=t, s=float(s), a1=float(a1), a2=float(a2),
                             reflected=refl, y1=float(y[0]), y2=float(y[1]), A11=A[0, 0], A12=A[0, 1], A21=A[1, 0],
                             A22=A[1, 1], mass_inside=frac, redraws=redraws))
    return rows


def embed(template) -> np.ndarray:
    """The 128 x 128 template in the middle of the 256 x 256 canvas."""
    c = np.zeros((CANVAS, CANVAS))
    o = (CANVAS - TEMPLATE) // 2
    c[o:o + TEMPLATE, o:o + TEMPLATE] = np.asarray(template, dtype=float)
    return c


def raster_query(template, A, y) -> np.ndarray:
    """Template on the canvas resampled under x -> A x + y: value at canvas pixel p = bilinear interpolation of the
    template canvas at A^{-1}(p - y); zero outside the canvas (no wrap-around)."""
    canvas = embed(template)
    c = np.arange(CANVAS) - (CANVAS - 1) / 2
    X, Y = np.meshgrid(c, c)
    U = np.linalg.solve(np.asarray(A, dtype=float), np.vstack([X.ravel() - y[0], Y.ravel() - y[1]]))
    off = (CANVAS - 1) / 2
    vals = map_coordinates(canvas, [U[1] + off, U[0] + off], order=1, mode="constant", cval=0.0)
    return np.maximum(vals.reshape(CANVAS, CANVAS), 0.0)


# --------------------------------------------------------------------------------------------- estimate
def sqrtm_psd(S) -> np.ndarray:
    lam, V = np.linalg.eigh(np.asarray(S, dtype=float))
    return (V * np.sqrt(lam)) @ V.T


def estimate(m_mu, S_mu, m_nu, S_nu, beta, reflected):
    """``(A_hat, y_hat)`` from the moments and the orthogonal part O = R(beta) or S(beta)."""
    O = reflection_matrix(beta) if reflected else rot(beta)
    A_hat = sqrtm_psd(S_nu) @ O @ whitening_matrix(S_mu)
    return A_hat, m_nu - A_hat @ m_mu


def errors(A_hat, y_hat, A, y, m_mu, S_mu) -> dict:
    """RMS point error over mu (px), relative RMS error, relative Frobenius error of the linear part.
    With D = A_hat - A, d = y_hat - y:  rms = sqrt(trace(D Sigma_mu D') + ||D m_mu + d||^2),
    rel_rms = rms / sqrt(trace(A Sigma_mu A')),  rel_frob = ||D||_F / ||A||_F."""
    D, d = A_hat - A, y_hat - y
    rms = math.sqrt(max(float(np.trace(D @ S_mu @ D.T)) + float(np.sum((D @ m_mu + d) ** 2)), 0.0))
    return dict(rms_px=rms, rel_rms=rms / math.sqrt(float(np.trace(A @ S_mu @ A.T))),
                rel_frob=float(np.linalg.norm(D) / np.linalg.norm(A)))


def template_profile_fn(mu, S_mu):
    """phi -> WR-CDT profile of mu at the adapted directions of arbitrary phi (for ``refine_orbit``)."""
    W = whitening_matrix(S_mu)

    def f(phi):
        phi = np.asarray(phi, dtype=float)
        V = W @ np.vstack([np.cos(phi), np.sin(phi)])
        return nrcdt_matrix(mu, np.mod(np.arctan2(V[1], V[0]), 2 * math.pi), n_quantiles=NQ)
    return f


@dataclass
class Recovery:
    A_grid: np.ndarray
    y_grid: np.ndarray
    A_ref: np.ndarray
    y_ref: np.ndarray
    grid: object      # OrbitResult
    refined: object   # RefinedResult or None
    atoms_nu: int


def recover(template, A, y, mode: str = "raster", refine: bool = True, X_mu=None, moments_mu=None) -> Recovery:
    """Estimate (A, y) from the template and the query generated from it in ``mode`` ('raster' or 'exact')."""
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)
    mu = pixel_measure(template)
    m_mu, S_mu = moments_mu if moments_mu is not None else image_moments(mu)
    X_mu = wr_profile(mu) if X_mu is None else X_mu
    if mode == "exact":
        nu = DiscreteMeasure(A @ mu.points + y[:, None], mu.weights)
    elif mode == "raster":
        nu = pixel_measure(raster_query(template, A, y))
    else:
        raise ValueError(mode)
    X_nu = wr_profile(nu)
    m_nu, S_nu = image_moments(nu)
    g = orbit_search(X_nu, X_mu)
    A_g, y_g = estimate(m_mu, S_mu, m_nu, S_nu, g.angle, g.reflected)
    if refine:
        r = refine_orbit(X_nu, template_profile_fn(mu, S_mu))
        A_r, y_r = estimate(m_mu, S_mu, m_nu, S_nu, r.angle, r.reflected)
    else:
        r, A_r, y_r = None, A_g, y_g
    return Recovery(A_g, y_g, A_r, y_r, g, r, len(nu))
