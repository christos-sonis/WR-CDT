# WR-CDT — whitened Radon-CDT and the orbit distance over O(2)

This is the code repository of the paper

> Christos Sonis, Jonas Bresch, Gitta Kutyniok,
> **From Affine Transformations to Orthogonal Orbits: A Radon-CDT Metric on Affine Classes**,
> arXiv:2611.40043 [math.OC], 2026, [doi:10.48550/arXiv.2611.40043](https://doi.org/10.48550/arXiv.2611.40043).

It contains the WR-CDT and its orbit distance (Python package `wrcdt`), the earlier descriptors it is compared
with (R-CDT, mNR-CDT, tvNR-CDT, aNR-CDT; in Python and, for all but the tvNR-CDT, in Julia), the experiments of
Section 6 of the paper, and all their results, tables and figures. The Python code in `src/` consists of three
separate packages: `radon_transform` (the Radon transform), `nrcdt` (R-CDT, mNR-CDT, aNR-CDT) and `wrcdt`
(the WR-CDT, the tvNR-CDT pooling, the orbit distance and the experiment code); see 4.1.

**How to cite.** If you use this code, please cite the paper above:

```bibtex
@misc{SonisBreschKutyniok2026,
  author        = {Sonis, Christos and Bresch, Jonas and Kutyniok, Gitta},
  title         = {From Affine Transformations to Orthogonal Orbits: A {Radon-CDT} Metric on Affine Classes},
  year          = {2026},
  eprint        = {2611.40043},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  doi           = {10.48550/arXiv.2611.40043},
  url           = {https://arxiv.org/abs/2611.40043}
}
```

The baselines are those of M. Beckmann, R. Beinert, J. Bresch; please cite them too if you use the baselines:

- *Max-Normalized Radon Cumulative Distribution Transform for Limited Data Classification*, SSVM 2025, LNCS 15667,
  241–254, [doi:10.1007/978-3-031-92366-1_19](https://doi.org/10.1007/978-3-031-92366-1_19) (mNR-CDT);
- *Generalizations of the Normalized Radon Cumulative Distribution Transform for Limited Data Recognition*,
  J. Math. Imaging Vis. 68, 45 (2026), [doi:10.1007/s10851-026-01327-4](https://doi.org/10.1007/s10851-026-01327-4)
  (tvNR-CDT);
- *Normalized Radon Cumulative Distribution Transforms for Invariance and Robustness in Optimal Transport Based
  Image Classification*, SIAM J. Imaging Sci. 19, 677–709 (2026),
  [doi:10.1137/25M1767741](https://doi.org/10.1137/25M1767741), preprint
  [arXiv:2506.08761](https://doi.org/10.48550/arXiv.2506.08761) (aNR-CDT).

**Contents.**
[1 Methods](#1-methods) ·
[2 Experiments and results](#2-experiments-and-results) ·
[3 Installation and running](#3-installation-and-running) ·
[4 Repository layout, origin of the code, data, licence](#4-repository-layout-origin-of-the-code-data-licence)

---

## 1. Methods

A grey-value image f ≥ 0 is treated as the probability measure μ = f / ∫f in the plane. For a direction
θ ∈ S¹, the projection R_θμ = ⟨·, θ⟩#μ is a probability measure on ℝ; F_θ is its distribution function.

### 1.1 R-CDT

The Radon cumulative distribution transform is the family of quantile functions of all projections,

  X_μ(u, θ) = F_θ⁻¹(u),  u ∈ (0, 1), θ ∈ S¹.

Numerically: N equispaced directions θ_c = (cos 2πc/N, sin 2πc/N), c = 0, …, N−1, on the full circle, and
64 quantile levels u_k = k/65, k = 1, …, 64; the descriptor is the 64 × N matrix, compared with the Euclidean
distance.

### 1.2 Normalised R-CDT and its aggregations (mNR-, tvNR-, aNR-CDT)

The normalised R-CDT standardises every direction,

  N_μ(u, θ) = (X_μ(u, θ) − mean_u X_μ(·, θ)) / std_u X_μ(·, θ),

with the sample mean and standard deviation (ddof = 1) of the 64 quantiles. It removes translations and
scalings, but an affine map still remaps the directions. Three aggregations over the N directions give a
vector of 64 values each, compared with the Euclidean distance:

| descriptor | definition |
|---|---|
| mNR-CDT (max) | max_c N_μ(u_k, θ_c) |
| aNR-CDT (mean) | (1/N) Σ_c N_μ(u_k, θ_c) |
| tvNR-CDT (total variation) | Σ_c \|N_μ(u_k, θ_c) − N_μ(u_k, θ_{c−1})\| (periodic, θ_{−1} = θ_{N−1}) |

### 1.3 Whitening, WR-CDT and the orbit distance

Let m_μ and Σ_μ be the mean and the covariance matrix of μ. The whitened measure is
W[μ] = (x ↦ Σ_μ^{−1/2}(x − m_μ))#μ; it has mean 0 and covariance I. The **WR-CDT** is the R-CDT of the
whitened measure,

  X^W_μ(u, φ) = X_{W[μ]}(u, φ).

If ν = (x ↦ Ax + y)#μ with A invertible, then W[ν] = O#W[μ] with the orthogonal matrix
O = Σ_ν^{−1/2} A Σ_μ^{1/2} ∈ O(2), hence X^W_ν(u, φ) = X^W_μ(u, Oᵀφ): affine maps act on the WR-CDT as
rotations and reflections of the directions. The **orbit distance** removes them,

  d(μ, ν) = min_{O ∈ O(2)} ‖X^W_μ − O·X^W_ν‖,  (O·X)(u, φ) = X(u, Oᵀφ),

with the L² norm over u ∈ (0, 1) and φ ∈ S¹ (normalised). Numerically, the minimum runs over the dihedral
group of the N grid directions — the N rotations by 2πs/N (a cyclic shift of the columns) and the N
reflections (column reversal, then a shift) — and the norm is the RMS over the 64 levels and N directions.

**FFT search.** ‖X − gY‖² = ‖X‖² + ‖Y‖² − 2⟨X, gY⟩, and ⟨X, roll(Y, s)⟩ for all shifts s is a circular
cross-correlation along the directions, summed over the levels. One real FFT per profile and branch (Y and
its column reversal) gives all 2N candidates in O(qN log N) instead of O(qN²) (`wrcdt.orbit.orbit_search`;
`orbit_distance_bruteforce` is the direct enumeration, and the tests check that both agree). For many pairs the
FFTs are computed once per profile (`SpectralBank`) and the correlations of all pairs by one batched matrix
product per frequency (`pairwise_orbit_distances`).

### 1.4 Implementation details that matter

- **Adapted directions.** The whitened image is never formed. Since
  ⟨Σ^{−1/2}(x − m), φ⟩ = ‖Σ^{−1/2}φ‖ ⟨x − m, θ⟩ with θ = Σ^{−1/2}φ / ‖Σ^{−1/2}φ‖, and
  ‖Σ^{−1/2}φ‖ = 1/√(θᵀΣθ), column c of the WR-CDT is the R-CDT of the *original* image at the adapted
  direction θ_c, normalised exactly:

    X^W_μ(u, φ_c) = (X_μ(u, θ_c) − ⟨m, θ_c⟩) / √(θ_cᵀ Σ θ_c).

  The adapted directions are kept in the order of c (not sorted) and cover the full circle. nrcdt's Radon
  transform only takes a number of equispaced angles; `radon_transform.RadonTransform` (a subclass) accepts
  explicit angles and inherits the ray integration unchanged (identical sinograms on equispaced angles, tested).
- **Moments in nrcdt's frame.** The h × w image is embedded with pixel side s = √2 / max(h, w), x to the right
  and y up; m and Σ are the weighted moments of the pixel centres, and Σ gets + (s²/12) I because the pixels are
  uniformly filled squares.
- **Exact normalisation.** Column c is centred with ⟨m, θ_c⟩ and scaled with √(θ_cᵀΣθ_c), the exact mean and
  standard deviation of the projection — not with the sample mean and standard deviation of the 64 quantiles,
  as in the NR-CDT.
- **Half-step correction of the CDT.** nrcdt's CDT assigns the cumulative mass of radial sample j to the grid
  point t_j and interpolates linearly, so its quantiles lie half a radial step Δr = 2/(radii − 1) below the exact
  ones (for an image symmetric about its centre, the mean of the 64 quantiles is −Δr/2 instead of 0; this is a
  test). The WR-CDT therefore uses X_μ(u, θ_c) + Δr/2:

    WR-CDT(u_k, φ_c) = (Q_k(θ_c) + Δr/2 − ⟨m, θ_c⟩) / √(θ_cᵀ Σ θ_c),

  where Q_k(θ_c) is nrcdt's quantile at level k/65 (`wrcdt.wr_cdt`).
- **Subsampling.** Every profile is computed once at N = 256; the profile for N = 2, …, 128 is every
  (256/N)-th column. The adapted directions coincide and every column is computed independently, so this equals
  a direct computation with N directions bit for bit (tested).
- **Refinement of the alignment** (`wrcdt.orbit.refine_orbit`). The grid search fixes O only up to half a grid
  step. The refinement minimises RMS(X^W_ν − X^W_μ(·, α_c − β)) (rotations) or RMS(X^W_ν − X^W_μ(·, β − α_c))
  (reflections) over a continuous angle β, re-evaluating the template's profile at the shifted directions: from
  the three best grid elements of each family, a scan of 33 points over ± one grid step, then golden-section
  search to 10⁻¹².
- **Map recovery** (`wrcdt.recovery`). With the grid or refined O (R(β) for a rotation, S(β) =
  [[cos β, sin β], [sin β, −cos β]] for a reflection), Â = Σ_ν^{1/2} O Σ_μ^{−1/2} and ŷ = m_ν − Â m_μ.
- **Point-measure implementation** (`wrcdt.sparse_nrcdt`). The image is the weighted point measure of its pixel
  centres; projections and quantiles are exact (generalised inverse of the atomic distribution function) at the
  midpoint levels (k + ½)/64, on 128 adapted directions of the half circle, completed to 256 by antipodal
  symmetry X(u, φ + π) = −X(1 − u, φ). It evaluates the profile at any direction exactly, which the refinement
  needs.

**Which experiment uses which implementation:**

| experiment | WR-CDT profile | baselines |
|---|---|---|
| LinMNIST (2.1) | raster pipeline (`wrcdt.wr_cdt`: nrcdt's Radon transform and CDT, exact normalisation, half-step correction), 300 radii | nrcdt, 300 radii |
| Chinese characters (2.2) | raster pipeline, 850 radii | nrcdt, 850 radii |
| Recovery of affine maps (2.3) | point-measure implementation (`wrcdt.sparse_nrcdt`), grid search and refinement | — |

---

## 2. Experiments and results

All experiments use 64 quantile levels and N ∈ {2, 4, 8, 16, 32, 64, 128, 256} directions on the full circle
(every profile is computed at N = 256 and subsampled). The pooled descriptors and the R-CDT are compared with
the Euclidean distance, the WR-CDT with the orbit distance. All seeds are fixed; data, splits and queries are
the same for all methods and all N.

### 2.1 LinMNIST

- **Data.** LinMNIST (M. Beckmann, N. Heilenkötter, *Equivariant Neural Networks for Indirect Measurements*,
  SIAM J. Math. Data Sci. 6, 579–601 (2024), [doi:10.1137/23M1582862](https://doi.org/10.1137/23M1582862)), as in
  Beckmann, Beinert and Bresch: the first 500 MNIST training images of each digit 1, …, 9, 0; pixel values below 0.666 set to 0,
  up-scaled by 2 (bilinear) and embedded into 128 × 128 (5000 images). Each image is transformed by its own
  random affine map: scaling of x and y by factors in (0.75, 1), rotation by (−180°, 180°), circular shift by
  (−20, 20) px, each operation about the image centre with bilinear resampling (`wrcdt.data.linmnist`,
  seed 42). Radon transform with 300 radii.
- **Protocol.** 1-NN with 11, 25 and 50 random training images per class; all other images are classified.
  20 random splits per training size, `default_rng([42, size])`. Mean ± standard deviation over the splits.
- **Merged classes.** The same N, training sizes (11, 25, 50 per original digit), splits and 1-NN decisions;
  training and test labels are relabelled before 1-NN: 6 and 9 merged (9 classes), 6 and 9 as well as 2 and 5
  merged (8 classes). Relabelling does not change the nearest neighbour, so the gain from merging is exactly the
  share of test images whose nearest neighbour is the other digit of a merged pair.

![LinMNIST](figures/fig_linmnist.png)

*10 classes: 1-NN accuracy against N with 11 (left), 25 (middle) and 50 (right) training images per class;
mean and standard deviation over 20 splits ([PDF](figures/fig_linmnist.pdf)).*

**LinMNIST, 11 training images per class: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 13.73 ± 0.73 | 12.54 ± 0.48 | 12.58 ± 0.57 | 12.60 ± 0.58 | 12.60 ± 0.57 | 12.60 ± 0.57 | 12.60 ± 0.57 | 12.60 ± 0.57 |
| mNR-CDT | 24.72 ± 1.41 | 34.15 ± 1.69 | 44.92 ± 1.43 | 52.50 ± 1.67 | 56.03 ± 1.75 | 56.61 ± 1.72 | 56.70 ± 1.68 | 56.72 ± 1.68 |
| tvNR-CDT | 17.15 ± 0.87 | 26.06 ± 1.50 | 36.60 ± 1.91 | 43.78 ± 2.13 | 45.87 ± 2.10 | 46.31 ± 1.87 | 46.23 ± 1.83 | 46.19 ± 1.73 |
| aNR-CDT | 22.41 ± 0.84 | 28.42 ± 2.03 | 36.43 ± 1.43 | 39.31 ± 1.61 | 39.45 ± 1.68 | 39.46 ± 1.70 | 39.45 ± 1.71 | 39.43 ± 1.70 |
| **WR-CDT** | **25.93 ± 1.05** | **40.54 ± 1.17** | **62.77 ± 1.51** | **69.77 ± 1.41** | **72.17 ± 1.68** | **72.67 ± 1.71** | **72.74 ± 1.74** | **72.74 ± 1.70** |

**LinMNIST, 25 training images per class: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 15.07 ± 0.37 | 14.24 ± 0.55 | 14.28 ± 0.48 | 14.25 ± 0.50 | 14.24 ± 0.51 | 14.24 ± 0.50 | 14.24 ± 0.49 | 14.24 ± 0.49 |
| mNR-CDT | 27.23 ± 0.78 | 37.81 ± 0.73 | 48.27 ± 1.15 | 56.42 ± 1.79 | 59.95 ± 1.56 | 60.40 ± 1.54 | 60.57 ± 1.51 | 60.61 ± 1.49 |
| tvNR-CDT | 18.49 ± 0.84 | 27.96 ± 1.10 | 39.17 ± 1.12 | 46.79 ± 1.01 | 49.23 ± 1.11 | 49.48 ± 0.98 | 49.45 ± 1.02 | 49.30 ± 0.94 |
| aNR-CDT | 24.31 ± 0.81 | 31.27 ± 0.92 | 39.01 ± 0.84 | 42.60 ± 1.09 | 43.07 ± 1.00 | 43.08 ± 1.00 | 43.08 ± 0.99 | 43.07 ± 1.00 |
| **WR-CDT** | **27.98 ± 1.02** | **44.54 ± 0.60** | **69.43 ± 1.47** | **75.10 ± 1.25** | **77.09 ± 1.11** | **77.51 ± 1.11** | **77.51 ± 1.11** | **77.52 ± 1.14** |

**LinMNIST, 50 training images per class: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 16.94 ± 0.61 | 15.36 ± 0.52 | 16.16 ± 0.51 | 16.14 ± 0.58 | 16.13 ± 0.57 | 16.14 ± 0.57 | 16.14 ± 0.57 | 16.14 ± 0.57 |
| mNR-CDT | 29.32 ± 0.80 | 40.59 ± 1.04 | 50.98 ± 0.75 | 59.39 ± 0.74 | 63.21 ± 0.83 | 63.76 ± 0.91 | 63.81 ± 0.90 | 63.82 ± 0.88 |
| tvNR-CDT | 19.89 ± 0.91 | 30.10 ± 0.75 | 40.82 ± 0.83 | 48.40 ± 1.08 | 51.29 ± 0.86 | 51.57 ± 0.67 | 51.57 ± 0.70 | 51.48 ± 0.69 |
| aNR-CDT | 26.10 ± 0.67 | 33.02 ± 0.73 | 40.72 ± 0.71 | 44.82 ± 0.63 | 45.16 ± 0.62 | 45.21 ± 0.62 | 45.20 ± 0.60 | 45.20 ± 0.62 |
| **WR-CDT** | **30.49 ± 0.56** | **48.17 ± 0.97** | **73.28 ± 0.87** | **78.01 ± 0.63** | **80.04 ± 0.63** | **80.66 ± 0.52** | **80.70 ± 0.48** | **80.69 ± 0.49** |

**Merged classes.**

![LinMNIST, 6 and 9 merged](figures/fig_linmnist_merged_9.png)

*6 and 9 merged (9 classes), 11 / 25 / 50 training images per original digit
([PDF](figures/fig_linmnist_merged_9.pdf)).*

![LinMNIST, 6 and 9 as well as 2 and 5 merged](figures/fig_linmnist_merged_8.png)

*6 and 9 as well as 2 and 5 merged (8 classes) ([PDF](figures/fig_linmnist_merged_8.pdf)).*

**LinMNIST with merged classes, N = 256, 50 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits; training and test labels relabelled before 1-NN**

| method | 10 classes | 6&9 merged (9 classes) | gain (9 classes) | 6&9, 2&5 merged (8 classes) | gain (8 classes) |
|---|---:|---:|---:|---:|---:|
| R-CDT | 16.14 ± 0.57 | 18.88 ± 0.52 | +2.74 | 20.81 ± 0.54 | +4.67 |
| mNR-CDT | 63.82 ± 0.88 | 67.22 ± 0.87 | +3.39 | 70.13 ± 0.72 | +6.30 |
| tvNR-CDT | 51.48 ± 0.69 | 56.35 ± 0.57 | +4.87 | 59.37 ± 0.60 | +7.89 |
| aNR-CDT | 45.20 ± 0.62 | 48.59 ± 0.69 | +3.39 | 51.19 ± 0.72 | +5.99 |
| **WR-CDT** | **80.69 ± 0.49** | **83.21 ± 0.43** | **+2.52** | **85.40 ± 0.48** | **+4.71** |

The gains are in percentage points. The paper states the WR-CDT gains relative to the 10-class accuracy:
83.21 / 80.69 = +3.12 % and 85.40 / 80.69 = +5.84 %.

<details>
<summary>Merged classes: all N, 11 / 25 / 50 training images per original digit (six tables)</summary>

**LinMNIST, 6 and 9 merged (9 classes), 11 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions; training and test labels relabelled before 1-NN**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 16.18 ± 0.72 | 15.10 ± 0.44 | 15.20 ± 0.51 | 15.23 ± 0.53 | 15.22 ± 0.53 | 15.22 ± 0.53 | 15.22 ± 0.53 | 15.22 ± 0.53 |
| mNR-CDT | 27.64 ± 1.52 | 37.40 ± 1.77 | 48.43 ± 1.33 | 56.22 ± 1.74 | 59.66 ± 1.76 | 60.14 ± 1.75 | 60.22 ± 1.71 | 60.25 ± 1.72 |
| tvNR-CDT | 19.70 ± 0.74 | 29.02 ± 1.57 | 41.09 ± 2.12 | 49.00 ± 2.29 | 50.94 ± 2.27 | 51.33 ± 2.01 | 51.24 ± 2.02 | 51.11 ± 1.88 |
| aNR-CDT | 25.08 ± 0.97 | 31.66 ± 2.12 | 39.60 ± 1.68 | 42.58 ± 1.69 | 42.71 ± 1.73 | 42.71 ± 1.77 | 42.70 ± 1.77 | 42.68 ± 1.76 |
| **WR-CDT** | **28.63 ± 1.16** | **44.11 ± 1.19** | **66.23 ± 1.17** | **73.06 ± 1.15** | **75.28 ± 1.27** | **75.76 ± 1.29** | **75.81 ± 1.33** | **75.82 ± 1.32** |

**LinMNIST, 6 and 9 merged (9 classes), 25 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions; training and test labels relabelled before 1-NN**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 17.54 ± 0.56 | 16.65 ± 0.57 | 16.93 ± 0.61 | 16.88 ± 0.62 | 16.87 ± 0.63 | 16.88 ± 0.62 | 16.87 ± 0.61 | 16.87 ± 0.61 |
| mNR-CDT | 30.27 ± 0.72 | 40.97 ± 0.96 | 51.82 ± 1.05 | 60.20 ± 1.77 | 63.40 ± 1.45 | 63.85 ± 1.52 | 64.00 ± 1.47 | 64.03 ± 1.47 |
| tvNR-CDT | 21.11 ± 0.98 | 30.86 ± 1.31 | 43.55 ± 1.26 | 51.79 ± 0.92 | 54.28 ± 0.99 | 54.37 ± 0.84 | 54.32 ± 0.87 | 54.17 ± 0.83 |
| aNR-CDT | 27.04 ± 0.75 | 34.53 ± 0.82 | 42.44 ± 0.66 | 46.01 ± 1.10 | 46.46 ± 0.99 | 46.46 ± 0.98 | 46.45 ± 0.98 | 46.44 ± 0.98 |
| **WR-CDT** | **30.78 ± 1.07** | **47.95 ± 0.70** | **72.41 ± 1.25** | **77.92 ± 1.06** | **79.82 ± 0.86** | **80.21 ± 0.86** | **80.21 ± 0.85** | **80.22 ± 0.87** |

**LinMNIST, 6 and 9 merged (9 classes), 50 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions; training and test labels relabelled before 1-NN**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 19.51 ± 0.70 | 17.91 ± 0.55 | 18.88 ± 0.51 | 18.87 ± 0.54 | 18.87 ± 0.53 | 18.87 ± 0.52 | 18.88 ± 0.52 | 18.88 ± 0.52 |
| mNR-CDT | 32.41 ± 0.89 | 43.73 ± 1.00 | 54.35 ± 0.76 | 63.20 ± 0.72 | 66.63 ± 0.86 | 67.12 ± 0.92 | 67.19 ± 0.89 | 67.22 ± 0.87 |
| tvNR-CDT | 22.59 ± 0.95 | 33.10 ± 0.76 | 45.10 ± 0.94 | 53.43 ± 0.99 | 56.26 ± 0.78 | 56.48 ± 0.59 | 56.47 ± 0.57 | 56.35 ± 0.57 |
| aNR-CDT | 28.81 ± 0.80 | 36.24 ± 0.86 | 44.11 ± 0.76 | 48.28 ± 0.71 | 48.57 ± 0.64 | 48.61 ± 0.66 | 48.58 ± 0.67 | 48.59 ± 0.69 |
| **WR-CDT** | **33.31 ± 0.58** | **51.56 ± 0.92** | **76.12 ± 0.73** | **80.84 ± 0.49** | **82.65 ± 0.51** | **83.16 ± 0.42** | **83.21 ± 0.41** | **83.21 ± 0.43** |

**LinMNIST, 6 and 9 as well as 2 and 5 merged (8 classes), 11 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions; training and test labels relabelled before 1-NN**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 17.92 ± 0.83 | 17.27 ± 0.52 | 17.33 ± 0.59 | 17.36 ± 0.61 | 17.35 ± 0.62 | 17.35 ± 0.62 | 17.35 ± 0.62 | 17.35 ± 0.61 |
| mNR-CDT | 29.71 ± 1.62 | 39.31 ± 1.79 | 50.58 ± 1.26 | 58.81 ± 1.79 | 62.34 ± 1.91 | 62.83 ± 1.91 | 62.91 ± 1.86 | 62.94 ± 1.87 |
| tvNR-CDT | 21.79 ± 0.91 | 31.34 ± 1.65 | 43.55 ± 2.22 | 51.91 ± 2.46 | 53.81 ± 2.48 | 54.16 ± 2.20 | 54.08 ± 2.19 | 53.93 ± 2.06 |
| aNR-CDT | 27.39 ± 1.04 | 33.56 ± 2.17 | 42.01 ± 1.69 | 45.25 ± 1.67 | 45.38 ± 1.77 | 45.37 ± 1.82 | 45.37 ± 1.82 | 45.34 ± 1.81 |
| **WR-CDT** | **30.58 ± 1.19** | **46.76 ± 1.30** | **68.54 ± 1.26** | **75.38 ± 1.04** | **77.70 ± 1.02** | **78.19 ± 1.05** | **78.26 ± 1.09** | **78.26 ± 1.07** |

**LinMNIST, 6 and 9 as well as 2 and 5 merged (8 classes), 25 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions; training and test labels relabelled before 1-NN**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 19.17 ± 0.57 | 18.63 ± 0.60 | 18.94 ± 0.66 | 18.88 ± 0.70 | 18.87 ± 0.70 | 18.87 ± 0.69 | 18.87 ± 0.68 | 18.87 ± 0.68 |
| mNR-CDT | 32.44 ± 0.73 | 42.99 ± 1.00 | 54.15 ± 1.08 | 62.95 ± 1.59 | 66.23 ± 1.34 | 66.67 ± 1.40 | 66.83 ± 1.38 | 66.86 ± 1.37 |
| tvNR-CDT | 23.17 ± 1.07 | 33.19 ± 1.26 | 46.07 ± 1.31 | 54.73 ± 0.89 | 57.24 ± 1.06 | 57.31 ± 0.95 | 57.23 ± 1.03 | 57.02 ± 1.00 |
| aNR-CDT | 29.28 ± 0.80 | 36.48 ± 0.92 | 44.87 ± 0.85 | 48.70 ± 1.24 | 49.15 ± 1.08 | 49.16 ± 1.07 | 49.16 ± 1.07 | 49.13 ± 1.09 |
| **WR-CDT** | **32.95 ± 1.02** | **50.77 ± 0.74** | **74.74 ± 1.17** | **80.18 ± 0.98** | **82.18 ± 0.76** | **82.55 ± 0.84** | **82.57 ± 0.87** | **82.58 ± 0.87** |

**LinMNIST, 6 and 9 as well as 2 and 5 merged (8 classes), 50 training images per original digit: 1-NN accuracy (%) ± standard deviation over 20 random splits, against the number N of directions; training and test labels relabelled before 1-NN**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 21.14 ± 0.76 | 19.94 ± 0.67 | 20.82 ± 0.53 | 20.81 ± 0.57 | 20.81 ± 0.56 | 20.81 ± 0.55 | 20.81 ± 0.55 | 20.81 ± 0.54 |
| mNR-CDT | 34.46 ± 0.90 | 45.72 ± 1.00 | 56.82 ± 0.79 | 65.98 ± 0.70 | 69.51 ± 0.71 | 70.03 ± 0.75 | 70.11 ± 0.73 | 70.13 ± 0.72 |
| tvNR-CDT | 24.58 ± 0.96 | 35.56 ± 0.80 | 47.76 ± 0.97 | 56.52 ± 0.96 | 59.36 ± 0.83 | 59.52 ± 0.61 | 59.52 ± 0.64 | 59.37 ± 0.60 |
| aNR-CDT | 31.12 ± 0.71 | 38.41 ± 0.83 | 46.58 ± 0.73 | 50.90 ± 0.75 | 51.14 ± 0.65 | 51.20 ± 0.69 | 51.18 ± 0.70 | 51.19 ± 0.72 |
| **WR-CDT** | **35.47 ± 0.58** | **54.52 ± 1.01** | **78.29 ± 0.73** | **83.05 ± 0.53** | **84.87 ± 0.52** | **85.33 ± 0.48** | **85.40 ± 0.47** | **85.40 ± 0.48** |

</details>

Per split: `results/linmnist/accuracy_per_split.csv` (10 classes), `merged_per_split.csv` (9 and 8 classes);
LaTeX: `results/linmnist/*.tex`.

### 2.2 Chinese characters

- **Data.** The first 1000 classes of the handwritten Chinese character data set of P. Bliem (Kaggle, from the
  CASIA Offline database), one image per class, as selected by Beckmann, Beinert and Bresch (see 4.3),
  inverted (white strokes on
  black) and embedded into 128 × 128: the templates. Queries: random affine copies of the templates, scaling of
  x and y by (0.5, 1), rotation by (−180°, 180°), shearing of x and y by (−25°, 25°), shift by (−20, 20) px;
  5 copies per character (5000 queries) and, independently, 50 copies per character (50 000 queries), both
  generated template by template with seed 42 (`wrcdt.data.chinese_stream`). Radon transform with 850 radii.
- **Protocol.** Each query is assigned the template at the smallest distance (1000 classes). Accuracy ±
  binomial standard error √(p(1 − p)/queries).

![Chinese characters](figures/fig_chinese_overlay_nolabels.png)

*Nearest-template accuracy (%) against the number N of directions: 50 000 queries (solid, ± binomial standard
error) and 5000 queries (dashed, transparent); the figure of the paper, without axis labels
([PDF](figures/fig_chinese_overlay_nolabels.pdf)). The 50 000-query curves alone, with axis labels:
[fig_chinese](figures/fig_chinese.pdf).*

**Chinese characters, N = 256: nearest-template accuracy (%) ± binomial standard error**

| method | 5 000 queries | 50 000 queries |
|---|---:|---:|
| R-CDT | 0.32 ± 0.08 | 0.22 ± 0.02 |
| mNR-CDT | 99.82 ± 0.06 | 99.84 ± 0.02 |
| tvNR-CDT | 93.80 ± 0.34 | 93.61 ± 0.11 |
| aNR-CDT | 61.68 ± 0.69 | 61.08 ± 0.22 |
| **WR-CDT** | **99.88 ± 0.05** | **99.90 ± 0.01** |

**Chinese characters, 1000 templates, 5 000 queries: nearest-template accuracy (%) ± binomial standard error, against the number N of directions**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 0.22 ± 0.07 | 0.34 ± 0.08 | 0.34 ± 0.08 | 0.32 ± 0.08 | 0.32 ± 0.08 | 0.32 ± 0.08 | 0.32 ± 0.08 | 0.32 ± 0.08 |
| mNR-CDT | 8.30 ± 0.39 | 13.82 ± 0.49 | 34.22 ± 0.67 | 81.84 ± 0.55 | 98.42 ± 0.18 | 99.78 ± 0.07 | 99.82 ± 0.06 | 99.82 ± 0.06 |
| tvNR-CDT | 5.74 ± 0.33 | 8.12 ± 0.39 | 13.52 ± 0.48 | 47.08 ± 0.71 | 83.70 ± 0.52 | 92.62 ± 0.37 | 93.90 ± 0.34 | 93.80 ± 0.34 |
| aNR-CDT | 5.76 ± 0.33 | 6.32 ± 0.34 | 16.10 ± 0.52 | 55.18 ± 0.70 | 61.82 ± 0.69 | 61.70 ± 0.69 | 61.72 ± 0.69 | 61.68 ± 0.69 |
| **WR-CDT** | **8.70 ± 0.40** | **23.06 ± 0.60** | **58.20 ± 0.70** | **98.06 ± 0.20** | **99.88 ± 0.05** | **99.88 ± 0.05** | **99.88 ± 0.05** | **99.88 ± 0.05** |

**Chinese characters, 1000 templates, 50 000 queries: nearest-template accuracy (%) ± binomial standard error, against the number N of directions**

| method | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-CDT | 0.29 ± 0.02 | 0.23 ± 0.02 | 0.23 ± 0.02 | 0.22 ± 0.02 | 0.22 ± 0.02 | 0.22 ± 0.02 | 0.22 ± 0.02 | 0.22 ± 0.02 |
| mNR-CDT | 8.61 ± 0.13 | 13.85 ± 0.15 | 34.51 ± 0.21 | 82.55 ± 0.17 | 98.47 ± 0.05 | 99.78 ± 0.02 | 99.84 ± 0.02 | 99.84 ± 0.02 |
| tvNR-CDT | 6.10 ± 0.11 | 8.54 ± 0.12 | 13.44 ± 0.15 | 46.84 ± 0.22 | 83.89 ± 0.16 | 92.38 ± 0.12 | 93.57 ± 0.11 | 93.61 ± 0.11 |
| aNR-CDT | 6.39 ± 0.11 | 6.30 ± 0.11 | 17.27 ± 0.17 | 56.05 ± 0.22 | 61.07 ± 0.22 | 61.06 ± 0.22 | 61.08 ± 0.22 | 61.08 ± 0.22 |
| **WR-CDT** | **9.14 ± 0.13** | **23.17 ± 0.19** | **57.81 ± 0.22** | **97.99 ± 0.06** | **99.89 ± 0.01** | **99.90 ± 0.01** | **99.90 ± 0.01** | **99.90 ± 0.01** |

Number of errors per method and N: `results/chinese/accuracy_{5000,50000}.csv`.

### 2.3 Recovery of a known affine map

- **Templates.** The 1000 CASIA characters, 128 × 128, in the centre of a 256 × 256 canvas; one frame in
  pixel units with the origin at the canvas centre. (Nearly) symmetric templates are excluded, because their map
  is not identifiable: the *symmetry gap* — the smallest RMS distance between the template's WR-CDT profile and
  its images under all grid reflections and all grid rotations by at least 15° — must be at least 0.05. This
  keeps 989 of the 1000 templates (`results/recovery/templates.csv`).
- **Maps.** 5000 pairs, 1250 for each condition number κ ∈ {1, 2, 4, 8}:
  A = s R(a₁) diag(√κ, 1/√κ) R(a₂) F with a₁, a₂ ~ U[0, 2π), s ~ U[0.5, 0.8], F = diag(1, −1) with
  probability ½ (a reflection), else I, and y ~ U[−10, 10]² px. Per κ, `default_rng([2026, κ])` draws the maps
  and a random order in which the kept templates are used cyclically. A map is redrawn while less than 99.9 % of
  the template mass would land inside the canvas (no redraws were needed).
- **Query.** The template on the canvas resampled under the map with bilinear interpolation (zero outside the
  canvas, no prefilter): ν(p) = template(A⁻¹(p − y)).
- **Estimate.** Point-measure WR-CDT profiles with N = 256, 64 levels; FFT grid search over the 512 grid
  elements of O(2), then the refinement (1.4); Â, ŷ from the moments.
- **Errors.** With D = Â − A and d = ŷ − y: the RMS error of the mapped template points,
  √(trace(D Σ_μ Dᵀ) + ‖D m_μ + d‖²), relative to the RMS radius √(trace(A Σ_μ Aᵀ)) of the query (relative RMS
  error), and the relative matrix error ‖D‖_F / ‖A‖_F.

![Recovery](figures/fig_recovery_wide.png)

*Template, query and query with the template mapped by the refined estimate (contour) for the pair with the
median error (character 852, κ = 1, with reflection; relative RMS error 0.28 %, 0.04 px) (left) and the κ = 8 pair with the median error (character 972, κ = 8, no reflection; relative RMS error 0.33 %, 0.09 px) (right)
([PDF](figures/fig_recovery_wide.pdf)).*

**Recovery of a known affine map from the WR-CDT profiles (N = 256), query resampled bilinearly: relative RMS error of the mapped template points and relative matrix error ‖Â − A‖F / ‖A‖F, per condition number κ (1250 pairs each), refined and grid estimate**

| κ | estimate | pairs | rel. RMS error % (median) | rel. RMS error % (95th perc.) | rel. matrix error % (median) | rel. matrix error % (95th perc.) | rel. RMS error < 2 % (share of pairs, %) | reflection identified % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | refined | 1250 | 0.23 | 0.55 | 0.18 | 0.47 | 100.0 | 100.0 |
| 2 | refined | 1250 | 0.27 | 0.66 | 0.20 | 0.54 | 99.9 | 100.0 |
| 4 | refined | 1250 | 0.31 | 1.03 | 0.22 | 0.75 | 99.2 | 100.0 |
| 8 | refined | 1250 | 0.33 | 1.61 | 0.24 | 1.14 | 97.3 | 100.0 |
| all | refined | 5000 | 0.28 | 0.94 | 0.21 | 0.73 | 99.1 | 100.0 |
| 1 | grid | 1250 | 0.70 | 1.23 | 0.72 | 1.46 | 100.0 | 100.0 |
| 2 | grid | 1250 | 0.68 | 1.26 | 0.70 | 1.52 | 99.8 | 100.0 |
| 4 | grid | 1250 | 0.76 | 1.42 | 0.71 | 1.56 | 99.0 | 100.0 |
| 8 | grid | 1250 | 0.79 | 1.77 | 0.72 | 1.83 | 96.2 | 100.0 |
| all | grid | 5000 | 0.73 | 1.39 | 0.71 | 1.58 | 98.8 | 100.0 |

Per pair (true map, both estimates, all errors, orbit distance at the minimiser):
`results/recovery/per_pair.csv`; all statistics in full precision (also the mean errors and the RMS error in
pixels): `results/recovery/summary.csv`.

---

## 3. Installation and running

### 3.1 Installation

With [conda](https://github.com/conda-forge/miniforge) (Linux, x86-64):

```sh
git clone https://github.com/christos-sonis/WR-CDT.git && cd WR-CDT
conda env create -f environment.yml          # Python 3.11 and pinned packages; installs wrcdt in editable mode
conda activate wrcdt
```

Creating the environment downloads all packages and can take a while (19 min on our workstation).
`environment.yml` pins the exact versions that produced the results (Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1,
Matplotlib 3.11.2, OpenBLAS 0.3.34, pycairo 1.29.1, h5py 3.16.0). The figures are typeset with LaTeX (`latex`, `dvipng`, the
`newtx` fonts, e.g. from TeX Live); without them the figure script falls back to matplotlib's own text
rendering. Without conda: `pip install -e ".[test]"` in an environment with Python ≥ 3.11 (`[test]` adds
pytest, needed for 3.4; the tests also pass with the newest, unpinned packages).

### 3.2 Using the WR-CDT on your own images

The installation provides three Python packages from `src/` (4.1): `radon_transform` (the sampled Radon
transform), `nrcdt` (R-CDT, mNR-CDT, aNR-CDT; Python port of NormalizedRadonCDT.jl) and `wrcdt` (the WR-CDT,
the orbit distance and the experiment code). An image is a 2-D array of non-negative grey values;
`wr_cdt(image, radii)` returns its WR-CDT profile, 64 quantile levels × 256 directions, where `radii` is the
number of radial samples of the Radon transform (the experiments use 300 for LinMNIST and 850 for the Chinese
characters). `orbit_search` gives the orbit distance between two profiles and the grid rotation or reflection
that attains it:

```python
import numpy as np
from nrcdt.data_transformations import affine_warp
from wrcdt.orbit import orbit_search
from wrcdt.wr_cdt import wr_cdt

F = np.zeros((64, 64)); F[14:50, 22:28] = 1; F[14:20, 28:46] = 1; F[30:35, 28:40] = 1   # a block letter F
L = np.zeros((64, 64)); L[14:50, 20:27] = 1; L[43:50, 27:46] = 1                        # a block letter L
A = np.array([[0.8, -0.3], [0.2, 0.7]]) @ np.diag([-1.0, 1.0])     # an affine map with a reflection
X = wr_cdt(F, radii=300)                       # 64 quantile levels x 256 directions
Y = wr_cdt(affine_warp(F, A), radii=300)       # the F, mapped by A and resampled bilinearly
Z = wr_cdt(L, radii=300)
r = orbit_search(X, Y)                         # minimum over all circular shifts, with and without reversal
print(f"{r.distance:.3f} {r.reflected}")       # 0.004 True: the affine copy is close, the reflection is detected
print(f"{orbit_search(X, Z).distance:.3f}")    # 0.114: a different letter is far away
```

The profile on N < 256 directions is `X[:, ::256 // N]`. The baselines are in `wrcdt.descriptors` (`rcdt`,
`pooled`, `descriptor`), the recovery of an affine map in `wrcdt.recovery`, and the Radon transform at explicit
angles is `radon_transform.RadonTransform`.

### 3.3 Data

```sh
python -m wrcdt.data download        # MNIST training images and labels (11 MB) and the CASIA selection (5 MB)
python -m wrcdt.data check           # SHA-256 checksums of all data files
```

`download-mnist` and `download-casia` get one of the two; `install-casia FILE` installs a local copy of the
CASIA selection (`.jld2` or the converted `.npz`) after checking its checksum. The data live in `data/` (or in
`$WRCDT_DATA`) and are not part of the repository (sources and terms: 4.3).

### 3.4 Tests

```sh
python -m pytest            # 6 tests, about 10 s
```

They check that the Radon transform with explicit angles equals the original on equispaced angles; the
half-step correction on centred symmetric images; that subsampling the directions equals a direct computation;
that an affinely distorted copy (with a reflection) is much closer in the orbit distance than any other image;
that the FFT search equals direct enumeration; and that the map recovery is exact (relative error < 10⁻⁹) for a
point-measure copy.

### 3.5 Experiments, tables and figures

Run from the repository root. Each experiment prints a run-time estimate (measured on a sample) before it
starts and writes its results to `results/`; intermediate files go to `cache/` (git-ignored).

| step | command | run time (32 cores) | results |
|---|---|---|---|
| LinMNIST, 10 classes and merged classes | `python experiments/linmnist.py` | 10 min | `results/linmnist/` |
| recovery of affine maps | `python experiments/recovery.py` | 45 min | `results/recovery/` |
| Chinese characters, 5000 queries | `python experiments/chinese.py --queries 5000` | 39 min, plus 7 min for the 1000 template profiles on the first Chinese run | `results/chinese/` |
| Chinese characters, 50 000 queries | `python experiments/chinese.py --queries 50000` | 6 h 17 min | `results/chinese/` |
| tables and figures | `python experiments/make_figures_tables.py` | 5 s | `results/*/table_*`, `figures/` |
| everything, in this order | `experiments/run_all.sh` | about 8 h (7 h 53 min measured with cached template profiles) | |

The run times were measured on a shared 32-core workstation, with 12 worker processes for the Radon transforms
(`--jobs`; they are memory-bound, more processes do not help) and 30 for the recovery. Options: `--jobs N`,
`--estimate-only`. The main process uses at most 16 BLAS threads (`WRCDT_BLAS_THREADS`).

**Checking a reproduction.** The experiments and the figure script overwrite the files in `results/` and
`figures/` that are part of the repository, so after a run

```sh
git status --short results figures           # lists every file that differs from the published results
```

shows whether the run reproduced them. When we repeated LinMNIST, the recovery and the Chinese characters with
5000 queries from a fresh copy, all their CSV files and all tables and PNG figures were byte-identical; only the
PDFs differ, because they store their creation date (they render identically). `git checkout results figures` restores the published files.

**Resuming.** The experiments store their intermediate results in chunks (LinMNIST profiles: 500 images;
Chinese characters: 1000 queries; recovery: 250 pairs). A stopped run continues where it stopped when the same
command is started again; `run_all.sh` can be restarted as a whole. Deleting `cache/` starts from scratch.

**Long runs and logging out.** `experiments/run_detached.sh` starts `run_all.sh` as a user systemd service,
which keeps running when the terminal is closed and, with `loginctl enable-linger $USER`, after logout:

```sh
experiments/run_detached.sh                  # start or resume
tail -f cache/logs/run_all.log               # progress with the expected end of each step
systemctl --user status wrcdt-experiments    # running?
systemctl --user stop wrcdt-experiments      # stop (stored chunks are kept)
```

**Tables and figures only.** `python experiments/make_figures_tables.py` reads only the CSV files in `results/`
(and the CASIA templates for the recovery figure) and writes every table as CSV, Markdown and LaTeX next to its
data, and the figures as PDF (at their printed size for a 122 mm text width) and PNG to `figures/`.

---

## 4. Repository layout, origin of the code, data, licence

### 4.1 Layout

```
README.md                   this file
CITATION.cff                citation metadata (GitHub "Cite this repository")
LICENSE                     MIT licence of the new code
environment.yml             conda environment with pinned versions
pyproject.toml              the Python packages radon_transform, nrcdt, wrcdt
src/                        the Python code: three separate packages, each depending only on those above it
  radon_transform/            the sampled Radon transform (shared by all descriptors)
    equispaced.py               nrcdt's Radon transform at equispaced angles (MIT, LICENSE)
    explicit.py                 the same at explicit angles (subclass; the ray integration is inherited)
  nrcdt/                      the NR-CDTs: Python port of NormalizedRadonCDT.jl (MIT, LICENSE)
    radon_cdt.py                R-CDT, normalisation, mNR-CDT, aNR-CDT
    test_images.py, data_transformations.py, datasets.py   data generation, affine maps, MNIST / CASIA loaders
  wrcdt/                      the WR-CDT of the paper
    wr_cdt.py                   WR-CDT profile (adapted directions, exact normalisation, half-step correction)
    descriptors.py              the five descriptors of the paper, subsampling to N directions
    orbit.py                    orbit distance: FFT grid search, all pairs, brute force, refinement
    distances.py                distance matrices (Euclidean, orbit)
    knn.py                      random class splits, 1-NN
    recovery.py                 recovery of affine maps (point-measure profiles, raster queries, errors)
    data.py                     LinMNIST, CASIA characters, data download and checks (python -m wrcdt.data)
    parallel.py                 process pool
    sparse_nrcdt/               point-measure implementation (Python port of SparseNRCDT.jl)
julia/                      NormalizedRadonCDT.jl: the baselines in Julia (MIT)
experiments/
  linmnist.py                 LinMNIST and merged classes
  chinese.py                  Chinese characters (--queries 5000 | 50000)
  recovery.py                 recovery of affine maps
  make_figures_tables.py      all tables and figures from results/
  run_all.sh                  everything in order (resumable)
  run_detached.sh             run_all.sh as a user systemd service
tests/                      test suite (python -m pytest)
results/
  linmnist/                   accuracy.csv, accuracy_per_split.csv (10 classes), merged.csv, merged_per_split.csv
                              (9 and 8 classes), table_train*, table_merged*
  chinese/                    accuracy_5000.csv, accuracy_50000.csv, table_*
  recovery/                   templates.csv, per_pair.csv, summary.csv, table_recovery.*
figures/                    fig_linmnist, fig_linmnist_merged_9, fig_linmnist_merged_8, fig_chinese,
                            fig_chinese_overlay_nolabels, fig_recovery_wide (.pdf, .png)
data/                       the data (not in git; see data/README.md)
cache/                      intermediate files and logs (not in git)
```

### 4.2 Origin of the code

| part | origin | changes |
|---|---|---|
| `src/nrcdt/` | Python port of NormalizedRadonCDT.jl, the code of the SSVM 2025 and SIAM J. Imaging Sci. papers of Beckmann, Beinert and Bresch cited above (MIT licence, `src/nrcdt/LICENSE`) | none, except that `classify.py` (evaluation of the earlier papers) is left out and its import removed from `__init__.py`, and that `radon_transform.py` is moved to `src/radon_transform/equispaced.py` (unchanged), from where `__init__.py` and `radon_cdt.py` import it |
| `src/radon_transform/equispaced.py` | `radon_transform.py` of the same port (MIT licence, `src/radon_transform/LICENSE`) | none |
| `src/wrcdt/sparse_nrcdt/` | Python port of SparseNRCDT.jl 0.3.0 by Jonas Bresch | none, except that `orbit_classifier.py` and `test_data.py` are left out and their imports removed from `__init__.py` |
| `julia/` | NormalizedRadonCDT.jl (`src/`, `test/`, `Project.toml`, `Manifest.toml`; MIT licence, `julia/LICENSE`) | none (new `README.md`); the tvNR-CDT has no Julia implementation |
| `src/radon_transform/explicit.py` | nrcdt's Radon transform, extended to explicit angles | new subclass; the ray integration is inherited |
| `src/wrcdt/wr_cdt.py`, `orbit.py`, `descriptors.py`, `recovery.py`, `data.py`, … | written for the paper | |

### 4.3 Data

- **MNIST** (Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits*). The original site
  states no licence, and copies on the web carry different ones (CC BY-SA 3.0, MIT, CC0); the files are
  therefore not redistributed here. `python -m wrcdt.data download-mnist` downloads the two training files from
  public mirrors and checks their SHA-256 checksums.
- **Chinese characters.** Source: P. Bliem, *Handwritten Chinese Character (Hanzi) Datasets*, Kaggle, 2020,
  [kaggle.com/datasets/pascalbliem/handwritten-chinese-character-hanzi-datasets](https://www.kaggle.com/datasets/pascalbliem/handwritten-chinese-character-hanzi-datasets)
  (the reference of the paper). Beckmann, Beinert and Bresch took the first 1000 classes of this data set and the
  first image of each class as template (arXiv:2506.08761, Section 5.2, preprint of the SIAM J. Imaging Sci. paper) and distribute this selection with their
  code at [github.com/DrBeckmann/NR-CDT](https://github.com/DrBeckmann/NR-CDT)
  (`data/CASIA_selection/chinese_character.jld2`, SHA-256 `0af6a050…3a02ed7`); `python -m wrcdt.data
  download-casia` downloads it from there and checks the checksum.
  Bliem's images are the handwritten samples of the CASIA Offline Chinese Handwriting Database of the National
  Laboratory of Pattern Recognition, Institute of Automation, Chinese Academy of Sciences (C.-L. Liu, F. Yin,
  D.-H. Wang, Q.-F. Wang, *CASIA online and offline Chinese handwriting databases*, ICDAR 2011), converted to
  PNG. CASIA keeps the copyright and releases the samples free of charge for academic research only, under an
  agreement that restricts their use to the applicant's group
  ([conditions of use](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)); the images are
  therefore not part of this repository, and publications using them should also acknowledge CASIA.

### 4.4 Licence

MIT licence (`LICENSE`), copyright Christos Sonis, Jonas Bresch, Gitta Kutyniok. The earlier code keeps its
own MIT licence and copyright notice (Matthias Beckmann, Robert Beinert, Jonas Bresch): `src/nrcdt/LICENSE`,
`src/radon_transform/LICENSE` and `julia/LICENSE`. The data are not covered by these licences (4.3).
