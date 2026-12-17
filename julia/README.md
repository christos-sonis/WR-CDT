# NormalizedRadonCDT.jl — the Julia baselines

This folder contains the original Julia package `NormalizedRadonCDT` of

1. Matthias Beckmann, Robert Beinert, Jonas Bresch,
   '[Max-Normalized Radon Cumulative Distribution Transform for
   Limited Data Classification](https://doi.org/10.1007/978-3-031-92366-1_19)',
   International Conference on Scale Space and Variational Methods in Computer Vision (SSVM),
   2025, 241-254.
2. Matthias Beckmann, Robert Beinert, Jonas Bresch,
   '[Normalized Radon Cumulative Distribution Transforms for
   Invariance and Robustness in Optimal Transport Based
   Image Classification](https://doi.org/10.1137/25M1767741)',
   SIAM Journal on Imaging Sciences 19 (2026), 677-709; preprint arXiv:2506.08761.

Please cite these papers if you use the code.  The files in `src/`, `test/`, `Project.toml` and
`Manifest.toml` are unchanged; the licence is MIT (`LICENSE`, copyright Matthias Beckmann, Robert Beinert,
Jonas Bresch).  The Python packages `nrcdt` and `radon_transform` (`src/`) of this repository are a translation of this
package and are what the experiments of the WR-CDT paper use.

## Contents

| file | content |
|---|---|
| `src/RadonTransform.jl` | sampled Radon transform of a grey-value image (exact line integrals of the pixel image) |
| `src/RadonCDT.jl` | R-CDT (`RadonCDT`), the normalised R-CDT (`NormRadonCDT`, `normalization`), the max- and mean-normalised R-CDT (`MaxNormRadonCDT`, `MeanNormRadonCDT`; mNR-CDT and aNR-CDT of the paper), `filter_angles` |
| `src/DataTransformations.jl` | random affine transformations and noise models |
| `src/TestImages.jl` | academic test shapes |
| `src/Classify.jl` | nearest-neighbour and SVM evaluation of the earlier papers |
| `test/` | unit test of the Radon transform |

The tvNR-CDT (total variation over the directions of the normalised R-CDT) is not part of the Julia package;
it exists only in Python (`wrcdt.descriptors`).  The Pluto notebooks and experiment scripts of the earlier
papers are not included.

## Usage

Start a Julia REPL in this folder and instantiate the environment:

```julia
import Pkg
Pkg.activate(".")
Pkg.instantiate()
Pkg.test()                                  # runs test/runtests.jl
```

Example (64 quantile levels, 300 radii, 256 equispaced angles, as for LinMNIST in the paper):

```julia
using NormalizedRadonCDT
R = RadonTransform(300, 256, 0.0)
rcdt = RadonCDT(64, R)
Q = rcdt(image)                             # 64 x 256 R-CDT
m = max_normalization(Q)                    # mNR-CDT
a = mean_normalization(Q)                   # aNR-CDT
```
