"""wrcdt -- whitened Radon cumulative distribution transform (WR-CDT) and the experiments of the paper

    C. Sonis, J. Bresch, G. Kutyniok, "From Affine Transformations to Orthogonal Orbits: A Radon-CDT
    Metric on Affine Classes", arXiv:2611.40043 [math.OC], 2026.

Modules
  wr_cdt        the WR-CDT profile: adapted directions, nrcdt's R-CDT there, exact normalisation, half-step correction
  descriptors   the five descriptors of the paper (R-CDT, mNR-CDT, tvNR-CDT, aNR-CDT, WR-CDT), subsampling to N
  orbit         orbit distance over O(2): FFT grid search, all-pairs distances, continuous refinement
  distances     distance matrices (Euclidean / orbit)
  knn           random class splits, 1-NN
  recovery      recovery of a known affine map (point-measure implementation)
  data          LinMNIST and the CASIA characters; data download / installation
  parallel      process pool
Sub-package (earlier code, copied)
  sparse_nrcdt  Python port of SparseNRCDT.jl (Bresch): exact projections of point measures, whitening; the
                point-measure implementation of the WR-CDT used for the recovery of affine maps

Separate packages of this repository (``src/``) that wrcdt builds on
  radon_transform  the sampled Radon transform at equispaced or explicit angles
  nrcdt            Python port of NormalizedRadonCDT.jl (Beckmann, Beinert, Bresch; MIT): R-CDT, mNR-/aNR-CDT,
                   data generation
"""

__version__ = "1.0.0"
