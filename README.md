# WR-CDT

Code of the paper *From Affine Transformations to Orthogonal Orbits: Injective Radon–CDT Representation*
(Christos Sonis, Jonas Bresch, Gitta Kutyniok).

```sh
conda env create -f environment.yml && conda activate wrcdt
python -m wrcdt.data download-mnist
python -m wrcdt.data install-casia /path/to/chinese_character.npz
python -m pytest
experiments/run_all.sh
```
