# Data

The data are not part of the repository (see the README, section 4.3, for sources and terms).

| file | used by | how to get it |
|---|---|---|
| `MNIST/train-images-idx3-ubyte.gz`, `MNIST/train-labels-idx1-ubyte.gz` | LinMNIST | `python -m wrcdt.data download-mnist` |
| `CASIA_selection/chinese_character.jld2` (or the converted `.npz`): 1000 characters of P. Bliem's Kaggle data set (CASIA Offline database), selected by Beckmann et al. | Chinese characters, recovery | `python -m wrcdt.data download-casia` (from github.com/DrBeckmann/NR-CDT) |

`python -m wrcdt.data download` gets both; `python -m wrcdt.data check` verifies all files against their SHA-256
checksums (listed in `src/wrcdt/data.py`). Set `WRCDT_DATA` to use another folder.
