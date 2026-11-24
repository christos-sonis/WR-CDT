# Data

The data are not part of the repository (see the README, section "Data", for the licences).

| file | used by | how to get it |
|---|---|---|
| `MNIST/train-images-idx3-ubyte.gz`, `MNIST/train-labels-idx1-ubyte.gz` | LinMNIST | `python -m wrcdt.data download-mnist` |
| `CASIA_selection/chinese_character.npz` | Chinese characters, recovery | `python -m wrcdt.data install-casia /path/to/chinese_character.npz` |

`python -m wrcdt.data check` verifies all files against their SHA-256 checksums (listed in `wrcdt/data.py`).
Set `WRCDT_DATA` to use another folder.
