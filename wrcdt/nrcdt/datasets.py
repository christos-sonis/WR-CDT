"""Dataset access: MNIST (downloaded on demand) and the CASIA selection.

* :func:`load_mnist` replaces ``MLDatasets.MNIST(:train)``.  The four IDX
  files are downloaded once into ``data/MNIST`` (or ``root``) and parsed with
  NumPy.  ``features`` is an array ``(N, 28, 28)`` of floats in ``[0, 1]``,
  ``targets`` an integer array ``(N,)`` -- in the original file order.
* :func:`load_casia` replaces ``JLD2.load("data/CASIA_selection/chinese_character.jld2")``.
  The 1000 hand-written characters are read from the NPZ copy that ships with
  the repository (falling back to the JLD2 file through ``h5py``).
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["MNIST", "load_mnist", "load_casia", "data_root"]

_REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """The ``data`` directory of the repository (override with ``NRCDT_DATA``)."""
    return Path(os.environ.get("NRCDT_DATA", _REPO_ROOT / "data"))


# ----------------------------------------------------------------------
# MNIST
# ----------------------------------------------------------------------
_MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
)
_MNIST_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}


@dataclass
class MNIST:
    """Container mimicking ``MLDatasets.MNIST``: ``features`` ``(N, 28, 28)``, ``targets`` ``(N,)``."""

    features: np.ndarray
    targets: np.ndarray
    split: str = "train"

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx):
        return MNIST(self.features[idx], self.targets[idx], self.split)


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(target)


def _fetch_mnist_file(name: str, root: Path) -> Path:
    path = root / name
    if path.exists():
        return path
    errors = []
    for mirror in _MNIST_MIRRORS:
        try:
            _download(mirror + name, path)
            return path
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append(f"{mirror}{name}: {exc}")
    raise RuntimeError("could not download MNIST:\n" + "\n".join(errors))


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        zero, dtype_code, ndim = struct.unpack(">HBB", f.read(4))
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(shape)


def load_mnist(split: str = "train", root=None) -> MNIST:
    """Load (and if necessary download) an MNIST split.

    Parameters
    ----------
    split:
        ``"train"`` (60000 samples) or ``"test"`` (10000 samples).
    root:
        Directory for the downloaded files; defaults to ``data/MNIST`` inside
        the repository.
    """
    if split not in _MNIST_FILES:
        raise ValueError("split must be 'train' or 'test'")
    root = Path(root) if root is not None else data_root() / "MNIST"
    img_file, lab_file = (_fetch_mnist_file(n, root) for n in _MNIST_FILES[split])
    images = _read_idx(img_file).astype(np.float64) / 255.0
    labels = _read_idx(lab_file).astype(np.int64)
    return MNIST(images, labels, split)


# ----------------------------------------------------------------------
# CASIA selection
# ----------------------------------------------------------------------
def load_casia(path=None, invert: bool = False) -> list[np.ndarray]:
    """Load the 1000 CASIA characters as a list of ``float64`` images in ``[0, 1]``.

    The characters have different sizes (dark strokes on white background, as
    stored in the JLD2 file).  With ``invert=True`` the images are inverted
    (``1 - image``) so that the strokes are white, which is what the
    experiments use before calling :func:`~nrcdt.test_images.extend_image`.
    """
    if path is None:
        base = data_root() / "CASIA_selection"
        npz = base / "chinese_character.npz"
        jld2 = base / "chinese_character.jld2"
        path = npz if npz.exists() else jld2
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            images = [z[k].astype(np.float64) / 255.0 for k in sorted(z.files)]
    elif path.suffix == ".jld2":
        images = _load_casia_jld2(path)
    else:
        raise ValueError("unknown file type " + str(path))
    if invert:
        images = [1.0 - im for im in images]
    return images


def _load_casia_jld2(path: Path) -> list[np.ndarray]:
    """Read the JLD2 file with h5py (JLD2 is HDF5 with a Julia specific layout)."""
    import h5py

    with h5py.File(path, "r") as f:
        ds = f["chinese_character"]
        images = []
        for ref in ds[()]:
            arr = f[ref][()]
            # Julia matrices are column major; HDF5 stores them transposed.
            arr = np.asarray(arr)
            if arr.dtype.fields is not None:  # Gray{N0f8} stored as compound type
                arr = arr[arr.dtype.names[0]]
            images.append(arr.T.astype(np.float64) / 255.0)
    return images


def convert_casia_jld2_to_npz(jld2_path=None, npz_path=None) -> Path:
    """Convert the JLD2 selection to the NPZ format used by :func:`load_casia`."""
    base = data_root() / "CASIA_selection"
    jld2_path = Path(jld2_path) if jld2_path else base / "chinese_character.jld2"
    npz_path = Path(npz_path) if npz_path else base / "chinese_character.npz"
    images = _load_casia_jld2(jld2_path)
    arrays = {f"c{k + 1:04d}": np.round(im * 255).astype(np.uint8) for k, im in enumerate(images)}
    np.savez_compressed(npz_path, **arrays)
    return npz_path
