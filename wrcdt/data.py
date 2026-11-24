"""The two data sets of the paper and how to obtain them.

* **LinMNIST** (the protocol of Beckmann, Beinert, Bresch, arXiv:2506.08761, Table 6): the first 500 MNIST
  training images of each digit 1, ..., 9, 0, thresholded at 0.666, up-scaled by 2 and embedded into 128 x 128
  (``nrcdt.test_images.generate_ml_classes``), each transformed by one random affine map: scaling of x and y in
  (0.75, 1), rotation in (-180, 180) degrees, circular shift in (-20, 20) px (``RandomAffineTransformation``),
  with ``nrcdt.seed(42)``.
* **Chinese characters** (arXiv:2506.08761, Table 5): the first 1000 classes of P. Bliem's handwritten Chinese
  character (Hanzi) data set (Kaggle, 2020; the CASIA Offline database as PNG), one image per class, as selected
  by Beckmann, Beinert and Bresch and distributed with their code (https://github.com/DrBeckmann/NR-CDT,
  data/CASIA_selection/chinese_character.jld2), inverted (white strokes on black) and embedded into 128 x 128
  (the templates); queries are random affine copies: scaling of x and y in
  (0.5, 1), rotation in (-180, 180), shearing of x and y in (-25, 25) degrees, shift in (-20, 20) px, generated
  template by template with ``nrcdt.seed(42)``.

Files (under ``data/`` of the repository, or ``$WRCDT_DATA``):
  MNIST/train-images-idx3-ubyte.gz, MNIST/train-labels-idx1-ubyte.gz      ``python -m wrcdt.data download-mnist``
  CASIA_selection/chinese_character.jld2 (as in the NR-CDT repository)    ``python -m wrcdt.data download-casia``
     or CASIA_selection/chinese_character.npz (the same images, NumPy)    ``python -m wrcdt.data install-casia FILE``
All are checked against the SHA-256 checksums below (``python -m wrcdt.data check``).  ``python -m wrcdt.data
download`` gets both data sets.  Reading the .jld2 file needs h5py.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np

from . import nrcdt
from .nrcdt.data_transformations import RandomAffineTransformation
from .nrcdt.datasets import load_casia, load_mnist
from .nrcdt.test_images import extend_image, generate_ml_classes

__all__ = ["data_dir", "LINMNIST_AFFINE", "CHINESE_AFFINE", "DIGITS", "linmnist_sources", "linmnist",
           "chinese_templates", "chinese_stream", "check", "download_mnist", "install_casia"]

LINMNIST_AFFINE = dict(scale_x=(0.75, 1.0), scale_y=(0.75, 1.0), rotate=(-180.0, 180.0), shift_x=(-20, 20),
                       shift_y=(-20, 20))
CHINESE_AFFINE = dict(scale_x=(0.5, 1.0), scale_y=(0.5, 1.0), rotate=(-180.0, 180.0), shear_x=(-25.0, 25.0),
                      shear_y=(-25.0, 25.0), shift_x=(-20, 20), shift_y=(-20, 20))
DIGITS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 0)

MNIST_MIRRORS = ("https://ossci-datasets.s3.amazonaws.com/mnist/",
                 "https://storage.googleapis.com/cvdf-datasets/mnist/")
CASIA_URL = "https://github.com/DrBeckmann/NR-CDT/raw/main/data/CASIA_selection/chinese_character.jld2"
MNIST_FILES = {
    "MNIST/train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "MNIST/train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}
CASIA_FILES = {   # either file: the same 1000 images (the .npz is a 1:1 conversion of the .jld2)
    "CASIA_selection/chinese_character.npz": "3a9080e00e003bd3c4065aef983d8e6381657901b3308d3b869be429c7295465",
    "CASIA_selection/chinese_character.jld2": "0af6a050509ceee42f5468158c9f45ff9afd11a15103027d3f4da7c641a02ed7",
}
FILES = {**MNIST_FILES, **CASIA_FILES}


def data_dir() -> Path:
    """``$WRCDT_DATA`` if set, else the folder ``data`` next to the package (the repository's ``data/``)."""
    return Path(os.environ.get("WRCDT_DATA", Path(__file__).resolve().parents[1] / "data"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _require(rel: str) -> Path:
    path = data_dir() / rel
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run  python -m wrcdt.data download-mnist")
    return path


def casia_file() -> Path:
    """The CASIA selection: chinese_character.npz if present, else chinese_character.jld2."""
    for rel in CASIA_FILES:
        if (data_dir() / rel).exists():
            return data_dir() / rel
    raise FileNotFoundError(f"no CASIA selection in {data_dir() / 'CASIA_selection'}; run  "
                            "python -m wrcdt.data download-casia")


# ----------------------------------------------------------------------------------------------- data sets
def linmnist_sources(class_size: int = 500, digits=DIGITS):
    """Untransformed LinMNIST images (the first ``class_size`` MNIST training samples of every digit) and labels."""
    for rel in MNIST_FILES:
        _require(rel)
    images, labels = generate_ml_classes(load_mnist("train", root=data_dir() / "MNIST"), list(digits), class_size,
                                         0.666)
    return images, np.asarray(labels)


def linmnist(class_size: int = 500, seed: int = 42, digits=DIGITS):
    """The LinMNIST data set: ``(images, labels)``, class by class (500 images of digit 1, then 2, ...)."""
    clean, labels = linmnist_sources(class_size, digits)
    A = RandomAffineTransformation(**LINMNIST_AFFINE)
    nrcdt.seed(seed)
    return [A(im) for im in clean], labels


def chinese_templates(num_classes: int = 1000):
    """The 1000 CASIA characters, inverted and embedded into 128 x 128."""
    return [extend_image(c, 128) for c in load_casia(casia_file(), invert=True)[:num_classes]]


def chinese_stream(templates, class_size: int, seed: int = 42, chunk: int = 1000):
    """Yield ``(images, labels)`` chunks of the queries in protocol order: ``class_size`` random affine copies of
    template 1, then of template 2, ...  Labels are 1-based template numbers."""
    A = RandomAffineTransformation(**CHINESE_AFFINE)
    nrcdt.seed(seed)
    images, labels = [], []
    for c, t in enumerate(templates):
        for _ in range(class_size):
            images.append(A(t).astype(np.float32))
            labels.append(c + 1)
            if len(images) == chunk:
                yield images, np.asarray(labels)
                images, labels = [], []
    if images:
        yield images, np.asarray(labels)


# ----------------------------------------------------------------------------------------------- files
def check(verbose: bool = True) -> bool:
    """Check presence and SHA-256 checksum of the data files (MNIST: both files; CASIA: at least one of the two)."""
    status = {}
    for rel, digest in FILES.items():
        path = data_dir() / rel
        status[rel] = "missing" if not path.exists() else ("ok" if _sha256(path) == digest else "WRONG CHECKSUM")
    ok = all(status[r] == "ok" for r in MNIST_FILES)
    ok = ok and any(status[r] == "ok" for r in CASIA_FILES) and "WRONG CHECKSUM" not in status.values()
    if verbose:
        for rel, s in status.items():
            if rel in CASIA_FILES and s == "missing" and any(status[r] == "ok" for r in CASIA_FILES):
                s = "not needed"
            print(f"{s:15s} {data_dir() / rel}")
    return ok


def _download(url: str, path: Path, digest: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        if _sha256(tmp) != digest:
            raise ValueError("checksum mismatch")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def download_mnist() -> None:
    """Download the two MNIST training files (images and labels) and verify their checksums."""
    for rel, digest in MNIST_FILES.items():
        path = data_dir() / rel
        if path.exists() and _sha256(path) == digest:
            print(f"ok              {path}")
            continue
        errors = []
        for mirror in MNIST_MIRRORS:
            try:
                _download(mirror + path.name, path, digest)
                print(f"downloaded      {path}  ({mirror})")
                break
            except Exception as exc:  # network dependent
                errors.append(f"{mirror}{path.name}: {exc}")
        else:
            raise RuntimeError("could not download MNIST:\n" + "\n".join(errors))


def download_casia() -> None:
    """Download the CASIA selection (chinese_character.jld2) from the NR-CDT repository and verify its checksum."""
    rel = "CASIA_selection/chinese_character.jld2"
    path = data_dir() / rel
    if path.exists() and _sha256(path) == CASIA_FILES[rel]:
        print(f"ok              {path}")
        return
    _download(CASIA_URL, path, CASIA_FILES[rel])
    print(f"downloaded      {path}  ({CASIA_URL})")


def install_casia(source) -> None:
    """Copy a local CASIA selection (chinese_character.npz or .jld2) into the data folder after checking it."""
    source = Path(source)
    digest = _sha256(source)
    rel = next((r for r, d in CASIA_FILES.items() if d == digest), None)
    if rel is None:
        raise ValueError(f"{source}: checksum differs from the CASIA selection used in the paper")
    target = data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"installed       {target}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m wrcdt.data", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download MNIST and the CASIA selection")
    sub.add_parser("download-mnist", help="download the MNIST training files")
    sub.add_parser("download-casia", help="download the CASIA selection from the NR-CDT repository")
    c = sub.add_parser("install-casia", help="copy a local chinese_character.npz or .jld2 into the data folder")
    c.add_argument("file")
    sub.add_parser("check", help="check presence and checksums of all data files")
    a = p.parse_args(argv)
    if a.cmd == "check":
        return 0 if check() else 1
    if a.cmd in ("download", "download-mnist"):
        download_mnist()
    if a.cmd in ("download", "download-casia"):
        download_casia()
    if a.cmd == "install-casia":
        install_casia(a.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
