"""The two data sets of the paper and how to obtain them.

* **LinMNIST** (the protocol of Beckmann, Beinert, Bresch, arXiv:2506.08761, Table 6): the first 500 MNIST
  training images of each digit 1, ..., 9, 0, thresholded at 0.666, up-scaled by 2 and embedded into 128 x 128
  (``nrcdt.test_images.generate_ml_classes``), each transformed by one random affine map: scaling of x and y in
  (0.75, 1), rotation in (-180, 180) degrees, circular shift in (-20, 20) px (``RandomAffineTransformation``),
  with ``nrcdt.seed(42)``.
* **Chinese characters** (arXiv:2506.08761, Table 5): 1000 handwritten CASIA characters, inverted (white strokes
  on black) and embedded into 128 x 128 (the templates); queries are random affine copies: scaling of x and y in
  (0.5, 1), rotation in (-180, 180), shearing of x and y in (-25, 25) degrees, shift in (-20, 20) px, generated
  template by template with ``nrcdt.seed(42)``.

Files (under ``data/`` of the repository, or ``$WRCDT_DATA``):
  MNIST/train-images-idx3-ubyte.gz, MNIST/train-labels-idx1-ubyte.gz      ``python -m wrcdt.data download-mnist``
  CASIA_selection/chinese_character.npz                                    ``python -m wrcdt.data install-casia FILE``
Both are checked against the SHA-256 checksums below (``python -m wrcdt.data check``).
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
FILES = {
    "MNIST/train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "MNIST/train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "CASIA_selection/chinese_character.npz": "3a9080e00e003bd3c4065aef983d8e6381657901b3308d3b869be429c7295465",
}
CASIA_FILE = "CASIA_selection/chinese_character.npz"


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
        hint = ("python -m wrcdt.data download-mnist" if rel.startswith("MNIST")
                else "python -m wrcdt.data install-casia /path/to/chinese_character.npz  (see README, Data)")
        raise FileNotFoundError(f"{path} not found; run  {hint}")
    return path


# ----------------------------------------------------------------------------------------------- data sets
def linmnist_sources(class_size: int = 500, digits=DIGITS):
    """Untransformed LinMNIST images (the first ``class_size`` MNIST training samples of every digit) and labels."""
    for rel in FILES:
        if rel.startswith("MNIST"):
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
    path = _require(CASIA_FILE)
    return [extend_image(c, 128) for c in load_casia(path, invert=True)[:num_classes]]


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
    """Check presence and SHA-256 checksum of every data file."""
    ok = True
    for rel, digest in FILES.items():
        path = data_dir() / rel
        if not path.exists():
            status, ok = "missing", False
        elif _sha256(path) != digest:
            status, ok = "WRONG CHECKSUM", False
        else:
            status = "ok"
        if verbose:
            print(f"{status:15s} {path}")
    return ok


def download_mnist() -> None:
    """Download the two MNIST training files (images and labels) and verify their checksums."""
    for rel, digest in FILES.items():
        if not rel.startswith("MNIST"):
            continue
        path = data_dir() / rel
        if path.exists() and _sha256(path) == digest:
            print(f"ok              {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for mirror in MNIST_MIRRORS:
            tmp = path.with_suffix(path.suffix + ".part")
            try:
                with urllib.request.urlopen(mirror + path.name, timeout=60) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                if _sha256(tmp) != digest:
                    raise ValueError("checksum mismatch")
                tmp.replace(path)
                print(f"downloaded      {path}  ({mirror})")
                break
            except Exception as exc:  # network dependent
                errors.append(f"{mirror}{path.name}: {exc}")
                tmp.unlink(missing_ok=True)
        else:
            raise RuntimeError("could not download MNIST:\n" + "\n".join(errors))


def install_casia(source) -> None:
    """Copy the CASIA selection (``chinese_character.npz``) into the data folder after checking its checksum."""
    source = Path(source)
    if _sha256(source) != FILES[CASIA_FILE]:
        raise ValueError(f"{source}: checksum differs from the CASIA selection used in the paper")
    target = data_dir() / CASIA_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"installed       {target}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m wrcdt.data", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download-mnist", help="download the MNIST training files")
    c = sub.add_parser("install-casia", help="copy a local chinese_character.npz into the data folder")
    c.add_argument("file")
    sub.add_parser("check", help="check presence and checksums of all data files")
    a = p.parse_args(argv)
    if a.cmd == "download-mnist":
        download_mnist()
    elif a.cmd == "install-casia":
        install_casia(a.file)
    else:
        return 0 if check() else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
