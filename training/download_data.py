"""Download MNIST from Kaggle into data/ and check that it is complete."""
import shutil
import sys
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET = "hojjatk/mnist-dataset"
FILES = {
    "train_images": "train-images.idx3-ubyte",
    "train_labels": "train-labels.idx1-ubyte",
    "test_images": "t10k-images.idx3-ubyte",
    "test_labels": "t10k-labels.idx1-ubyte",
}


def read_idx(path: Path) -> np.ndarray:
    """Read an IDX file: 2 zero bytes, type, number of dims, dims, then data."""
    raw = path.read_bytes()
    if raw[:3] != b"\x00\x00\x08":
        raise ValueError(f"{path.name} is not an unsigned-byte IDX file")
    ndim = raw[3]
    shape = tuple(np.frombuffer(raw, dtype=">u4", count=ndim, offset=4).astype(int))
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(shape).copy()


def load_mnist() -> dict[str, np.ndarray]:
    return {key: read_idx(DATA_DIR / name) for key, name in FILES.items()}


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not all((DATA_DIR / name).is_file() for name in FILES.values()):
        import kagglehub

        source = Path(kagglehub.dataset_download(DATASET))
        for name in FILES.values():
            # The archive holds some files twice, once inside a same-named folder.
            match = next((p for p in source.rglob(name) if p.is_file()), None)
            if match is None:
                sys.exit(f"{name} is missing from the Kaggle download")
            shutil.copyfile(match, DATA_DIR / name)

    data = load_mnist()
    assert data["train_images"].shape == (60000, 28, 28)
    assert data["test_images"].shape == (10000, 28, 28)
    assert data["train_labels"].shape == (60000,)
    assert data["test_labels"].shape == (10000,)
    for split in ("train", "test"):
        labels = data[f"{split}_labels"]
        assert set(np.unique(labels)) == set(range(10))
        print(f"{split}: {len(labels)} images, per digit {np.bincount(labels).tolist()}")


if __name__ == "__main__":
    main()
