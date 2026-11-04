"""Data access for the MAMe dataset (256x256 version, layout in the README)."""

import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
# Committed only after gate G5, when the final models are fixed (invariant 2: the test set decides nothing).
UNLOCK_FILE = Path(__file__).resolve().parent / "TEST_UNLOCKED"


def read_metadata(data_dir=DATA_DIR):
    """Read MAMe_dataset.csv: return the rows (image path, class name, split) and the sorted class names.

    The CSV has "Woven fabric " with a trailing space, so the names are stripped;
    without that the class is silently lost when joined with MAMe_labels.csv.
    """
    data_dir = Path(data_dir)
    with open(data_dir / "MAMe_dataset.csv", newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    rows = [(data_dir / "data_256" / r["Image file"], r["Medium"].strip(), r["Subset"]) for r in records]
    class_names = sorted({name for _, name, _ in rows})
    return rows, class_names


def split_rows(split, data_dir=DATA_DIR, unlock_file=UNLOCK_FILE):
    """Return (image path, class index) for every image of one official split; the test split only after gate G5."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not Path(unlock_file).is_file():
        raise PermissionError("The test split is locked until gate G5 (invariant 2); see the README.")
    rows, class_names = read_metadata(data_dir)
    index = {name: i for i, name in enumerate(class_names)}
    return [(path, index[name]) for path, name, subset in rows if subset == split]
