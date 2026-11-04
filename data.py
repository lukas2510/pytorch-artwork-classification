"""Data access for the MAMe dataset (256x256 version, layout in the README)."""

import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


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
