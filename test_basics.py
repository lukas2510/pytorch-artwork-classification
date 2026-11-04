"""Tests of the invariants of the project; run with `pytest test_basics.py`."""

import csv
from collections import Counter

import pytest

from data import DATA_DIR, read_metadata

needs_data = pytest.mark.skipif(
    not (DATA_DIR / "MAMe_dataset.csv").is_file(), reason="data/ is missing, see the Data section of the README"
)


@pytest.fixture(scope="module")
def metadata():
    return read_metadata()


@needs_data
def test_rows_and_file_names(metadata):
    rows, _ = metadata
    assert len(rows) == 37_407
    assert len({path.name for path, _, _ in rows}) == 37_407


@needs_data
def test_classes_are_stripped_and_in_the_order_of_the_labels_file(metadata):
    _, class_names = metadata
    with open(DATA_DIR / "MAMe_labels.csv", newline="", encoding="utf-8") as f:
        labels = [(int(index), name) for index, name in csv.reader(f)]
    assert len(class_names) == 29
    assert labels == list(enumerate(class_names))


@needs_data
def test_official_split_sizes(metadata):
    rows, class_names = metadata
    assert Counter(split for _, _, split in rows) == {"train": 20_300, "val": 1_450, "test": 15_657}
    per_class = Counter((name, split) for _, name, split in rows)
    for name in class_names:
        assert per_class[(name, "train")] == 700
        assert per_class[(name, "val")] == 50


@needs_data
def test_every_row_has_its_file_and_there_are_no_other_files(metadata):
    rows, _ = metadata
    assert {path for path, _, _ in rows} == set((DATA_DIR / "data_256").iterdir())
