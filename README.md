# DL Practical Work 1: Deep CNNs on MAMe

Deep Learning course (DL), UPC, Fall 2026-27.
A study of deep convolutional neural networks of different complexity for classifying museum artworks into 29 mediums (MAMe dataset, 256x256 version): a standard architecture of our own design and a non-standard architecture, both trained from scratch, each taken from underfitting through overfitting to a refined model.

## Where to start

| | |
|---|---|
| The assignment | [docs/course/project-statement.md](docs/course/project-statement.md) (original PDF in [docs/course/sources/](docs/course/sources/)) |
| Requirements with IDs | [docs/course/requirements.md](docs/course/requirements.md) |
| Dataset | [docs/dataset-card.md](docs/dataset-card.md) |
| Plan and progress | [docs/roadmap.md](docs/roadmap.md) |
| Decisions | [docs/decisions.md](docs/decisions.md) |
| Instructions for AI agents | [AGENTS.md](AGENTS.md) |

## Data

The images are not in the repository (licence CC BY-NC-ND 4.0); `data/` is git-ignored.
Download the 256x256 version from BSC, no account needed, check the files and unzip them into `data/`.
Keep the two zip files: the copy to the cluster ships the zip, not 37,407 files.

```sh
mkdir -p data && cd data
curl -LO https://storage.hpai.bsc.es/mame-dataset/MAMe_data_256.zip
curl -LO https://storage.hpai.bsc.es/mame-dataset/MAMe_metadata.zip
sha256sum -c <<'DONE'
ea85a66ab59e39e01c6d5b2c4a3aca107d25b61230fa2b344bf1980bf13cd82b  MAMe_data_256.zip
076fbd7ae6b2d264b32465e56afb31413933748904a71e7caabab6075e20462a  MAMe_metadata.zip
DONE
unzip -q MAMe_data_256.zip && unzip -q MAMe_metadata.zip
cd ..
pytest test_basics.py
```

Result:

```text
data/data_256/<Image file>      37,407 images
data/MAMe_dataset.csv           one row per image, with the official split
data/MAMe_labels.csv            the 29 class names in index order
data/MAMe_toy_dataset.csv       3,480 images for smoke tests
data/MAMe_data_256.zip, data/MAMe_metadata.zip
```

`test_basics.py` checks the counts of the [dataset card](docs/dataset-card.md) (it skips when `data/` is missing).
Alternative source: the Kaggle dataset `ferranpares/mame-dataset` (account needed), which has a different layout and no `MAMe_labels.csv`; the code expects the layout above.
