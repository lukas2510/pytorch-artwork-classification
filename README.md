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

The images are not in the repository (licence CC BY-NC-ND 4.0).
Download the 256x256 version into `data/` from either source:

- Kaggle: https://www.kaggle.com/datasets/ferranpares/mame-dataset (account needed); unzip so that the images are in `data/data/` and the CSV is `data/MAMe_dataset.csv`.
- BSC, no account: `https://storage.hpai.bsc.es/mame-dataset/MAMe_data_256.zip` (images, folder `data_256/`) and `https://storage.hpai.bsc.es/mame-dataset/MAMe_metadata.zip` (CSV files).

```sh
mkdir -p data && cd data
curl -LO https://storage.hpai.bsc.es/mame-dataset/MAMe_data_256.zip
curl -LO https://storage.hpai.bsc.es/mame-dataset/MAMe_metadata.zip
unzip -q MAMe_data_256.zip && unzip -q MAMe_metadata.zip
```

The final folder layout is fixed together with the code (Phase 1 in the [roadmap](docs/roadmap.md)).
