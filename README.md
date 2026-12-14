# Artwork Classification with Deep CNNs Trained from Scratch

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![SLURM on H100](https://img.shields.io/badge/HPC-SLURM%20%C2%B7%20NVIDIA%20H100-76B900?logo=nvidia&logoColor=white)
![Tests: 131](https://img.shields.io/badge/tests-131%20pytest-0A9EDC?logo=pytest&logoColor=white)

A computer vision project in PyTorch that classifies photographs of museum artworks into 29 materials and techniques: oil on canvas, bronze, porcelain, woodcut, woven fabric and 24 more.
Two convolutional neural networks, a VGG-style CNN and a ResNet-style CNN with squeeze-and-excitation, were designed and trained **from scratch, without any pretrained weights**, on the 37,407 images of the [MAMe dataset](https://arxiv.org/abs/2007.13693).

**The headline result:** the residual network reaches **85.4% mean per-class accuracy** on the held-out test set.
That is on par with the best ImageNet-pretrained model published for this dataset and resolution (EfficientNet-B3, 85.1%), with no pretraining at all.

📄 **[Technical report (PDF, 9 pages)](report/report.pdf)**, the full study with every decision justified.

![Learning curves of the residual CNN from underfitting through overfitting to the final model](assets/residual-steps.png)

*From underfitting to the final model: a tiny network that cannot fit the data (blue), a large one that memorizes it (red, 100% training accuracy at 81% validation), then regularization, a hyperparameter search and the final model over three seeds (yellow).*

## What this project shows

- **Architecture design.**
  Both networks are original designs, not library models.
  Their widths are coupled, so at matched size (11 million parameters each) a difference in accuracy comes from the architecture, not from size.
- **A systematic deep learning methodology.**
  Each model goes from underfitting to overfitting, then is refined with data augmentation, dropout and weight decay, a random search over learning rate and weight decay, a capacity check and ablations.
  Every choice is made on the validation split over three random seeds.
- **Statistics instead of single numbers.**
  Results are reported as mean ± standard deviation over seeds, and the two final models are compared with Welch's t-test (p = 0.002).
  With 1,450 validation images, a difference below about 1.3 points is treated as noise, and the report says so where it matters.
- **High-performance computing.**
  92 training runs, about 39 GPU-hours on NVIDIA H100 GPUs of the MareNostrum 5 supercomputer, submitted as SLURM jobs.
  Training uses bfloat16 mixed precision, SGD with Nesterov momentum, and a warmup plus cosine learning-rate schedule.
  The images are decoded once into shared memory instead of every epoch, and the loader workers share that memory instead of copying it.
- **An evaluation that cannot leak.**
  Code locks the test split until the final models were frozen under a git tag.
  The test split was then evaluated exactly once per model, and the code refuses a second evaluation.
- **Reproducibility by construction.**
  Every run writes its full configuration, git commit, package versions and learning curves.
  No number in the report is typed by hand: all tables, figures and numbers are generated from the 92 run records, and `python figures.py report` rebuilds them on a laptop without a GPU.
- **Software engineering.**
  131 pytest tests cover the data pipeline, the models, training, the cluster scripts and the report build.
  The git history of more than 170 commits shows how the project grew.

## Results

Test split (15,657 images, evaluated once), mean ± standard deviation over three seeds:

| Model | Parameters | Pretraining | Mean per-class accuracy | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|---:|
| **Residual CNN with squeeze-and-excitation (ours)** | 11.3 M | none | **85.4 ± 0.1%** | 84.9 ± 0.0% | 83.5 ± 0.1% |
| VGG-style CNN (ours) | 2.8 M | none | 83.1 ± 0.3% | 82.4 ± 0.4% | 81.2 ± 0.2% |
| EfficientNet-B3 (MAMe paper) | | ImageNet | 85.1% | | |
| ResNet-50 (MAMe paper) | | ImageNet | 84.3% | | |
| ResNet-18 (MAMe paper) | | ImageNet | 83.3% | | |
| VGG-16 (MAMe paper) | | ImageNet | 81.2% | | |

The baselines are the published 256x256 results of Parés et al. (2020), Table 4.
Each final model uses the test-time variant chosen on validation: mirror averaging for the VGG-style CNN, plain predictions for the residual CNN.

**What matters, from the ablations** (residual CNN, validation, three seeds each):
removing data augmentation costs 3.8 points and removing weight decay 2.7.
Without batch normalization the network loses 7 points, and one of the three seeds diverged.
Squeeze-and-excitation and dropout add nothing measurable, an honest negative result that the report keeps.

**Where the models fail:** both confuse the same pairs of materials, above all oil on canvas with polychromed wood, and silk and metal thread with woven fabric.

![Confusion matrix of the residual CNN on the test split](assets/confusion-residual.png)

## Architecture

![The two networks side by side and the residual block with squeeze-and-excitation](assets/architecture.png)

The figure is drawn from the networks that [`models.py`](models.py) builds, so it cannot drift from the code.

## Repository structure

```text
data.py            dataset, official split, augmentation, test-split lock
models.py          VGG-style CNN and residual CNN with squeeze-and-excitation
train.py           training loop; writes the run record
evaluate.py        validation and test metrics, mirror averaging
figures.py         learning curves, tables, confusion matrices, Welch's t-test, and every number of the report
experiments.sh     every training run of the study, one line each, submitted as a SLURM job
train.sbatch       SLURM job script for MareNostrum 5
test_basics.py     the tests
results/           the record of every run: configuration, git commit, learning curves, metrics
report/            LaTeX sources of the technical report and the PDF
```

## Quick start

```sh
uv venv --python 3.12 && . .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0 torchvision==0.24.0
uv pip install -r requirements.txt
python figures.py report    # every figure, table and number of the report, from the run records
pytest test_basics.py       # the tests; those that need the images skip without them
```

The images are not in the repository, because their licence (CC BY-NC-ND 4.0) forbids redistribution.
[REPRODUCING.md](REPRODUCING.md) explains how to download them, train every run on a SLURM cluster, evaluate the final models and rebuild the report.

## About

Built by Lukas Häußler together with Moritz Schüler ([moritzschueler](https://github.com/moritzschueler)), in the Deep Learning course of the Master in Artificial Intelligence at UPC Barcelona, fall 2026.
AI coding assistants (Claude Code, Gemini) helped with code and text; the report's declaration says where.

Dataset: Parés et al., *A Closer Look at Art Mediums: The MAMe Image Classification Dataset*, arXiv:2007.13693, 2020.
