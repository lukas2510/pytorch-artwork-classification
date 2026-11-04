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

## Installation

Python 3.12 with the packages of `requirements.txt`, which match the `deepLearning` environment on MareNostrum 5: PyTorch 2.9.0, torchvision 0.24.0, and pytest for `test_basics.py` (the cluster environment has no pytest; see [docs/course/lab-and-cluster.md](docs/course/lab-and-cluster.md)).

On a machine without a GPU, install the CPU build of PyTorch first, then the rest:

```sh
uv venv --python 3.12 && . .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0 torchvision==0.24.0
uv pip install -r requirements.txt
```

Without `uv`: `python3.12 -m venv .venv`, then the same two commands with `pip`.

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
`data.py` decodes each split into memory when its loader is made: 4.0 GB for the training split, 0.3 GB for the validation split, 0.4 GB for the toy training and validation splits together.
Alternative source: the Kaggle dataset `ferranpares/mame-dataset` (account needed), which has a different layout and no `MAMe_labels.csv`; the code expects the layout above.

## Training

`train.py` trains one run with the recipe of [D-005](docs/decisions.md#d-005---training-recipe): cross-entropy, SGD with Nesterov momentum and weight decay on all parameters, a linear warmup over `--warmup-epochs` to the peak `--lr` and a cosine decay to 0 at the end of the last epoch, both per iteration, and bfloat16 mixed precision on CUDA (`--amp` has no effect on the CPU).
It runs on the GPU when there is one, otherwise on the CPU.
A two-epoch smoke test on the toy set, on a laptop:

```sh
python train.py --run-id S0-toy --model standard --width 0.125 --epochs 2 --warmup-epochs 1 --lr 0.05 --toy --workers 2
```

Each epoch prints one line and adds one row to `history.csv`; its `lr` is the learning rate of the epoch's last iteration.
The training loss and accuracy are measured during the training pass itself, with augmentation and dropout; the validation pass has neither.
`best.pt` holds the weights of the epoch with the highest validation accuracy, the earlier one on a tie ([D-007](docs/decisions.md#d-007---metrics)), and the `best_*`, `train_acc_at_best` and `gap_at_best` (training minus validation accuracy) keys of `metrics.json` describe that epoch.
A run whose training or validation loss becomes infinite or NaN stops at the end of that epoch and writes `metrics.json` with `"diverged": true`; that epoch is not in `history.csv` and never becomes the best one.

## Run records

`python train.py --run-id <ID> ...` writes the record of the run to `results/<ID>/` by itself:

```text
config.json      every argument after parsing, including the drawn learning rate and weight decay of a search trial;
                 paths inside the repository are stored relative to it
meta.json        git commit, whether the code had uncommitted changes, command line, versions of Python,
                 PyTorch, torchvision, CUDA and cuDNN, GPU, host, SLURM job ID, start time
history.csv      one row per epoch: epoch, lr, train_loss, train_acc, val_loss, val_acc, seconds
metrics.json     written last, so it exists only for a finished run, including a diverged one ("diverged": true)
slurm-<job>.out  output of the cluster job (written by SLURM), one line per epoch
best.pt          weights of the best validation epoch, not committed
```

Uncommitted changes means that `git status --porcelain -- . ':!results'` prints anything; the run records themselves do not count.
`train.py` stops if it cannot read the commit, so every record points to the code that produced it.
Every file is written to `<name>.tmp` and then renamed, so a stopped run never leaves a half-written file.
A record is never overwritten: a run ID that already has a `config.json` is refused, and a repeated run gets a new ID such as `S2-v2`.
Accuracies are fractions and losses are means over the samples.
A repeated seed reproduces a run statistically, not bit for bit, because some GPU operations are nondeterministic.
Runs on the cluster start only from a commit on `origin/main` with no uncommitted changes; `experiments.sh` checks both before it submits a job (see Cluster).

## Cluster

Every run of the study is one line of `experiments.sh` (ID, queue, time limit, arguments of `train.py`), which submits it as one SLURM job through `train.sbatch` (account `nct_397`, one GPU, 20 CPUs).
Details of MareNostrum 5 are in [docs/course/lab-and-cluster.md](docs/course/lab-and-cluster.md).

Code up, from a fresh clone of GitHub's `main` made at its top level, not from your working checkout (it would upload ignored files such as `.claude/`, `__pycache__/` and virtual environments, and a local `main` may lag behind) and not from a worktree (its `.git` is a file).
The `.git` of the clone travels along, so the cluster can check the commit offline; `data/` and `results/` stay where they are:

```sh
tmp=$(mktemp -d) && git clone https://github.com/lukas2510/DL_project1.git "$tmp/project1" && cd "$tmp/project1" \
  && rsync -a --delete --exclude /data --exclude /results --exclude /.venv ./ mn5:project1/ \
  && cd - && rm -rf "$tmp"
```

Do not sync code while jobs are queued: a queued job runs whatever `train.py` is in `~/project1` when it starts.

Submit, on the login node (`ssh mn5`, then `cd ~/project1`):

```sh
./experiments.sh                 # list the run IDs, submit nothing
./experiments.sh S0-toy R0-bench # submit exactly these runs
```

Before anything reaches `sbatch`, the script refuses uncommitted changes, a commit that is not on `origin/main`, a run ID that appears twice, is unknown or already has a record (`results/<ID>/`), and a time limit above the queue's maximum.
The log of a job is `results/<ID>/slurm-<job>.out`; watch jobs with `squeue`, cancel with `scancel`.

Records down, on the laptop (never `--delete`; the checkpoints stay on the cluster):

```sh
rsync -a --exclude '*.pt' --exclude '*.tmp' mn5:project1/results/ results/
```

## Run names

A run ID is `<model><step>[-variant][-s<seed>|-t<trial>]`, for example `S1`, `S3-t4`, `S5-s1` or `S6-noaug-s0`.

| Part | Meaning |
|---|---|
| model | `S` standard CNN, `R` residual CNN, `T` transfer learning |
| step | 0 preliminary runs (`S0-lr0.05`), 1 underfitting, 2 overfitting, 3 hyperparameter search, 4 capacity check, 5 final model, 6 ablations |
| variant | what differs from the step's configuration, for example `noaug` (no augmentation) or `v2` (a repeated run) |
| `-s<seed>`, `-t<trial>` | the seed of a repeated run, or the trial of the random search |

`train.py` refuses a run ID whose seed or trial differs from `--seed` or `--trial`.

## Test-split lock

The test split decides nothing: architectures, hyperparameters, epochs and model selection use only the training and validation splits.
`data.split_rows("test")` raises a `PermissionError` until the file `TEST_UNLOCKED` exists in the repository.
That file is committed once, after the final models are fixed, so the date of its commit records when the test split was opened.
Until then, `test_basics.py` checks that it does not exist.
