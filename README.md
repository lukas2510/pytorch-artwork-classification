# DL Practical Work 1: Deep CNNs on MAMe

Deep Learning course (DL), UPC, Fall 2026-27.
A study of deep convolutional neural networks of different complexity for classifying museum artworks into 29 mediums (MAMe dataset, 256x256 version): a standard architecture of our own design and a non-standard architecture, both trained from scratch, each taken from underfitting through overfitting to a refined model.

The report is `report/report.pdf`.

```text
README.md          installation, data, how every number of the report is produced
requirements.txt   the Python packages
data.py            dataset, official split, augmentation
models.py          standard CNN and residual CNN
train.py           training loop; writes the run record
evaluate.py        validation, mirror averaging, the single test evaluation behind the lock
figures.py         architecture diagram, learning curves, tables, confusion matrix, Welch t-test, and every number of the report
experiments.sh     every training run of the report, one line each with its ID
train.sbatch       SLURM script for MareNostrum 5
results/           the run records behind every table, figure and number (without the weights)
TEST_UNLOCKED      opens the test split, which data.py refuses without it (see Test-split lock)
report/            the LaTeX sources of the report and report.pdf
test_basics.py     the tests
```

## Reproducing the report

No number in the report is typed by hand: every one comes from the run records in `results/` through `figures.py`, and the architecture figure is drawn from the networks of `models.py`.
From the records, on a laptop and without the images, the installation below and two commands rebuild every table, figure and number and the PDF (see Report):

```sh
python figures.py report
latexmk -pdf -cd report/report.tex
```

From scratch, the records come from the runs themselves: the data (see Data), every training run of `experiments.sh` on one GPU of MareNostrum 5 (see Cluster), the single test evaluation of the final models (see Evaluation and figures), and then the two commands above.

## Installation

Python 3.12 with the packages of `requirements.txt`, which match the `deepLearning` environment on MareNostrum 5: PyTorch 2.9.0, torchvision 0.24.0, and pytest for `test_basics.py` (the cluster environment has no pytest).
`figures.py` also needs matplotlib and scipy; it runs on the laptop, so the cluster environment needs neither.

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

`test_basics.py` checks these files: the 37,407 images, the official split of 20,300 training, 1,450 validation and 15,657 test images, and the 29 classes (it skips those tests when `data/` is missing).
`data.py` decodes each split into memory when its loader is made: 4.0 GB for the training split, 0.3 GB for the validation split, 0.4 GB for the toy training and validation splits together.
The images go to shared memory (`/dev/shm`), which the loader workers map instead of copying, so `/dev/shm` must have room for them (7.7 GB on a 15 GB laptop, 252 GB on an ACC node).
Alternative source: the Kaggle dataset `ferranpares/mame-dataset` (account needed), which has a different layout and no `MAMe_labels.csv`; the code expects the layout above.

## Training

`train.py` trains one run with the recipe of the report: cross-entropy, SGD with Nesterov momentum and weight decay on all parameters, a linear warmup over `--warmup-epochs` to the peak `--lr` and a cosine decay to 0 at the end of the last epoch, both per iteration, and bfloat16 mixed precision on CUDA (`--amp` has no effect on the CPU).
It runs on the GPU when there is one, otherwise on the CPU.
A two-epoch smoke test on the toy set, on a laptop; it writes its record to a temporary folder, not to `results/`, where the committed record `S0-toy` would make `train.py` refuse the run ID:

```sh
python train.py --run-id S0-toy --model standard --width 0.125 --epochs 2 --warmup-epochs 1 --lr 0.05 --toy --workers 2 \
  --out-dir "$(mktemp -d)"
```

Each epoch prints one line and adds one row to `history.csv`; its `lr` is the learning rate of the epoch's last iteration.
The training loss and accuracy are measured during the training pass itself, with augmentation and dropout; the validation pass has neither.
`best.pt` holds the weights of the epoch with the highest validation accuracy, the earlier one on a tie, and the `best_*`, `train_acc_at_best` and `gap_at_best` (training minus validation accuracy) keys of `metrics.json` describe that epoch.
A run whose training or validation loss becomes infinite or NaN stops at the end of that epoch and writes `metrics.json` with `"diverged": true`; that epoch is not in `history.csv` and never becomes the best one.

## Run records

`python train.py --run-id <ID> ...` writes the record of the run to `results/<ID>/` by itself:

```text
config.json      every argument after parsing, including the drawn learning rate and weight decay of a search trial;
                 paths inside the repository are stored relative to it
meta.json        git commit, whether the code had uncommitted changes (dirty), command line, versions of Python,
                 PyTorch, torchvision, CUDA and cuDNN, GPU, host, SLURM job ID, start time
history.csv      one row per epoch: epoch, lr, train_loss, train_acc, val_loss, val_acc, seconds
metrics.json     written last, so it exists only for a finished run, including a diverged one ("diverged": true)
slurm-<job>.out  output of the cluster job (written by SLURM), one line per epoch
best.pt          weights of the best validation epoch, not committed
eval_val.json    validation metrics of best.pt, written by train.py at the end of the run (evaluate.py)
eval_test.json, test_predictions.csv   the single test evaluation of a final model, after the models were fixed
```

Uncommitted changes means that `git status --porcelain -- . ':!results'` prints anything; the run records themselves do not count.
A copy without `.git`, such as this delivery, made with `git archive`, records the commit it was exported from, which `git archive` wrote into `train.py` (`EXPORTED_COMMIT`), and `dirty` is `null`, because whether its files were changed since is unknown.
`train.py` stops if it can read the commit from neither, so every record points to the code that produced it.
Every file is written to `<name>.tmp` and then renamed, so a stopped run never leaves a half-written file.
A record is never overwritten: a run ID that already has a `config.json` is refused, and a repeated run gets a new ID such as `S2-v2`.
Accuracies are fractions and losses are means over the samples.
A repeated seed reproduces a run statistically, not bit for bit, because some GPU operations are nondeterministic.
Runs on the cluster start only from a commit on `origin/main` with no uncommitted changes; `experiments.sh` checks both before it submits a job (see Cluster).

## Cluster

Every run of the study is one line of `experiments.sh` (ID, queue, time limit, arguments of `train.py`), which submits it as one SLURM job through `train.sbatch` (account `nct_397`, one GPU, 20 CPUs).

The study's runs were submitted from a clone of the group's repository, because `experiments.sh` checks its commit with git.
The delivered copy has no `.git`, so `experiments.sh` refuses to submit from it; there, each line is one job, submitted from the folder on the login node, with an empty `results/` or a new run ID, as a record is never overwritten:

```sh
mkdir -p results/<ID> && sbatch -q <queue> -t <time limit> -J <ID> -o 'results/<ID>/slurm-%j.out' train.sbatch --run-id <ID> <arguments>
```

Code up from the delivered copy, from its top folder on the laptop; the data is downloaded on the cluster as in Data, and `results/` stays behind, so that the new runs write fresh records there:

```sh
rsync -a --exclude /data --exclude /results --exclude /.venv --exclude /figures ./ mn5:project1/
```

The two ways below, code up from a clone and the test-evaluation job in Evaluation and figures, are how the study ran: they need the group's repository, its `.git` and its tag `g5-freeze`, which the delivered copy does not have.

Code up from the repository, from a fresh clone of GitHub's `main` made at its top level, not from your working checkout (it would upload ignored files such as `.claude/`, `__pycache__/` and virtual environments, and a local `main` may lag behind) and not from a worktree (its `.git` is a file).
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
It also holds our jobs on `acc_training` at 8 at a time: it counts the ones that wait or run, and refuses the whole call if the new ones would not fit.
The log of a job is `results/<ID>/slurm-<job>.out`; watch jobs with `squeue`, cancel with `scancel`.

Records down, on the laptop (never `--delete`; the checkpoints stay on the cluster):

```sh
rsync -a --exclude '*.pt' --exclude '*.tmp' mn5:project1/results/ results/
```

## Run names

A run ID is `<model><step>[-variant][-s<seed>|-t<trial>]`, for example `S1`, `S3-t4`, `S5-w0.5-s1` or `S6-noaug-s1`.

| Part | Meaning |
|---|---|
| model | `S` standard CNN, `R` residual CNN, `T` transfer learning |
| step | 0 preliminary runs (`S0-lr0.05`), 1 underfitting, 2 overfitting, 3 hyperparameter search, 4 capacity check, 5 final candidates and the final model, 6 ablations, 7 batch-size check of the final models after the test evaluation, on validation only |
| variant | what differs from the step's configuration, for example `w0.5` (the width), `noaug` (no augmentation), `b64` (the batch size) or `v2` (a repeated run) |
| `-s<seed>`, `-t<trial>` | the seed of a repeated run, or the trial of the random search |

`train.py` refuses a run ID whose seed or trial differs from `--seed` or `--trial`.

## Test-split lock

The test split decides nothing: architectures, hyperparameters, epochs and model selection use only the training and validation splits.
`data.split_rows("test")` raises a `PermissionError` unless the file `TEST_UNLOCKED` exists in the repository.
That file was committed once, after the final models were fixed (the tag `g5-freeze`, the commit that froze them before the test evaluation; the file calls that point gate G5), so in the repository the date of its commit records when the test split was opened (`git log --diff-filter=A -- TEST_UNLOCKED`).
`test_basics.py` checks the lock against a missing file of its own, so the check still runs after the opening.

## Evaluation and figures

Every training run evaluates itself: after the last epoch, `train.py` loads `best.pt` and writes `eval_val.json` (a run that diverged in its first epoch has no checkpoint and gets none).
`python evaluate.py --run-id <ID>` does the same from the record alone, rebuilding the network from `config.json`.
`eval_<split>.json` holds the metrics of the report twice: under `plain`, and under `mirror` for the softmax probabilities of each image and its mirror image averaged, so the choice of mirror averaging for each final model reads from one file.
Each has the overall `accuracy`, the `mean_class_accuracy` (the mean of the per-class recalls, the metric of the MAMe paper), the `macro_f1`, the mean cross-entropy `loss`, the `recall` of every class, and the 29 x 29 `confusion` counts, one row per true class and one column per predicted class in the order of `class_names`.
The evaluation runs in the precision of the validation pass of training, so `plain.accuracy` of `eval_val.json` matches the `best_val_acc` of `metrics.json` up to GPU nondeterminism: the two passes are not bit-identical on the GPU (on one run the loss differed in the fifth digit, 3.10978 against 3.10961, while the accuracy was the same).

After the final models were fixed, `python evaluate.py --run-id <ID> --split test` evaluates a final model on the test split once.
It writes `eval_test.json` and `test_predictions.csv` (one row per test image: file name, true class, predicted class without and with mirror averaging).
It refuses while the test split is locked, and it refuses a run that already has its test evaluation: it creates `eval_test.json` exclusively before it starts, so of two jobs started at once only one evaluates, and an evaluation that fails with an exception removes it again.
A job killed by a signal (`scancel`, a time limit) cannot clean up and leaves `eval_test.json` empty: a rerun is refused with the message that an evaluation is running or was killed, and `figures.py` names the file it cannot read.
Delete the empty `eval_test.json` and any `test_predictions.csv` only when no job is running.

The 12 test evaluations of the report ran as one job on `acc_debug`, submitted on the login node from `~/project1`, a clone of the group's repository synced as above from main after the commit that added `TEST_UNLOCKED`.
sbatch reads the job script from the here-document; the log records the commit.
The job refuses code of `data.py`, `evaluate.py` and `models.py` that differs in any line, comments included, from the tag `g5-freeze`, the commit that froze the final models before the test evaluation, and a node without a GPU, skips a run that already has its test evaluation, so it can be submitted again after a partial run, and stops at the first failure:

```sh
sbatch -A nct_397 -q acc_debug -t 00:30:00 --gres=gpu:1 -c 20 -J test-eval -o 'results/test-eval-%j.out' <<'EOF'
#!/bin/bash
module load miniforge
source activate deepLearning
export PYTHONUNBUFFERED=1
git log -1 --format='commit %H %cI' && git status --short --untracked-files=no
git diff --quiet g5-freeze -- data.py evaluate.py models.py || exit 1  # the code of the final models
python -c 'import torch; assert torch.cuda.is_available()' || exit 1  # never fall back to the CPU
for run in S5-w1-s1 S5-w1-s2 S5-w1-s3 S5-w0.5-s1 S5-w0.5-s2 S5-w0.5-s3 \
           R5-k2-s1 R5-k2-s2 R5-k2-s3 R5-k1-s1 R5-k1-s2 R5-k1-s3; do
  [ -s "results/$run/eval_test.json" ] && continue  # evaluated by an earlier job
  python evaluate.py --run-id "$run" --split test || exit 1  # stop at the first failure
done
EOF
```

The job ran from commit 5f56207, which its log records, and there `data.py`, `evaluate.py`, `models.py`, `train.py` and `train.sbatch` are those of the tag: `git diff --stat g5-freeze 5f56207 -- data.py evaluate.py models.py train.py train.sbatch` prints nothing.
Since then the five files changed in comments, docstrings, the text of one error message of `data.py` and the commit that a copy made by `git archive` records (`EXPORTED_COMMIT` and `git_info` in `train.py`), and in nothing that training or evaluation computes; `test_the_frozen_code_computes_what_it_computed_at_the_tag` compares the code with the tag's, with comments, docstrings and error messages left out.
So the guard refuses main, and the job is the record of what ran, not a command to repeat: each of its 12 runs has its test evaluation, which `evaluate.py` never repeats.

`figures.py` makes the figures and tables of the report from the run records alone (no images, no GPU) and writes them to `figures/`, which is not committed: `python figures.py report` regenerates all of it.
The architecture diagram is the exception: it is drawn from the networks that `models.py` builds, so it cannot drift from the code.
`--out-dir` and `--figures-dir` change the two directories and go before the command:

```sh
python figures.py report                                                  # everything the report uses
python figures.py index                                                   # one row per run record
python figures.py --figures-dir /tmp/f report                             # the options before the command
python figures.py curves finals "Standard CNN=S5-w0.5-s*" "Residual CNN=R5-k2-s*"  # learning curves
python figures.py ablation standard-ablations "Final=S5-w0.5-s*" "No augmentation=S6-noaug-s*"
python figures.py trials search-trials "Standard=S3-t*" "Residual=R3-t*"  # both searches, by trial
python figures.py results test-results "S5-w0.5=S5-w0.5-s*" "R5-k2=R5-k2-s*" --split test
python figures.py confusion confusion-standard "S5-w0.5-s*" --split test --variant mirror
python figures.py welch welch-finals "S5-w0.5, mirror=S5-w0.5-s*" "R5-k2, plain=R5-k2-s*" \
    --metric test.mirror.mean_class_accuracy --metric test.plain.mean_class_accuracy
python figures.py baselines baselines "S5-w0.5=S5-w0.5-s*" "R5-k2=R5-k2-s*" --variant mirror --variant plain
python figures.py timing timing "Standard CNN=S5-w0.5-s*" "Residual CNN=R5-k2-s*"   # time per epoch and per run
python figures.py architecture architecture                               # both networks, from models.py
```

`report` also draws the learning curves of the steps whose figures the report shows or quotes; the other steps the report names are drawn by these commands:

```sh
python figures.py curves s0-learning-rate "lr 0.003=S0-lr0.003" "lr 0.01=S0-lr0.01" "lr 0.03=S0-lr0.03" "lr 0.1=S0-lr0.1"
python figures.py curves r0-learning-rate "lr 0.003=R0-lr0.003" "lr 0.01=R0-lr0.01" "lr 0.03=R0-lr0.03" "lr 0.1=R0-lr0.1"
python figures.py curves standard-w1-32 "S1-w0.03125, w = 1/32=S1-w0.03125" "S2, w = 1=S2"
python figures.py curves standard-meth1-aug "S1-aug, w = 1/8, augmented=S1-aug" "S2, w = 1=S2"
python figures.py curves standard-meth1-dropout "dropout 0.5=S1-w0.03125-drop0.5" \
    "aug + dropout 0.5=S1-w0.03125-aug-drop0.5" "S2, w = 1=S2"
python figures.py curves residual-meth1-aug "R1-aug, k = 1/8, augmented=R1-aug" "R2, k = 2=R2"
python figures.py curves standard-search "S3-t8, chosen trial=S3-t8" "S2, no regularization=S2"
python figures.py curves standard-capacity "S4, w = 0.5=S4" "S3-t8, w = 1=S3-t8"
python figures.py curves standard-trials "t1=S3-t1" "t2=S3-t2" "t3=S3-t3" "t4=S3-t4" "t5=S3-t5" "t6=S3-t6" \
    "t7=S3-t7" "t8=S3-t8"
python figures.py curves residual-trials "t1=R3-t1" "t2=R3-t2" "t3=R3-t3" "t4=R3-t4" "t5=R3-t5" "t6=R3-t6" \
    "t7=R3-t7" "t8=R3-t8"
python figures.py curves standard-ablations-curves "S5-w0.5, final=S5-w0.5-s*" "No augmentation=S6-noaug-s*" \
    "No dropout=S6-nodrop-s*" "No weight decay=S6-nowd-s*" "No batch normalization=S6-nobn-s*" --wide
```

`baselines` lists the seven ImageNet-pretrained baselines of the MAMe paper at 256x256 as published (`PAPER_BASELINES` in `figures.py`, from Table 4 of Parés et al., arXiv:2007.13693), then the mean per-class test accuracy of each group in the variant that `--variant` gives it, once per group.
`timing` writes, as values only, the median time per epoch over all epochs of each group's runs (`history.csv`; the median, so that the cuDNN autotuning of the first epoch does not count) and the mean training time per run (`train_seconds`).
`architecture` draws the two networks side by side, one row per feature-map size, and the basic block of the residual CNN, from the networks that `models.py` builds at w = k = 1, where each channel count is its base width; it stops if the rows of the two networks no longer share their feature-map sizes.

`report` runs every command of the list `REPORT` in `figures.py`, written there as on the command line, and writes `figures/values.tex`; it holds only what the report uses (a figure, a table or values in the text), and the chapters add or remove entries there.
`values.tex` holds every cell of every table the run wrote as `\setval{<table>/<row>/<column>}{<text>}`, row and column as slugs of their labels (`\val{welch-finals/s5-w0.5-mirror/p}`), so that the report types no number by hand; a small number such as a weight decay is `4.2e-3` in the Markdown and `$4.2\times10^{-3}$` in TeX; the rows of a top-10 table are named by their rank, and the difference of the means of a Welch test, first group minus second, is `<name>/difference`.
Each figure of learning curves adds, per group, `<figure>/<group>/<quantity>` over the group's runs that trained: `params`, `lr` and `weight-decay` (when its runs share them), `best-val-acc`, `best-epoch`, `lowest-val-loss-epoch` and `last-train-acc`, `last-val-acc`, `last-train-loss`, `last-val-loss` of the last epoch, numbers as mean ± SD, epochs as a range (`\val{residual-memorizes/r2-k-2/lowest-val-loss-epoch}`).
`index` prints one Markdown row per run record, finished or not.
Its `collapsed` column is `True` when the training loss of the last finished epoch is at least 0.95 · ln 29 = 3.20, within 5% of the loss of a uniform guess over the 29 classes: such a run ends at chance level, and no selection may choose it, even when its best validation accuracy happens to be the highest.
It is empty for a run without a finished epoch.
Early in training the column can read `True` for a run that is still learning (most runs fall below 3.20 within their first three epochs, `S1-w0.03125-aug-drop0.5` only at epoch 12), so it is read on finished runs.
A group is `LABEL=PATTERN[,PATTERN...]`, where a pattern is a run ID or a glob; a pattern without a finished run stops the script; a label may contain "=", only the last "=" splits the label from the patterns.
Learning curves show loss and accuracy per epoch, training dashed and validation solid; a group of seeds is drawn as the mean with a band of one standard deviation (n - 1 in the denominator) on each side.
A run that diverged is drawn on its own, with a cross at its last finished epoch and "diverged" in its legend entry; a run without a finished epoch is refused.
Ablation tables give the best validation accuracy and the train-validation gap at the best epoch as mean ± standard deviation over the seeds, and the difference of the mean validation accuracy to the first row (the final configuration in an ablation, the larger network in a size rule), to two decimals, as the selection rules of the report state their margins.
`results` gives the accuracy, the mean per-class accuracy and the macro-F1 of `eval_<split>.json` as mean ± standard deviation over the seeds, one row per group and variant (plain and mirror).
`confusion` sums the confusion counts of its runs (one run, or the three seeds of a model) and orders the classes by the class groups of the report (`CLASS_GROUPS`), with a line between two groups.
It divides each row by the images of its class, because the test split is unbalanced, and its colours follow the square root of that fraction, so confusions of a few percent stay visible.
It also writes `<name>-top`, the 10 largest off-diagonal counts with their share of the true class (ties in the order of `class_names`, true class first), `<name>-groups`, per group the mean recall of its classes and the share of its misclassified images predicted as another class of the same group, and `<name>-recall`, the recall of every class with its group.
`welch` runs Welch's t-test (`scipy.stats.ttest_ind` with `equal_var=False`, two-sided) between two groups and gives t, the degrees of freedom and p; `--metric` names one metric for both groups or, given twice, one per group, such as a final in its mirror variant against the other in plain.
It refuses groups of fewer than two runs, groups that share runs, two different quantities, and groups without any variance.
Figures are vector PDFs with 8 pt text, one column (252 pt) or, for the confusion matrices and `curves --wide`, the full text width (516 pt) of the IEEEtran a4paper page, so they are included at their own size.
Tables are written as Markdown and as a bare booktabs `tabular`; at `\footnotesize` the confusion, test and Welch tables fit one column, the ablation tables the full width (`table*`).

## Report

The report is LaTeX in `report/` (IEEEtran, two columns, A4): `report.tex` with the preamble, one file per chapter in `report/sections/`, and the bibliography in `report/references.bib`.
It needs a TeX distribution with `latexmk`, `pdflatex`, BibTeX and the IEEEtran class (in TeX Live).
Build it from the repository root:

```bash
python figures.py report                # the figures, tables and numbers of the report, from the run records
latexmk -pdf -cd report/report.tex      # writes report/report.pdf
```

No number in the text is typed by hand: the text writes `\val{<key>}`, and `figures/values.tex` (written by `figures.py report`) defines every key; an unknown key stops the build with "unknown value".
Figures are included at their natural size, so their 8 pt text stays 8 pt in the PDF.
`pytest test_basics.py` builds the report in a temporary folder and fails if the build fails, a citation or reference is undefined, a label is multiply defined, a box is overfull, BibTeX warns about the bibliography, or the PDF has more than the 9 pages the assignment allows.
It runs `figures.py report` into that folder first, so it reads the run records and never a stale `figures/`, and skips only when `latexmk` is missing.
