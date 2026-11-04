"""Tests of the invariants of the project; run with `pytest test_basics.py`."""

import csv
import json
import re
import subprocess
from collections import Counter

import pytest

import train
from data import DATA_DIR, UNLOCK_FILE, read_metadata, split_rows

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


def parse(*flags):
    return train.parse_args(["--run-id", "S1", "--width", "1", "--epochs", "1", *flags])


RANGES = ["--lr-range", "0.01", "0.2", "--wd-range", "1e-5", "1e-3"]


def test_defaults_are_frozen():
    """Frozen at gate G2: a changed default would silently change what the older lines of experiments.sh run."""
    common = {
        "run_id": "S1", "seed": 0, "toy": False, "workers": 8, "data_dir": DATA_DIR, "out_dir": train.ROOT / "results",
        "width": 1.0, "batch_norm": True, "augment": False, "epochs": 1, "lr": 0.1, "weight_decay": 0.0,
        "batch_size": 128, "momentum": 0.9, "warmup_epochs": 5, "amp": True, "trial": None, "lr_range": None,
        "wd_range": None,
    }
    standard = {**common, "model": "standard", "dropout": 0.0, "se": None, "shortcuts": None}
    residual = {**common, "model": "residual", "dropout": None, "se": False, "shortcuts": True}
    assert vars(parse("--model", "standard", "--lr", "0.1")) == standard
    assert vars(parse("--model", "residual", "--lr", "0.1")) == residual


@pytest.mark.parametrize(
    "flags",
    [
        ["--model", "standard", "--lr", "0.1", "--wid", "2"],  # an abbreviation is not taken as --width
        ["--model", "standard", "--lr", "0.1", "--width", "abc"],
        ["--model", "standard", "--lr", "0.1", "--run-id", "../S1"],
        ["--model", "standard", "--lr", "0.1", "--se"],
        ["--model", "standard", "--lr", "0.1", "--no-shortcuts"],
        ["--model", "residual", "--lr", "0.1", "--dropout", "0.5"],
        ["--model", "standard"],
        ["--model", "standard", "--lr", "0.1", *RANGES],
        ["--model", "standard", "--trial", "1"],
        ["--model", "standard", "--trial", "1", "--lr", "0.1", *RANGES],
        ["--model", "standard", "--trial", "1", "--weight-decay", "1e-4", *RANGES],
    ],
)
def test_invalid_command_lines_are_rejected(flags):
    with pytest.raises(SystemExit) as error:
        parse(*flags)
    assert error.value.code == 2


def test_trial_draws_are_repeatable_and_inside_the_ranges():
    draws = set()
    for trial in range(1, 9):
        standard = parse("--model", "standard", "--trial", str(trial), *RANGES)
        residual = parse("--model", "residual", "--trial", str(trial), *RANGES)
        assert (standard.lr, standard.weight_decay) == (residual.lr, residual.weight_decay)
        assert 0.01 <= standard.lr <= 0.2 and 1e-5 <= standard.weight_decay <= 1e-3
        draws.add((standard.lr, standard.weight_decay))
    assert len(draws) == 8


def test_run_id_matches_seed_and_trial():
    assert parse("--model", "standard", "--lr", "0.1", "--run-id", "S5-s1", "--seed", "1").seed == 1
    assert parse("--model", "standard", *RANGES, "--trial", "4", "--run-id", "S3-t4").trial == 4
    mismatches = [
        ["--lr", "0.1", "--run-id", "S5-s1"],  # without the check, this run would record seed 0
        ["--lr", "0.1", "--run-id", "S6-noaug-s2", "--seed", "1"],
        [*RANGES, "--trial", "3", "--run-id", "S3-t4"],
    ]
    for flags in mismatches:
        with pytest.raises(SystemExit) as error:
            parse("--model", "standard", *flags)
        assert error.value.code == 2


def test_run_record(tmp_path):
    argv = ["--run-id", "S1", "--model", "standard", "--width", "1", "--epochs", "1", "--lr", "0.1"]
    argv += ["--out-dir", str(tmp_path)]
    args = train.parse_args(argv)
    run_dir = train.start_run(args, argv)
    config = json.loads((run_dir / "config.json").read_text())
    # Paths inside the repository are stored relative to it, paths outside it as they are.
    assert config == {**json.loads(json.dumps(vars(args), default=str)), "data_dir": "data"}
    assert train.portable(train.ROOT / "results") == "results"
    meta = json.loads((run_dir / "meta.json").read_text())
    assert set(meta) == {
        "commit", "dirty", "argv", "python", "torch", "torchvision", "cuda", "cudnn", "gpu", "host", "slurm_job_id",
        "start_time",
    }
    assert re.fullmatch("[0-9a-f]{40}", meta["commit"]) and isinstance(meta["dirty"], bool)
    assert meta["argv"] == argv
    with pytest.raises(SystemExit):  # an existing record is never overwritten
        train.start_run(args, argv)

    row = dict(epoch=1, lr=0.1, train_loss=3.2, train_acc=0.1, val_loss=3.3, val_acc=0.09, seconds=61.5)
    train.save_history(run_dir, [row])
    assert (run_dir / "history.csv").read_text().splitlines() == [
        "epoch,lr,train_loss,train_acc,val_loss,val_acc,seconds",
        "1,0.1,3.2,0.1,3.3,0.09,61.5",
    ]
    keys = [
        "best_epoch", "best_val_acc", "best_val_loss", "train_acc_at_best", "gap_at_best", "last_val_acc", "n_params",
        "train_seconds",
    ]
    with pytest.raises(ValueError):
        train.finish_run(run_dir, {"best_epoch": 1})
    train.finish_run(run_dir, dict.fromkeys(keys, 0))
    assert json.loads((run_dir / "metrics.json").read_text()) == dict.fromkeys(keys, 0)
    files = sorted(path.name for path in run_dir.iterdir())
    assert files == ["config.json", "history.csv", "meta.json", "metrics.json"]  # no .tmp file is left


def test_git_info(tmp_path):
    with pytest.raises(RuntimeError, match="git checkout"):  # never a record without its commit
        train.git_info(tmp_path)

    def git(*args):
        # Fixed settings, so the test does not depend on the global git configuration.
        settings = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *settings, *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / "a.py").touch()
    git("add", "a.py")
    git("commit", "-q", "-m", "a")
    assert train.git_info(tmp_path)["dirty"] is False
    (tmp_path / "results" / "S1").mkdir(parents=True)
    (tmp_path / "results" / "S1" / "config.json").touch()
    assert train.git_info(tmp_path)["dirty"] is False  # run records do not make the code dirty
    (tmp_path / "b.py").touch()
    assert train.git_info(tmp_path)["dirty"] is True
    with pytest.raises(RuntimeError, match="top directory"):
        train.git_info(tmp_path / "results")


def test_test_split_is_locked(tmp_path):
    csv_text = "Image file,Medium,Subset\na.jpg,Oil on canvas,train\nb.jpg,Woven fabric ,test\n"
    (tmp_path / "MAMe_dataset.csv").write_text(csv_text)
    unlock = tmp_path / "TEST_UNLOCKED"
    with pytest.raises(PermissionError, match="invariant 2"):
        split_rows("test", data_dir=tmp_path, unlock_file=unlock)
    assert split_rows("train", data_dir=tmp_path, unlock_file=unlock) == [(tmp_path / "data_256" / "a.jpg", 0)]
    unlock.touch()
    assert split_rows("test", data_dir=tmp_path, unlock_file=unlock) == [(tmp_path / "data_256" / "b.jpg", 1)]
    with pytest.raises(ValueError):
        split_rows("validation", data_dir=tmp_path, unlock_file=unlock)


def test_repository_is_locked_before_g5():
    assert not UNLOCK_FILE.exists()  # WP-61 deletes this test in the PR that adds TEST_UNLOCKED
