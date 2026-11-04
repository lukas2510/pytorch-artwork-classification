"""Tests of the invariants of the project; run with `pytest test_basics.py`."""

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch import nn

import data
import models
import train
from data import (
    DATA_DIR, MEAN, STD, UNLOCK_FILE, Images, channel_stats, decode, make_loader, read_metadata, split_rows,
)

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


@needs_data
def test_every_image_has_the_size_it_has_in_the_zip(metadata):
    # An unzip that stops early leaves files that exist but are empty or cut short; it happened on the cluster.
    archive = DATA_DIR / "MAMe_data_256.zip"
    if not archive.is_file():
        pytest.skip("data/MAMe_data_256.zip is not there to compare with")
    with zipfile.ZipFile(archive) as zipped:
        sizes = {DATA_DIR / info.filename: info.file_size for info in zipped.infolist() if not info.is_dir()}
    rows, _ = metadata
    assert [path.name for path, _, _ in rows if path.stat().st_size != sizes[path]] == []


def parse(*flags):
    return train.parse_args(["--run-id", "S1", "--width", "1", "--epochs", "10", *flags])


RANGES = ["--lr-range", "0.01", "0.2", "--wd-range", "1e-5", "1e-3"]


def test_defaults_are_frozen():
    """Frozen at gate G2: a changed default would silently change what the older lines of experiments.sh run."""
    common = {
        "run_id": "S1", "seed": 0, "toy": False, "workers": 8, "data_dir": DATA_DIR, "out_dir": train.ROOT / "results",
        "width": 1.0, "batch_norm": True, "augment": False, "epochs": 10, "lr": 0.1, "weight_decay": 0.0,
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
        ["--model", "standard", "--lr", "nan"],  # the run record could not store it (JSON has no NaN)
        ["--model", "standard", "--lr", "0.1", "--width", "inf"],
        ["--model", "standard", "--trial", "1", "--lr-range", "0.01", "inf", "--wd-range", "1e-5", "1e-3"],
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
    argv = ["--run-id", "S1", "--model", "standard", "--width", "1", "--epochs", "10", "--lr", "0.1"]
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
        "train_seconds", "diverged",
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


# models.py


def test_parameter_counts_match_d001_and_d002():
    """At the precision the decisions state them."""
    standard = models.build_model("standard", 1)
    head_layers = list(standard)[-7:]  # the three linear layers with their ReLU and dropout
    head = sum(models.count_parameters(layer) for layer in head_layers)
    assert round(models.count_parameters(standard) / 1e6, 1) == 11.0
    assert round(head / models.count_parameters(standard), 2) == 0.79
    assert round(models.count_parameters(models.build_model("standard", 1 / 8)), -4) == 170_000
    assert round(models.count_parameters(models.build_model("residual", 1 / 8)), -3) == 45_000
    assert round(models.count_parameters(models.build_model("residual", 1)) / 1e6, 1) == 2.8
    assert round(models.count_parameters(models.build_model("residual", 2)) / 1e6, 1) == 11.2
    assert models.count_parameters(models.build_model("residual", 1, se=True)) == 2_825_533  # reduction 16, floor 4


VARIANTS = [
    ("standard", {}),
    ("standard", {"dropout": 0.5}),
    ("standard", {"batch_norm": False}),
    ("residual", {}),
    ("residual", {"se": True}),
    ("residual", {"shortcuts": False}),
    ("residual", {"batch_norm": False}),
]


@pytest.mark.parametrize(("model", "setting"), VARIANTS)
def test_every_variant_maps_images_to_29_logits(model, setting):
    network = models.build_model(model, 1 / 8, **setting)
    assert network(torch.randn(2, 3, 256, 256)).shape == (2, 29)
    has_batch_norm = any(isinstance(module, nn.BatchNorm2d) for module in network.modules())
    assert has_batch_norm == setting.get("batch_norm", True)
    for module in network.modules():
        if isinstance(module, nn.Conv2d):
            assert (module.bias is None) == has_batch_norm  # a bias only where batch normalization does not follow
    n_se = sum(isinstance(module, models.SqueezeExcitation) for module in network.modules())
    assert n_se == (8 if setting.get("se") else 0)
    dropout = [module.p for module in network.modules() if isinstance(module, nn.Dropout)]
    assert dropout == ([setting.get("dropout", 0.0)] * 2 if model == "standard" else [])  # after both hidden layers


@pytest.mark.parametrize("model, width", [("standard", 1), ("residual", 2)])
def test_widest_networks_train_on_the_cpu(model, width):
    network = models.build_model(model, width)
    logits = network(torch.randn(2, 3, 256, 256))
    logits.sum().backward()
    assert logits.shape == (2, 29)
    assert all(parameter.grad is not None for parameter in network.parameters())


@pytest.mark.parametrize(
    "model, setting",
    [
        ("standard", {"se": False}),
        ("standard", {"shortcuts": True}),
        ("residual", {"dropout": 0.0}),
        ("vgg", {}),
    ],
)
def test_settings_of_the_other_model_are_rejected(model, setting):
    with pytest.raises(ValueError):
        models.build_model(model, 1 / 8, **setting)


def test_no_shortcuts_means_no_projection_and_no_addition():
    def blocks(network):
        return [module for module in network.modules() if isinstance(module, models.BasicBlock)]

    def n_projections(network):
        return sum(isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1) for module in network.modules())

    with_shortcuts = models.build_model("residual", 1 / 8).eval()
    without = models.build_model("residual", 1 / 8, shortcuts=False).eval()
    assert n_projections(with_shortcuts) == 3 and n_projections(without) == 0  # stages 2 to 4 change the shape
    x = torch.randn(2, 4, 128, 128)  # the input of the first stage at k = 1/8
    images = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        identity_block = blocks(with_shortcuts)[0]
        assert torch.equal(identity_block(x), torch.relu(identity_block.branch(x) + x))  # ReLU after the addition
        assert torch.equal(blocks(without)[0](x), torch.relu(blocks(without)[0].branch(x)))
        for network in (with_shortcuts, without):  # the stem and stages 2 to 4 halve 256 px to 16 px
            assert network[:-3](images).shape == (2, 32, 16, 16)  # before global average pooling


def test_he_initialization():
    network = models.build_model("residual", 1)
    last_conv = [module for module in network.modules() if isinstance(module, nn.Conv2d)][-1]
    expected = (2 / (256 * 3 * 3)) ** 0.5  # fan-in of a 3x3 convolution over 256 channels
    assert last_conv.weight.std().item() == pytest.approx(expected, rel=0.02)
    standard = models.build_model("standard", 1)
    first_linear = [module for module in standard.modules() if isinstance(module, nn.Linear)][0]
    assert first_linear.weight.shape == (512, 256 * 8 * 8)  # fan-in 16384, fan-out 512: the mode matters here
    assert first_linear.weight.std().item() == pytest.approx((2 / (256 * 8 * 8)) ** 0.5, rel=0.02)
    for model in ("standard", "residual"):
        for module in models.build_model(model, 1 / 8, batch_norm=False).modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                assert not module.bias.any()


@pytest.mark.parametrize("width", [1, 2])
def test_residual_cnn_without_batch_norm_starts_at_a_sane_loss(width):
    """Zero-initialized branches: every block starts as its shortcut, so the logits do not grow with depth."""
    torch.manual_seed(0)
    network = models.build_model("residual", width, batch_norm=False)
    with torch.no_grad():
        logits = network(torch.randn(4, 3, 256, 256))
    loss = nn.functional.cross_entropy(logits, torch.randint(0, 29, (4,))).item()
    assert loss < 2 * math.log(29)  # about 100 with plain He initialization


def test_only_the_residual_cnn_without_batch_norm_has_zero_branches():
    def n_zero_convs(network):
        return sum(isinstance(module, nn.Conv2d) and not module.weight.any() for module in network.modules())

    assert n_zero_convs(models.build_model("residual", 1 / 8, batch_norm=False)) == 8  # the last conv of each block
    assert n_zero_convs(models.build_model("residual", 1 / 8, batch_norm=False, se=True)) == 8
    assert n_zero_convs(models.build_model("residual", 1 / 8, batch_norm=False, shortcuts=False)) == 0
    assert n_zero_convs(models.build_model("residual", 1 / 8)) == 0
    assert n_zero_convs(models.build_model("standard", 1 / 8, batch_norm=False)) == 0
    network = models.build_model("residual", 1 / 8, batch_norm=False)
    network(torch.randn(2, 3, 256, 256)).sum().backward()
    for block in [module for module in network.modules() if isinstance(module, models.BasicBlock)]:
        convs = [layer for layer in block.branch if isinstance(layer, nn.Conv2d)]
        assert [not conv.weight.any() for conv in convs] == [False, True]  # the last conv, not the first
        assert convs[-1].weight.grad.any()  # a zero first conv would get no gradient through its ReLU, nor the last


def test_defaults_agree_with_train_py():
    for model, settings in train.MODEL_SETTINGS.items():
        assert str(models.build_model(model, 1 / 8, **settings)) == str(models.build_model(model, 1 / 8))


@pytest.mark.parametrize(
    "flags",
    [
        ["--run-id", "S1", "--model", "standard", "--dropout", "0.3"],
        ["--run-id", "R1", "--model", "residual", "--se", "--no-shortcuts", "--no-batch-norm"],
    ],
)
def test_network_is_rebuilt_from_config_json(tmp_path, flags):
    """As evaluate.py does it: config.json, a fresh network and best.pt (a state_dict) give the same outputs."""
    argv = [*flags, "--width", "0.125", "--epochs", "10", "--lr", "0.1", "--out-dir", str(tmp_path)]
    args = train.parse_args(argv)
    config = json.loads((train.start_run(args, argv) / "config.json").read_text())
    keys = ("model", "width", "dropout", "se", "shortcuts", "batch_norm")
    trained = models.build_model(**{key: config[key] for key in keys}).eval()
    torch.save(trained.state_dict(), tmp_path / "best.pt")
    rebuilt = models.build_model(**{key: config[key] for key in keys}).eval()
    rebuilt.load_state_dict(torch.load(tmp_path / "best.pt"))
    images = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        assert torch.equal(trained(images), rebuilt(images))


# train.py loop


def test_warmup_must_be_shorter_than_the_run():
    assert parse("--model", "standard", "--lr", "0.1", "--warmup-epochs", "0").warmup_epochs == 0
    for warmup in ("10", "-1"):  # the helper trains for 10 epochs
        with pytest.raises(SystemExit) as error:
            parse("--model", "standard", "--lr", "0.1", "--warmup-epochs", warmup)
        assert error.value.code == 2


def test_learning_rate_warms_up_linearly_then_decays_by_cosine_to_zero():
    args = parse("--model", "standard", "--lr", "0.1", "--warmup-epochs", "2")  # 10 epochs of 4 iterations
    rates = [train.learning_rate(step, 4, args) for step in range(40)]
    assert rates[:8] == pytest.approx([0.1 * (step + 1) / 8 for step in range(8)])
    assert rates[8] == 0.1 and rates[24] == pytest.approx(0.05)  # the peak, then half of it halfway through the decay
    assert all(rate > later for rate, later in zip(rates[8:], rates[9:]))
    assert rates[-1] == pytest.approx(0.05 * (1 + math.cos(math.pi * 31 / 32)))  # one iteration before 0


def fake_loaders(monkeypatch, train_value=None, n_batches=2):
    """Batches of four random images in place of data.make_loader, so the loop runs without the images."""
    generator = torch.Generator().manual_seed(0)
    batches = [
        (torch.randn(4, 3, 256, 256, generator=generator), torch.randint(29, (4,), generator=generator))
        for _ in range(n_batches)
    ]
    calls = {}

    def make_loader(split, batch_size, **options):
        calls[split] = options
        if split == "train" and train_value is not None:
            return [(torch.full_like(batch, train_value), batch_labels) for batch, batch_labels in batches]
        return batches

    monkeypatch.setattr(data, "make_loader", make_loader, raising=False)
    return batches, calls


def run_main(monkeypatch, tmp_path, *flags):
    argv = ["--run-id", "S0-test", "--model", "standard", "--width", "0.125", "--epochs", "3", "--warmup-epochs", "1"]
    argv += ["--lr", "0.005", "--workers", "0", "--out-dir", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", ["train.py", *argv])
    train.main()
    run_dir = tmp_path / "S0-test"
    with open(run_dir / "history.csv", newline="") as f:
        history = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
    def reject(constant):
        raise ValueError(f"metrics.json holds {constant}, which is not valid JSON")

    return run_dir, history, json.loads((run_dir / "metrics.json").read_text(), parse_constant=reject)


def test_training_writes_a_complete_run_record(monkeypatch, tmp_path):
    batches, calls = fake_loaders(monkeypatch)
    run_dir, history, metrics = run_main(monkeypatch, tmp_path, "--augment")
    assert calls["train"]["augment"] is True and calls["train"]["shuffle"] is True
    assert not calls["val"].get("augment", False)  # validation is never augmented
    files = sorted(path.name for path in run_dir.iterdir())
    assert files == ["best.pt", "config.json", "history.csv", "meta.json", "metrics.json"]  # no .tmp file is left

    args = train.parse_args(json.loads((run_dir / "meta.json").read_text())["argv"])
    assert [row["epoch"] for row in history] == [1, 2, 3]
    # The learning rate of the last of the two iterations of each epoch: the peak after the warmup, then cosine.
    rates = [row["lr"] for row in history]
    assert rates == pytest.approx([train.learning_rate(step, 2, args) for step in (1, 3, 5)])
    assert rates == pytest.approx([0.005, 0.0025 * (1 + math.cos(math.pi / 4)), 0.0025 * (1 - math.cos(math.pi / 4))])

    assert list(metrics) == train.METRICS_KEYS and metrics["diverged"] is False
    best = max(history, key=lambda row: row["val_acc"])  # max keeps the first of equal values, like the loop
    assert metrics["best_epoch"] == best["epoch"] and metrics["best_val_acc"] == best["val_acc"]
    assert metrics["gap_at_best"] == pytest.approx(best["train_acc"] - best["val_acc"])
    assert metrics["last_val_acc"] == history[-1]["val_acc"]

    # best.pt rebuilds the network from config.json and reproduces the validation result of the best epoch.
    config = json.loads((run_dir / "config.json").read_text())
    keys = ("model", "width", "dropout", "se", "shortcuts", "batch_norm")
    model = models.build_model(**{key: config[key] for key in keys})
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    val_loss, val_acc = train.evaluate(model, batches, torch.device("cpu"), amp=False)
    assert (val_loss, val_acc) == pytest.approx((best["val_loss"], best["val_acc"]))


@pytest.mark.parametrize(
    "train_value, n_batches, lr",
    [
        (float("nan"), 2, "0.005"),  # a NaN training loss
        (None, 1, "1e30"),  # a finite training loss, but the only step of the epoch breaks the weights
    ],
)
def test_a_diverged_run_stops_and_is_recorded_as_finished(monkeypatch, tmp_path, train_value, n_batches, lr):
    fake_loaders(monkeypatch, train_value, n_batches)
    run_dir, history, metrics = run_main(monkeypatch, tmp_path, "--lr", lr)
    assert history == [] and metrics["diverged"] is True and metrics["best_epoch"] is None
    assert not (run_dir / "best.pt").exists()


# experiments.sh

SBATCH_STUB = """#!/bin/bash
echo "$@" >> "$SBATCH_CALLS"
[ ! -e "$SBATCH_FAIL" ] || exit 1  # a file named by the test makes the submission fail
echo "Submitted batch job 1"
"""


def run_git(cwd, *args):
    # Fixed settings, so the test does not depend on the global git configuration.
    settings = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *settings, *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def cluster(tmp_path):
    """A checkout like ~/project1 (a clone of a bare origin with experiments.sh and train.sbatch) and a stub sbatch."""
    origin, checkout, stub = tmp_path / "origin.git", tmp_path / "project1", tmp_path / "stub"
    run_git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    run_git(tmp_path, "clone", "-q", str(origin), str(checkout))
    for name in ("experiments.sh", "train.sbatch", ".gitignore"):  # the real .gitignore: results/ is not ignored
        shutil.copy(train.ROOT / name, checkout / name)
    run_git(checkout, "add", ".")
    run_git(checkout, "commit", "-q", "-m", "start")
    run_git(checkout, "push", "-q", "origin", "HEAD:main")
    stub.mkdir()
    (stub / "sbatch").write_text(SBATCH_STUB)
    (stub / "sbatch").chmod(0o755)
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "SBATCH_CALLS": str(tmp_path / "calls.txt"),
           "SBATCH_FAIL": str(tmp_path / "fail")}
    return checkout, env


def submit(cluster, *ids):
    checkout, env = cluster
    return subprocess.run(["./experiments.sh", *ids], cwd=checkout, env=env, capture_output=True, text=True)


def sbatch_calls(cluster):
    calls = Path(cluster[1]["SBATCH_CALLS"])
    return calls.read_text().splitlines() if calls.exists() else []


def commit_table(cluster, old, new, push=True):
    """Change experiments.sh and commit it, as a mistake in the table that was made on purpose."""
    checkout, _ = cluster
    path = checkout / "experiments.sh"
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))
    run_git(checkout, "commit", "-q", "-am", "edit the table")
    if push:
        run_git(checkout, "push", "-q", "origin", "HEAD:main")


def test_experiments_lists_the_runs_and_submits_nothing(cluster):
    result = submit(cluster)
    assert result.returncode == 0
    assert result.stdout.split() == ["S0-toy", "S0-bench", "R0-bench"]
    assert sbatch_calls(cluster) == [] and not (cluster[0] / "results").exists()


def test_experiments_submits_exactly_the_named_runs(cluster):
    checkout, _ = cluster
    (checkout / "results" / "S9").mkdir(parents=True)  # records of other runs do not count as changes
    (checkout / "results" / "S9" / "config.json").touch()
    result = submit(cluster, "R0-bench", "S0-toy")
    assert result.returncode == 0, result.stderr
    residual, toy = sbatch_calls(cluster)  # in the order of the command line
    assert residual.startswith("-q acc_debug -t 00:30:00 -J R0-bench -o results/R0-bench/slurm-%j.out train.sbatch ")
    assert toy.startswith("-q acc_debug -t 00:10:00 -J S0-toy -o results/S0-toy/slurm-%j.out train.sbatch ")
    assert "--run-id S0-toy --model standard --width 0.125 --toy --epochs 2" in toy
    assert "--run-id R0-bench --model residual --width 2 --epochs 3" in residual
    assert len(sbatch_calls(cluster)) == 2  # S0-bench was not named
    assert (checkout / "results" / "S0-toy").is_dir() and not (checkout / "results" / "S0-bench").exists()


def refused(cluster, message, *ids):
    results = cluster[0] / "results"
    before = sorted(results.rglob("*"))
    result = submit(cluster, *(ids or ("S0-toy",)))
    assert result.returncode != 0 and message in result.stderr, result.stderr
    assert sbatch_calls(cluster) == []  # nothing reached sbatch
    assert sorted(results.rglob("*")) == before  # and no run directory was created


def test_experiments_refuses_uncommitted_changes(cluster):
    (cluster[0] / "notes.txt").touch()
    refused(cluster, "uncommitted changes")
    (cluster[0] / "notes.txt").unlink()
    (cluster[0] / "train.sbatch").write_text("changed\n")
    refused(cluster, "uncommitted changes")


def test_experiments_refuses_when_git_cannot_say_whether_there_are_changes(cluster):
    (cluster[0] / ".git" / "index").write_text("not an index")
    refused(cluster, "git status failed")


def test_experiments_refuses_a_commit_that_is_not_on_origin_main(cluster):
    commit_table(cluster, "--lr 0.05", "--lr 0.06", push=False)
    refused(cluster, "HEAD is not on origin/main")


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("R0-bench    acc_debug", "S0-toy      acc_debug", "S0-toy appears twice"),
        ("S0-toy      acc_debug", "S0-Toy      acc_debug", "not a run ID"),
        ("S0-toy      acc_debug", "S0-toy      acc_slow  ", "unknown QoS acc_slow"),
        ("00:10:00", "10 minutes", "not HH:MM:SS"),
        ("--lr 0.05\nS0-bench", "--lr 0.05  # a comment\nS0-bench", "comments go on lines of their own"),
        ("00:10:00", "02:00:01", "longer than acc_debug allows"),
    ],
)
def test_experiments_refuses_a_wrong_table(cluster, old, new, message):
    commit_table(cluster, old, new)
    refused(cluster, message, "S0-bench")  # even a run whose own line is fine


def test_experiments_refuses_unknown_and_repeated_runs_before_submitting_any(cluster):
    refused(cluster, "S1 is not in the table", "S0-bench", "S1")
    refused(cluster, "S0-bench is requested twice", "S0-bench", "R0-bench", "S0-bench")
    assert not (cluster[0] / "results" / "S0-bench").exists()


def test_experiments_refuses_a_run_that_has_a_record_or_waits_in_the_queue(cluster):
    run_dir = cluster[0] / "results" / "S0-toy"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").touch()
    refused(cluster, "already holds a run record", "S0-bench", "S0-toy")
    (run_dir / "config.json").unlink()  # the directory of a submitted job whose train.py has not started
    refused(cluster, "S0-toy exists", "S0-bench", "S0-toy")


def test_experiments_frees_the_directory_when_sbatch_fails_and_accepts_a_retry(cluster):
    Path(cluster[1]["SBATCH_FAIL"]).touch()
    result = submit(cluster, "S0-toy")
    assert result.returncode != 0 and "sbatch failed for S0-toy" in result.stderr
    assert len(sbatch_calls(cluster)) == 1 and not (cluster[0] / "results" / "S0-toy").exists()
    Path(cluster[1]["SBATCH_FAIL"]).unlink()
    assert submit(cluster, "S0-toy").returncode == 0 and (cluster[0] / "results" / "S0-toy").is_dir()
# data.py


@needs_data
def test_toy_set_is_part_of_the_full_set_with_the_same_class_indices(metadata):
    _, class_names = metadata
    toy_rows, toy_names = read_metadata(toy=True)
    assert toy_names == class_names and len(toy_rows) == 3_480
    for split, per_class in (("train", 50), ("val", 20)):
        toy = split_rows(split, toy=True)
        assert set(toy) <= set(split_rows(split))
        assert Counter(label for _, label in toy) == dict.fromkeys(range(29), per_class)


@pytest.mark.skipif(UNLOCK_FILE.exists(), reason="after G5 this would decode the whole test split")
def test_make_loader_refuses_the_test_split():
    for toy in (False, True):
        with pytest.raises(PermissionError, match="invariant 2"):
            make_loader("test", 128, toy=toy)


@needs_data
def test_batches_are_normalized_images_with_their_labels():
    loader = make_loader("val", 32, workers=0, toy=True)
    assert len(loader.dataset) == 580 and len(loader) == 19  # 18 full batches and one of 4
    images, labels = next(iter(loader))
    assert images.shape == (32, 3, 256, 256) and images.dtype == torch.float32 and labels.dtype == torch.int64
    rows = split_rows("val", toy=True)[:32]  # without shuffle, in the order of the CSV
    assert labels.tolist() == [label for _, label in rows]
    torch.testing.assert_close(unnormalize(images), decode([path for path, _ in rows]) / 255)


def unnormalize(images):
    return images * torch.tensor(STD).view(-1, 1, 1) + torch.tensor(MEAN).view(-1, 1, 1)


def augmented(image, draws=200):
    """`draws` augmentations of one uint8 image through the dataset, back on the [0, 1] scale."""
    torch.manual_seed(0)
    dataset = Images(image.unsqueeze(0), [0], augment=True)
    return torch.stack([unnormalize(dataset[0][0]) for draw in range(draws)])


def test_jitter_scales_a_uniform_image_by_08_to_12_and_the_border_is_reflected():
    out = augmented(torch.full((3, 256, 256), 100, dtype=torch.uint8))  # 0.392, far from the mean
    per_draw = out.flatten(1)
    # Uniform after padding and cropping (reflection, not zeros) and jittered before normalizing.
    assert (per_draw.max(1).values - per_draw.min(1).values).max() < 1e-5
    factors = per_draw[:, 0] / (100 / 255)
    assert factors.min() >= 0.8 - 1e-5 and factors.max() <= 1.2 + 1e-5
    assert factors.min() < 0.85 and factors.max() > 1.15  # the whole range is used


def test_jitter_changes_the_contrast_by_08_to_12():
    image = torch.full((3, 256, 256), 50, dtype=torch.uint8)
    image[:, 128:] = 100  # the ratio of the two halves changes with the contrast factor, not with the brightness
    out = augmented(image)
    ratios = out[:, 0, 250, 128] / out[:, 0, 5, 128]
    # Contrast factor c around the mean m of about 75 / 255: the ratio is (m + c * 25) / (m - c * 25) in 255ths.
    assert ratios.min() > 1.6 and ratios.max() < 2.6
    assert ratios.min() < 1.8 and ratios.max() > 2.2


def test_flip_and_crop_move_a_dot():
    image = torch.zeros(3, 256, 256, dtype=torch.uint8)
    image[:, 100, 50] = 255
    out = augmented(image)
    rows, cols = [], []
    for draw in out:
        row, col = divmod(int(draw[0].argmax()), 256)
        rows.append(row)
        cols.append(col)
    flipped = [col > 128 for col in cols]
    assert 0.35 < sum(flipped) / len(flipped) < 0.65  # flipped half of the time
    assert all(84 <= row <= 116 for row in rows) and len(set(rows)) > 20  # crop offsets from 0 to 32
    assert all(34 <= col <= 66 or 189 <= col <= 221 for col in cols) and len(set(cols)) > 30


def fake_split(tmp_path, monkeypatch, size=8):
    """A training split of `size` copies of one random image, without reading image files; image i has class i."""
    rows = "".join(f"{i}.jpg,Class {i},train\n" for i in range(size))
    (tmp_path / "MAMe_dataset.csv").write_text("Image file,Medium,Subset\n" + rows)
    image = torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    monkeypatch.setattr(data, "load_images", lambda paths, workers: image.expand(len(paths), -1, -1, -1).clone())


def epochs(data_dir, seed, augment=True, shuffle=True):
    loader = make_loader("train", 4, augment=augment, shuffle=shuffle, workers=2, seed=seed, data_dir=data_dir)
    return [list(loader) for epoch in range(2)]


def test_every_image_and_every_epoch_gets_its_own_augmentation(tmp_path, monkeypatch):
    fake_split(tmp_path, monkeypatch)
    run = epochs(tmp_path, 0, shuffle=False)
    first_epoch = torch.cat([images for images, _ in run[0]])
    second_epoch = torch.cat([images for images, _ in run[1]])
    assert torch.cat([labels for _, labels in run[0]]).tolist() == list(range(8))  # without shuffle, in CSV order
    assert len({tuple(image.flatten()[:1000].tolist()) for image in first_epoch}) == 8  # all copies differ
    assert not any(torch.equal(a, b) for a, b in zip(first_epoch, second_epoch))
    plain = epochs(tmp_path, 0, augment=False, shuffle=False)[0]
    assert all(torch.equal(images[0], plain[0][0][0]) for images, _ in plain)


def test_order_and_augmentation_depend_only_on_the_seed_and_the_workers(tmp_path, monkeypatch):
    fake_split(tmp_path, monkeypatch)
    run = epochs(tmp_path, 0)
    again = epochs(tmp_path, 0)
    for epoch, epoch_again in zip(run, again):
        for (images, labels), (images_again, labels_again) in zip(epoch, epoch_again):
            assert torch.equal(images, images_again) and torch.equal(labels, labels_again)
    orders = [torch.cat([labels for _, labels in epoch]).tolist() for epoch in run]
    assert sorted(orders[0]) == list(range(8)) and orders[0] != list(range(8))  # shuffled, every image once
    assert orders[1] != orders[0]  # a new order every epoch
    other = epochs(tmp_path, 1)
    assert not torch.equal(run[0][0][0], other[0][0][0])


@needs_data
def test_mean_and_std_are_those_of_the_training_split():
    mean, std = channel_stats([path for path, _ in split_rows("train")], workers=2)
    assert mean == pytest.approx(MEAN, abs=1e-6) and std == pytest.approx(STD, abs=1e-6)
