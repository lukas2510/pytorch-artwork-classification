"""Tests of the invariants of the project; run with `pytest test_basics.py`."""

import argparse
import ast
import csv
import functools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch import nn

import data
import evaluate
import models
import train
from data import (
    DATA_DIR, MEAN, STD, Images, channel_stats, decode, make_loader, read_metadata, split_rows,
)

CLASS_NAMES = [f"class {i:02d}" for i in range(29)]  # stand-ins for the class names of data/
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
    """The defaults are frozen: a changed default would silently change what the older lines of experiments.sh run."""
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
        ["--model", "standard", "--lr", "0.1", "--width", "0"],  # refused before start_run burns the run ID
        ["--model", "residual", "--lr", "0.1", "--width", "-1"],
        ["--model", "standard", "--trial", "1", "--lr-range", "0.01", "inf", "--wd-range", "1e-5", "1e-3"],
    ],
)
def test_invalid_command_lines_are_rejected(flags):
    with pytest.raises(SystemExit) as error:
        parse(*flags)
    assert error.value.code == 2


def experiments_table():
    """The lines of the run table in experiments.sh, split into words, without blank lines and comments."""
    table = re.search(r"^RUNS='\n(.*?)^'", (train.ROOT / "experiments.sh").read_text(), re.DOTALL | re.MULTILINE)[1]
    return [line.split() for line in table.splitlines() if line.strip() and not line.startswith("#")]


def test_every_line_of_the_experiments_table_parses(tmp_path):
    """A broken line fails here, not on the cluster after the job has waited in the queue (experiments.sh adds --run-id)."""
    lines = experiments_table()
    assert lines  # the table was found
    for run_id, _queue, _limit, *flags in lines:
        assert train.parse_args(["--run-id", run_id, *flags]).run_id == run_id


def test_batch_size_check_differs_from_its_final_only_in_batch_size_and_scaled_learning_rate():
    """S7 and R7 rerun the finals at other batch sizes; anything else that differed would confound the check."""
    finals = {"S": "S5-w0.5", "R": "R5-k2"}
    lines = [line for line in experiments_table() if line[0][1] == "7"]
    assert sorted(line[0] for line in lines) == sorted(
        f"{model}7-b{batch}-s{seed}" for model in "SR" for batch in (64, 256) for seed in (1, 2, 3))
    varied = ("run_id", "batch_size", "lr")
    for run_id, _queue, _limit, *flags in lines:
        args = vars(train.parse_args(["--run-id", run_id, *flags]))
        config = {key: train.portable(value) for key, value in args.items()}  # as config.json records it
        final = json.loads((train.ROOT / "results" / f"{finals[run_id[0]]}-s{config['seed']}" / "config.json").read_text())
        assert config["lr"] == final["lr"] * config["batch_size"] / final["batch_size"]  # the linear scaling rule
        assert {key: config[key] for key in config if key not in varied} == {key: final[key] for key in final if key not in varied}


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
    assert re.fullmatch("[0-9a-f]{40}", meta["commit"])
    assert {key: meta[key] for key in ("commit", "dirty")} == train.git_info()  # dirty is None in a git archive copy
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


def test_git_info(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "EXPORTED_COMMIT", "$Format:%H$")  # as in a checkout, also when run in the delivery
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
    # In a checkout, git decides even when the line is filled in.
    monkeypatch.setattr(train, "EXPORTED_COMMIT", "a" * 40)
    assert train.git_info(tmp_path)["commit"] != "a" * 40


def test_git_info_of_a_copy_made_by_git_archive(tmp_path, monkeypatch):
    """The delivery is made with git archive and has no .git; it records the commit git archive wrote into train.py."""
    if train.EXPORTED_COMMIT.startswith("$"):  # a checkout: .gitattributes must ask git archive to fill in the line
        attribute = subprocess.run(["git", "check-attr", "export-subst", "--", "train.py"], cwd=train.ROOT,
                                   capture_output=True, text=True, check=True).stdout
        assert attribute == "train.py: export-subst: set\n"
    else:  # the delivery: git archive has filled it in
        assert re.fullmatch("[0-9a-f]{40}", train.EXPORTED_COMMIT)
    monkeypatch.setattr(train, "EXPORTED_COMMIT", "a" * 40)
    assert train.git_info(tmp_path) == {"commit": "a" * 40, "dirty": None}  # whether it was changed is unknown


def test_test_split_is_locked(tmp_path):
    csv_text = "Image file,Medium,Subset\na.jpg,Oil on canvas,train\nb.jpg,Woven fabric ,test\n"
    (tmp_path / "MAMe_dataset.csv").write_text(csv_text)
    unlock = tmp_path / "TEST_UNLOCKED"
    with pytest.raises(PermissionError, match="locked until the final models are fixed"):
        split_rows("test", data_dir=tmp_path, unlock_file=unlock)
    assert split_rows("train", data_dir=tmp_path, unlock_file=unlock) == [(tmp_path / "data_256" / "a.jpg", 0)]
    unlock.touch()
    assert split_rows("test", data_dir=tmp_path, unlock_file=unlock) == [(tmp_path / "data_256" / "b.jpg", 1)]
    with pytest.raises(ValueError):
        split_rows("validation", data_dir=tmp_path, unlock_file=unlock)


def code_by_name(source):
    """The syntax tree of each top-level statement of a module, by name, without docstrings and error messages.

    Comments never reach the syntax tree, so what is left is what the code computes."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            node.exc.args = []  # the text of an error message

    def name(node):  # a function or class by its name, an assignment by its target, an import by its code
        if hasattr(node, "name"):
            return node.name
        return ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node)
    return {name(node): node for node in tree.body}


def test_the_frozen_code_computes_what_it_computed_at_the_tag():
    """The final models were fixed, and evaluated on the test split, with the code of the tag g5-freeze.

    Since then the four modules changed only in comments, docstrings, error messages and the commit that a copy made
    by git archive records (EXPORTED_COMMIT and a leading if in git_info), and train.sbatch only in comments."""
    if not train.EXPORTED_COMMIT.startswith("$"):
        pytest.skip("a copy made by git archive has no .git and no tag to compare with")
    tag = subprocess.run(["git", "rev-parse", "-q", "--verify", "g5-freeze"], cwd=train.ROOT, capture_output=True)
    if tag.returncode:
        pytest.skip("the tag g5-freeze is not in this clone, as in a shallow one: nothing to compare with")

    def at_tag_and_now(name):  # the code of one file at the tag and in the working tree
        at_tag = subprocess.run(["git", "show", f"g5-freeze:{name}"], cwd=train.ROOT,
                                capture_output=True, text=True, check=True).stdout
        return at_tag, (train.ROOT / name).read_text()

    allowed = {"train.py": {"EXPORTED_COMMIT", "git_info"}}  # the only statements whose code changed
    for name in ("data.py", "evaluate.py", "models.py", "train.py"):
        old, new = (code_by_name(source) for source in at_tag_and_now(name))
        changed = {key for key in old.keys() | new.keys() if key not in old or key not in new
                   or ast.dump(old[key]) != ast.dump(new[key])}
        assert changed == allowed.get(name, set()), name
    old_git_info, new_git_info = (code_by_name(source)["git_info"] for source in at_tag_and_now("train.py"))
    assert isinstance(new_git_info.body[0], ast.If)  # returns the commit of a copy made by git archive
    new_git_info.body = new_git_info.body[1:]
    assert ast.dump(new_git_info) == ast.dump(old_git_info)  # the rest of git_info is the tag's

    def directives(text):  # in a job script the #SBATCH lines are settings, the other lines starting with # comments
        return [line for line in text.splitlines() if line.startswith(("#!", "#SBATCH")) or not line.startswith("#")]
    old_script, new_script = at_tag_and_now("train.sbatch")
    assert directives(old_script) == directives(new_script)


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
    monkeypatch.setattr(data, "read_metadata", lambda *args, **kwargs: ([], CLASS_NAMES))  # for evaluate.py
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
    assert files == ["best.pt", "config.json", "eval_val.json", "history.csv", "meta.json", "metrics.json"]  # no .tmp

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
    # The run evaluated its best checkpoint itself (evaluate.py), with the same result as the best epoch.
    evaluation = json.loads((run_dir / "eval_val.json").read_text())
    assert evaluation["best_epoch"] == best["epoch"] and evaluation["n_images"] == 8
    assert (evaluation["plain"]["loss"], evaluation["plain"]["accuracy"]) == pytest.approx((val_loss, val_acc))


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
    assert not (run_dir / "best.pt").exists() and not (run_dir / "eval_val.json").exists()


# experiments.sh

SBATCH_STUB = """#!/bin/bash
echo "$@" >> "$SBATCH_CALLS"
[ ! -e "$SBATCH_FAIL" ] || exit 1  # a file named by the test makes the submission fail
echo "Submitted batch job 1"
"""

SQUEUE_STUB = """#!/bin/bash
case "$*" in *"-q acc_training"*) ;; *) exit 2 ;; esac  # only a call that asks for acc_training counts
[ ! -e "$SQUEUE_FAIL" ] || exit 1
cat "$SQUEUE_JOBS" 2> /dev/null  # one job ID per line, as squeue -h -o %i prints them
exit 0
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
    (stub / "squeue").write_text(SQUEUE_STUB)
    (stub / "squeue").chmod(0o755)
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "SBATCH_CALLS": str(tmp_path / "calls.txt"),
           "SBATCH_FAIL": str(tmp_path / "fail"), "SQUEUE_JOBS": str(tmp_path / "jobs.txt"),
           "SQUEUE_FAIL": str(tmp_path / "squeue_fail")}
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


def add_training_runs(cluster):
    """Three acc_training lines of the test's own at the top of the clone's table, so the test does not depend on the
    runs the study adds to the real table; returns their IDs."""
    commit_table(cluster, "RUNS='\n", "RUNS='\nT1-a  acc_training  01:00:00  --model standard\n"
                 "T1-b  acc_training  01:00:00  --model standard\nT1-c  acc_training  01:00:00  --model standard\n")
    return "T1-a", "T1-b", "T1-c"


def queue_jobs(cluster, count):
    Path(cluster[1]["SQUEUE_JOBS"]).write_text("".join(f"{1000 + n}\n" for n in range(count)))


def test_experiments_lists_the_runs_and_submits_nothing(cluster):
    result = submit(cluster)
    assert result.returncode == 0
    assert result.stdout.split() == [line[0] for line in experiments_table()]  # in table order, comments skipped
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
        # Whole IDs at the start of a line and the QoS with its space, so the alignment of the table does not matter.
        ("\nR0-bench ", "\nS0-toy ", "S0-toy appears twice"),
        ("\nS0-toy ", "\nS0-Toy ", "not a run ID"),
        ("acc_debug ", "acc_slow ", "unknown QoS acc_slow"),
        ("00:10:00", "10 minutes", "not HH:MM:SS"),
        ("--lr 0.05\nS0-bench", "--lr 0.05  # a comment\nS0-bench", "comments go on lines of their own"),
        ("00:10:00", "02:00:01", "longer than acc_debug allows"),
    ],
)
def test_experiments_refuses_a_wrong_table(cluster, old, new, message):
    commit_table(cluster, old, new)
    refused(cluster, message, "S0-bench")  # even a run whose own line is fine


def test_experiments_refuses_unknown_and_repeated_runs_before_submitting_any(cluster):
    refused(cluster, "S9 is not in the table", "S0-bench", "S9")  # there is no step 9 (README, "Run names")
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


def test_experiments_refuses_more_than_eight_acc_training_jobs_and_says_how_many_fit(cluster):
    first, second, _ = add_training_runs(cluster)
    queue_jobs(cluster, 7)  # 7 + 2 > 8
    refused(cluster, "7 of our jobs are queued or running on acc_training and 2 more were requested, but at most 8 are allowed, so 1 fit",
            first, second)
    queue_jobs(cluster, 6)  # 6 + 2 = 8
    assert submit(cluster, first, second).returncode == 0 and len(sbatch_calls(cluster)) == 2


def test_experiments_accepts_acc_training_runs_when_nothing_is_queued(cluster):
    first, second, _ = add_training_runs(cluster)
    assert not Path(cluster[1]["SQUEUE_JOBS"]).exists()  # squeue prints nothing, the most common case
    assert submit(cluster, first, second).returncode == 0 and len(sbatch_calls(cluster)) == 2


def test_experiments_does_not_count_acc_debug_runs_against_the_cap(cluster):
    first, *_ = add_training_runs(cluster)
    queue_jobs(cluster, 8)
    refused(cluster, "8 of our jobs are queued or running on acc_training", "S0-bench", first)  # a requested acc_training run counts
    assert submit(cluster, "S0-toy").returncode == 0  # a full acc_training queue does not stop an acc_debug run
    queue_jobs(cluster, 7)
    assert submit(cluster, "S0-bench", first).returncode == 0  # and an acc_debug run next to a fitting one is not counted


def test_experiments_refuses_when_squeue_fails(cluster):
    first, *_ = add_training_runs(cluster)
    Path(cluster[1]["SQUEUE_FAIL"]).touch()
    refused(cluster, "squeue failed", first)
    assert submit(cluster, "S0-toy").returncode == 0  # acc_debug runs do not ask squeue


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


def test_make_loader_refuses_a_locked_test_split(tmp_path, monkeypatch):
    csv_text = "Image file,Medium,Subset\na.jpg,Oil on canvas,train\nb.jpg,Woven fabric ,test\n"
    for name in ("MAMe_dataset.csv", "MAMe_toy_dataset.csv"):  # so a broken lock fails fast, not on 15,657 images
        (tmp_path / name).write_text(csv_text)
    locked = functools.partial(data.split_rows, unlock_file=tmp_path / "TEST_UNLOCKED")  # missing, so locked
    monkeypatch.setattr(data, "split_rows", locked)  # TEST_UNLOCKED of the repository exists
    for toy in (False, True):
        with pytest.raises(PermissionError, match="locked until the final models are fixed"):
            make_loader("test", 128, data_dir=tmp_path, toy=toy)


@needs_data
def test_batches_are_normalized_images_with_their_labels():
    loader = make_loader("val", 32, workers=0, toy=True)
    assert len(loader.dataset) == 580 and len(loader) == 19  # 18 full batches and one of 4
    assert loader.dataset.images.is_shared()  # so the workers receive a handle to the images, not a copy each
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


def test_workers_are_not_forked_from_the_multi_threaded_main_process(tmp_path, monkeypatch, recwarn):
    fake_split(tmp_path, monkeypatch)
    loader_done = threading.Event()
    other_thread = threading.Thread(target=loader_done.wait)  # a second Python thread, as the pin-memory thread is
    other_thread.start()
    try:
        assert [len(epoch) for epoch in epochs(tmp_path, 0)] == [2, 2]
    finally:
        loader_done.set()
        other_thread.join()
    # Python 3.12 warns that fork() of a multi-threaded process may deadlock; the warning cannot be made an error.
    assert not [str(warning.message) for warning in recwarn if "fork()" in str(warning.message)]


@needs_data
def test_mean_and_std_are_those_of_the_training_split():
    mean, std = channel_stats([path for path, _ in split_rows("train")], workers=2)
    assert mean == pytest.approx(MEAN, abs=1e-6) and std == pytest.approx(STD, abs=1e-6)


# evaluate.py and figures.py


@pytest.fixture
def figures(monkeypatch):
    pytest.importorskip("matplotlib", reason="figures.py needs matplotlib and scipy, see requirements.txt")
    pytest.importorskip("scipy", reason="figures.py needs matplotlib and scipy, see requirements.txt")
    import figures

    monkeypatch.setattr(figures, "VALUES", {})  # each test starts without values, as each command of figures.py
    return figures


def test_scores_on_a_hand_checked_case():
    labels = torch.tensor([0, 0, 0, 1, 2, 2])
    predictions = [0, 0, 1, 1, 2, 2]
    probs = torch.full((6, 4), 1 / 6)
    probs[range(6), predictions] = 0.5  # the predicted class has probability 1/2, the others 1/6
    result = evaluate.scores(probs.log(), labels, ["a", "b", "c", "d"])  # d has no images and is never predicted
    assert result["confusion"] == [[2, 1, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0]]  # rows: true classes
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["recall"] == pytest.approx({"a": 2 / 3, "b": 1.0, "c": 1.0, "d": None})
    assert result["mean_class_accuracy"] == pytest.approx((2 / 3 + 1 + 1) / 3)
    # F1 = 2 TP / (support + predicted): a 4/5, b 2/3, c 4/4
    assert result["macro_f1"] == pytest.approx((4 / 5 + 2 / 3 + 1) / 3)
    # five images with -log(1/2) and one with -log(1/6)
    assert result["loss"] == pytest.approx((5 * math.log(2) + math.log(6)) / 6)


class LeftRight(nn.Module):
    """Logits (mean of the leftmost pixel column, mean of the rightmost): a mirror image swaps the two."""

    def forward(self, images):
        return torch.stack([images[:, :, :, 0].mean(dim=(1, 2)), images[:, :, :, -1].mean(dim=(1, 2))], dim=1)


def test_mirror_averaging_averages_the_probabilities_of_the_mirror_image():
    images = torch.zeros(1, 3, 4, 4)
    images[:, :, :, 0] = 2.0  # bright on the left: logits (2, 0), and (0, 2) for the mirror image
    plain, mirror, labels = evaluate.predict(LeftRight(), [(images, torch.tensor([0]))], torch.device("cpu"), False)
    assert plain.exp() == pytest.approx(torch.softmax(torch.tensor([[2.0, 0.0]]), dim=1))
    assert mirror.exp() == pytest.approx(torch.tensor([[0.5, 0.5]]))  # the mean of (p, 1 - p) and (1 - p, p)
    assert labels.tolist() == [0]


def write_record(run_dir, model=None):
    """A run record with config.json written by train.py's own code, and best.pt of a fresh network."""
    args = train.parse_args(["--run-id", run_dir.name, "--model", "standard", "--width", "0.125", "--epochs", "2",
                             "--warmup-epochs", "1", "--lr", "0.1", "--out-dir", str(run_dir.parent)])
    run_dir.mkdir(parents=True)
    config = {key: train.portable(value) for key, value in vars(args).items()}
    (run_dir / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    model = model or models.build_model("standard", 0.125)
    torch.save(model.state_dict(), run_dir / "best.pt")
    (run_dir / "history.csv").write_text(",".join(train.HISTORY_COLUMNS) + "\n")
    (run_dir / "metrics.json").write_text(json.dumps({"best_epoch": 2}))
    return model


def stand_in_data(monkeypatch):
    """29 random images, one per class, in place of data.make_loader; returns the batches and the calls."""
    torch.manual_seed(1)
    batches = [(torch.randn(16, 3, 256, 256), torch.arange(16)), (torch.randn(13, 3, 256, 256), torch.arange(16, 29))]
    calls = []

    def make_loader(split, batch_size, **options):
        calls.append(options)
        return batches

    monkeypatch.setattr(data, "make_loader", make_loader)
    monkeypatch.setattr(data, "read_metadata", lambda data_dir, toy: ([], CLASS_NAMES))
    return batches, calls


def test_evaluate_run_writes_eval_val(tmp_path, monkeypatch):
    model = write_record(tmp_path / "S1")
    batches, calls = stand_in_data(monkeypatch)
    evaluate.evaluate_run(tmp_path / "S1")
    assert calls[-1]["data_dir"] == evaluate.ROOT / "data"  # config.json's "data", relative to the repository

    written = json.loads((tmp_path / "S1" / "eval_val.json").read_text())
    assert (written["run_id"], written["split"], written["best_epoch"], written["n_images"]) == ("S1", "val", 2, 29)
    model.eval()
    with torch.no_grad():
        predicted = torch.cat([model(images).argmax(1) for images, _ in batches])
        mirrored = torch.cat([(model(x).softmax(1) + model(x.flip(3)).softmax(1)).argmax(1) for x, _ in batches])
    labels = torch.arange(29)
    assert written["plain"]["accuracy"] == pytest.approx((predicted == labels).float().mean().item())
    assert written["mirror"]["accuracy"] == pytest.approx((mirrored == labels).float().mean().item())
    for variant in ("plain", "mirror"):
        assert list(written[variant]["recall"]) == CLASS_NAMES
        assert sum(map(sum, written[variant]["confusion"])) == 29
    evaluate.evaluate_run(tmp_path / "S1", data_dir=Path("elsewhere"))
    assert calls[-1]["data_dir"] == Path("elsewhere")  # a --data-dir by hand counts from the current directory


def test_confusion_figure_rows_are_the_recalls_in_the_order_of_the_class_groups(tmp_path, figures):
    names = sorted(name for group in figures.CLASS_GROUPS.values() for name in group)  # as data.py sorts them
    write_run(tmp_path, "S1")
    labels = torch.arange(29).repeat(3)
    log_probs = torch.randn(len(labels), 29, generator=torch.Generator().manual_seed(0)).log_softmax(dim=1)
    evaluation = {"class_names": names, "plain": evaluate.scores(log_probs, labels, names)}
    (tmp_path / "S1" / "eval_val.json").write_text(json.dumps(evaluation))
    order, fractions = figures.confusion("confusion", ["S1"], results=tmp_path, out=tmp_path / "figures")
    assert (tmp_path / "figures" / "confusion.pdf").is_file()
    assert order[:3] == ["Engraving", "Etching", "Hand-colored engraving"] and order[-1] == "Ivory"
    recall = evaluation["plain"]["recall"]
    assert [row[i] for i, row in enumerate(fractions)] == pytest.approx([recall[name] for name in order])


def test_a_locked_test_split_is_refused_without_a_claim(tmp_path, monkeypatch):
    write_record(tmp_path / "S5-s0")
    (tmp_path / "MAMe_dataset.csv").write_text("Image file,Medium,Subset\nb.jpg,Woven fabric ,test\n")
    locked = functools.partial(data.split_rows, unlock_file=tmp_path / "TEST_UNLOCKED")  # missing, so locked
    monkeypatch.setattr(data, "split_rows", locked)  # TEST_UNLOCKED of the repository exists
    with pytest.raises(PermissionError):
        evaluate.evaluate_run(tmp_path / "S5-s0", "test", data_dir=tmp_path)  # a broken lock fails fast here
    assert not (tmp_path / "S5-s0" / "eval_test.json").exists()


@pytest.mark.parametrize("existing", ["eval_test.json", "test_predictions.csv"])
def test_test_evaluation_is_never_repeated(tmp_path, monkeypatch, existing):
    write_record(tmp_path / "S5-s0")
    (tmp_path / "S5-s0" / existing).write_text("first evaluation")
    monkeypatch.setattr(data, "split_rows", lambda *args, **kwargs: [])  # as if TEST_UNLOCKED existed
    with pytest.raises(FileExistsError):
        evaluate.evaluate_run(tmp_path / "S5-s0", "test")
    assert (tmp_path / "S5-s0" / existing).read_text() == "first evaluation"


def test_an_empty_claim_is_a_running_or_killed_evaluation_and_figures_name_it(tmp_path, monkeypatch, figures):
    write_record(tmp_path / "S5-s0")
    (tmp_path / "S5-s0" / "eval_test.json").write_text("")  # what a job killed by SIGTERM leaves behind
    monkeypatch.setattr(data, "split_rows", lambda *args, **kwargs: [])  # as if TEST_UNLOCKED existed
    with pytest.raises(FileExistsError, match="running or was killed"):
        evaluate.evaluate_run(tmp_path / "S5-s0", "test")
    write_run(tmp_path, "S5-s1")
    (tmp_path / "S5-s1" / "eval_test.json").write_text("")
    with pytest.raises(ValueError, match="S5-s1.eval_test.json"):
        figures.read_run("S5-s1", tmp_path)


def test_test_evaluation_is_claimed_before_it_starts(tmp_path, monkeypatch):
    write_record(tmp_path / "S5-s0")
    batches, _ = stand_in_data(monkeypatch)
    rows = [(Path(f"{label}.jpg"), label) for label in range(29)]
    monkeypatch.setattr(data, "split_rows", lambda *args, **kwargs: rows)  # as if TEST_UNLOCKED existed
    second = []

    def make_loader(split, batch_size, **options):  # a second job starts while the first one evaluates
        with pytest.raises(FileExistsError):
            evaluate.evaluate_run(tmp_path / "S5-s0", "test")
        second.append("refused")
        return batches

    monkeypatch.setattr(data, "make_loader", make_loader)
    evaluate.evaluate_run(tmp_path / "S5-s0", "test")
    assert second == ["refused"]
    assert json.loads((tmp_path / "S5-s0" / "eval_test.json").read_text())["n_images"] == 29
    predictions = (tmp_path / "S5-s0" / "test_predictions.csv").read_text().splitlines()
    assert predictions[0] == "image,label,prediction,prediction_mirror" and len(predictions) == 30


def test_a_failed_test_evaluation_frees_its_claim(tmp_path, monkeypatch):
    write_record(tmp_path / "S5-s0")
    monkeypatch.setattr(data, "split_rows", lambda *args, **kwargs: [])  # as if TEST_UNLOCKED existed
    monkeypatch.setattr(data, "make_loader", lambda *args, **kwargs: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        evaluate.evaluate_run(tmp_path / "S5-s0", "test")
    assert sorted(path.name for path in (tmp_path / "S5-s0").iterdir()) == [
        "best.pt", "config.json", "history.csv", "metrics.json"]


def write_run(results, run_id, val_acc=(0.1, 0.2), best_val_acc=0.2, gap=0.05, diverged=False, finished=True,
              train_loss=None):
    """A synthetic finished run record with a two-epoch history; train_loss defaults to 2 - val_acc per epoch."""
    run_dir = results / run_id
    run_dir.mkdir(parents=True)
    config = {"model": "standard", "width": 1.0, "augment": False, "dropout": 0.0, "se": None, "shortcuts": None,
              "batch_norm": True, "epochs": 2, "batch_size": 128, "lr": 0.05, "weight_decay": 0.0}
    (run_dir / "config.json").write_text(json.dumps(config))
    train_loss = [2 - acc for acc in val_acc] if train_loss is None else train_loss
    rows = [f"{epoch},0.05,{loss},{acc + 0.1},{2.5 - acc},{acc},10"
            for epoch, (acc, loss) in enumerate(zip(val_acc, train_loss, strict=True), start=1)]
    (run_dir / "history.csv").write_text(",".join(train.HISTORY_COLUMNS) + "\n" + "\n".join(rows) + "\n")
    if finished:
        metrics = {"best_epoch": None if diverged else 2, "best_val_acc": None if diverged else best_val_acc,
                   "best_val_loss": None if diverged else 2.5 - best_val_acc,
                   "gap_at_best": None if diverged else gap, "last_val_acc": None, "n_params": 1000,
                   "train_seconds": 10.0 * len(rows), "diverged": diverged}  # 10 s per epoch, as in history.csv
        (run_dir / "metrics.json").write_text(json.dumps(metrics))


def test_curves_draw_the_mean_and_standard_deviation_over_seeds(tmp_path, figures):
    write_run(tmp_path, "S5-s0", val_acc=(0.1, 0.2))
    write_run(tmp_path, "S5-s1", val_acc=(0.3, 0.6))
    write_run(tmp_path, "R5-s0", val_acc=(0.4, 0.5))
    drawn = figures.curves("final", [("Standard", ["S5-s*"]), ("Residual", ["R5-s0"])], tmp_path, tmp_path / "f")
    # sample standard deviation of two values: |a - b| / sqrt(2)
    assert [v for pair in drawn[("Standard", "val_acc")] for v in pair] == pytest.approx([0.2, 0.2 / math.sqrt(2), 0.4, 0.4 / math.sqrt(2)])  # flat: newer pytest rejects nested data
    assert drawn[("Residual", "val_acc")] == [(0.4, None), (0.5, None)]
    assert (tmp_path / "f" / "final.pdf").is_file()


def test_curves_record_the_values_of_each_group_over_its_runs_that_trained(tmp_path, figures):
    write_run(tmp_path, "S5-s0", val_acc=(0.1, 0.3, 0.2), best_val_acc=0.3)  # lowest validation loss at epoch 2
    write_run(tmp_path, "S5-s1", val_acc=(0.2, 0.3, 0.6), best_val_acc=0.6)  # at epoch 3
    write_run(tmp_path, "S5-s2", val_acc=(0.9,), diverged=True)  # drawn, but in no value
    write_run(tmp_path, "S5-s3", val_acc=(0.9, 0.9, 0.9), best_val_acc=0.9, train_loss=(3.4, 3.4, 3.4))  # collapsed
    write_run(tmp_path, "S1-s0", val_acc=(0.5, 0.5), train_loss=(3.4, 3.4))  # collapsed, alone in its group
    for run_id, settings in (("R5-s0", {"lr": 0.0621355, "weight_decay": 0.0022023}), ("R6-s0", {"lr": 0.1})):
        write_run(tmp_path, run_id, val_acc=(0.4, 0.5), best_val_acc=0.5 if run_id == "R5-s0" else 0.2)
        config = json.loads((tmp_path / run_id / "config.json").read_text())
        (tmp_path / run_id / "config.json").write_text(json.dumps({**config, **settings}))
    figures.curves("final", [("S5, w = 1/2", ["S5-s*"]), ("Mixed", ["R5-s0", "R6-s0"]), ("Chance", ["S1-s0"])],
                   tmp_path, tmp_path / "f")
    assert not any(key.startswith("final/chance/") for key in figures.VALUES)  # a group that did not train: no value
    values = dict(figures.VALUES)
    assert {key: text for key, text in values.items() if key.startswith("final/s5-w-1-2/")} == {
        "final/s5-w-1-2/params": "1,000", "final/s5-w-1-2/lr": "0.05", "final/s5-w-1-2/weight-decay": "0",
        "final/s5-w-1-2/best-val-acc": "45.0 $\\pm$ 21.2",  # sample SD of 30 and 60: 30 / sqrt(2)
        "final/s5-w-1-2/best-epoch": "2", "final/s5-w-1-2/lowest-val-loss-epoch": "2 to 3",
        "final/s5-w-1-2/last-train-acc": "50.0 $\\pm$ 28.3", "final/s5-w-1-2/last-val-acc": "40.0 $\\pm$ 28.3",
        "final/s5-w-1-2/last-train-loss": "1.600 $\\pm$ 0.283", "final/s5-w-1-2/last-val-loss": "2.100 $\\pm$ 0.283"}
    # a setting the runs of a group do not share gets no value, so \val of it stops the build of the report
    assert "final/mixed/lr" not in values and "final/mixed/weight-decay" not in values
    assert values["final/mixed/params"] == "1,000" and values["final/mixed/best-val-acc"] == "35.0 $\\pm$ 21.2"
    figures.curves("alone", [("R5", ["R5-s0"])], tmp_path, tmp_path / "f")
    assert figures.VALUES["alone/r5/lr"] == "0.0621"
    assert figures.VALUES["alone/r5/weight-decay"] == r"$2.2\times10^{-3}$"  # a power of ten in the PDF
    assert figures.VALUES["alone/r5/best-val-acc"] == "50.0"  # a single run: no ± of nothing
    with pytest.raises(ValueError, match="the value final/s5-w-1-2/params is written twice"):
        figures.curves("final", [("S5, w = 1/2", ["S5-s*"])], tmp_path, tmp_path / "f")


def test_a_run_without_a_finished_epoch_is_refused_and_runs_that_did_not_train_are_drawn_alone(tmp_path, monkeypatch,
                                                                                               figures):
    write_run(tmp_path, "S5-s0", val_acc=(0.1, 0.2))
    write_run(tmp_path, "S5-s1", val_acc=(0.3, 0.6))
    write_run(tmp_path, "S5-s2", val_acc=(0.9, 0.9), train_loss=(3.4, 3.4))  # collapsed: not in the mean of its group
    write_run(tmp_path, "S3-t1", val_acc=(0.1,), diverged=True)
    write_run(tmp_path, "S3-t2", val_acc=(), diverged=True)
    with pytest.raises(ValueError, match="S3-t2 has no finished epoch"):
        figures.curves("x", [("Search", ["S3-t2"])], tmp_path, tmp_path / "f")
    saved = []
    monkeypatch.setattr(figures, "save", lambda fig, name, out: saved.append(fig))  # keep the figure to look at it
    drawn = figures.curves("x", [("Final", ["S5-s*"]), ("Search", ["S3-t1"])], tmp_path, tmp_path)
    assert [v for pair in drawn[("Final", "val_acc")] for v in pair] == pytest.approx([0.2, 0.2 / math.sqrt(2), 0.4, 0.4 / math.sqrt(2)])  # flat: newer pytest rejects nested data
    fig, = saved
    legend, = fig.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        "Final", "Final: S5-s2 collapsed", "Search: S3-t1 diverged after epoch 1", "training", "validation",
        "mean ± 1 SD of 2 runs"]
    crosses = [line for ax in fig.axes for line in ax.lines if line.get_marker() == "X"]
    assert len(crosses) == 4  # the last finished epoch of the diverged run, in each curve of both panels
    figures.plt.close(fig)


def test_a_group_label_may_contain_an_equals_sign(figures):
    assert figures.parse_group("Standard w=1=S0-bench,S0-toy") == ("Standard w=1", ["S0-bench", "S0-toy"])
    with pytest.raises(argparse.ArgumentTypeError):
        figures.parse_group("no-equals-sign")


def test_an_unknown_metric_is_a_clean_error(tmp_path, figures):
    for seed in range(2):
        write_run(tmp_path, f"S5-s{seed}")
        write_run(tmp_path, f"R5-s{seed}")
    for name in ("best_val_accuracy", "plain"):
        with pytest.raises(SystemExit, match="no metric"):
            options = ["--out-dir", str(tmp_path), "--figures-dir", str(tmp_path / "f")]
            figures.main([*options, "welch", "x", "S=S5-s*", "R=R5-s*", "--metric", name])


def test_ablation_table(tmp_path, figures):
    write_run(tmp_path, "S5-s0", best_val_acc=0.70, gap=0.10)
    write_run(tmp_path, "S5-s1", best_val_acc=0.72, gap=0.14)
    for seed, accuracy in enumerate([0.65, 0.66, 0.67]):
        write_run(tmp_path, f"S6-noaug-s{seed}", best_val_acc=accuracy, gap=0.30)
    markdown = figures.ablation("ablation", [("Final", ["S5-s*"]), ("No augmentation", ["S6-noaug-s*"])], tmp_path,
                                tmp_path / "f")
    assert markdown.splitlines()[2:] == [
        "| Final | 2 | 71.0 ± 1.4 | 12.0 ± 2.8 |  |",  # sd of (70, 72) is sqrt(2), of (10, 14) is 2 sqrt(2)
        "| No augmentation | 3 | 66.0 ± 1.0 | 30.0 ± 0.0 | -5.00 |",  # the margins of the selection rules to 0.01
    ]
    assert r"71.0 $\pm$ 1.4" in (tmp_path / "f" / "ablation.tex").read_text()


def test_trials_table_joins_the_searches_by_trial_and_marks_each_chosen_trial(tmp_path, figures):
    chance = math.log(29)
    settings = {"t1": (0.042, 0.0015), "t2": (0.0904, 8.04e-5), "t10": (0.05, 0.001)}
    runs = {"S3-t1": {"best_val_acc": 0.80}, "S3-t2": {"best_val_acc": 0.83},
            "S3-t10": {"best_val_acc": 0.95, "train_loss": (chance, chance)},  # collapsed: never chosen, though highest
            "R3-t1": {"best_val_acc": 0.85}, "R3-t2": {"best_val_acc": 0.84}, "R3-t10": {"diverged": True}}
    for run_id, record in runs.items():
        write_run(tmp_path, run_id, **record)
        lr, wd = settings[run_id.split("-")[1]]
        config = json.loads((tmp_path / run_id / "config.json").read_text())
        (tmp_path / run_id / "config.json").write_text(json.dumps({**config, "lr": lr, "weight_decay": wd}))
    groups = [("Standard", ["S3-t*"]), ("Residual", ["R3-t*"])]
    markdown = figures.trials("trials", groups, tmp_path, tmp_path / "f")
    assert markdown.splitlines() == [
        "| Trial | lr | wd | lr × wd | Standard (%) | Residual (%) |",
        "|---|---:|---:|---:|---:|---:|",
        "| t1 | 0.0420 | 1.5e-3 | 6.3e-5 | 80.0 | 85.0* |",  # lr and wd from the configs, trailing zero kept
        "| t2 | 0.0904 | 8.0e-5 | 7.3e-6 | 83.0* | 84.0 |",
        "| t10 | 0.0500 | 1.0e-3 | 5.0e-5 | did not train | did not train |",  # by trial number, after t2
    ]
    assert figures.VALUES["trials/t2/standard"] == "83.0"  # the number alone, without the marker of the table
    assert figures.VALUES["trials/t1/lr-wd"] == r"$6.3\times10^{-5}$"  # the Markdown above keeps 6.3e-5
    assert r"$1.5\times10^{-3}$ & $6.3\times10^{-5}$" in (tmp_path / "f" / "trials.tex").read_text()
    config = json.loads((tmp_path / "R3-t2" / "config.json").read_text())
    (tmp_path / "R3-t2" / "config.json").write_text(json.dumps({**config, "lr": 0.0905}))
    with pytest.raises(ValueError, match="trial t2 needs one run per model with the same lr and wd"):
        figures.trials("trials-2", groups, tmp_path, tmp_path / "f")


def test_welch_t_test_matches_a_hand_computation(tmp_path, figures):
    a, b = [0.70, 0.72, 0.74], [0.60, 0.65, 0.70]
    for seed, (x, y) in enumerate(zip(a, b)):
        write_run(tmp_path, f"S5-s{seed}", best_val_acc=x)
        write_run(tmp_path, f"R5-s{seed}", best_val_acc=y)
    result = figures.welch("welch", [("S", ["S5-s*"]), ("R", ["R5-s*"])], results=tmp_path, out=tmp_path / "f")
    var_a, var_b = 0.0004 / 3, 0.0025 / 3  # sample variance divided by n
    assert result["t"] == pytest.approx(0.07 / math.sqrt(var_a + var_b))
    # the Welch-Satterthwaite degrees of freedom
    assert result["df"] == pytest.approx((var_a + var_b) ** 2 / (var_a ** 2 / 2 + var_b ** 2 / 2))
    assert 0.05 < result["p"] < 0.2  # t 2.25 with 2.6 degrees of freedom, two-sided
    assert "| Mean ± SD (%) |" in (tmp_path / "f" / "welch.md").read_text()
    assert result["difference"] == pytest.approx(0.07) and figures.VALUES["welch/difference"] == "+7.00"  # 72 - 65
    figures.welch("loss", [("S", ["S5-s*"]), ("R", ["R5-s*"])], ["best_val_loss"], tmp_path, tmp_path / "f")
    table = (tmp_path / "f" / "loss.md").read_text()
    assert "| Mean ± SD |" in table and "| 1.780 ± 0.020 |" in table  # a loss is no percentage
    assert figures.VALUES["loss/difference"] == "$-$0.070"


@pytest.mark.parametrize("p, text", [(0.049996, "0.0499"), (0.05, "0.0500"), (0.0123456, "0.0123"),
                                     (0.00099, "< 0.001")])
def test_welch_p_is_cut_so_that_it_never_crosses_alpha(tmp_path, monkeypatch, figures, p, text):
    for seed, (x, y) in enumerate([(0.70, 0.60), (0.72, 0.65)]):
        write_run(tmp_path, f"S5-s{seed}", best_val_acc=x)
        write_run(tmp_path, f"R5-s{seed}", best_val_acc=y)
    from types import SimpleNamespace

    monkeypatch.setattr(figures.stats, "ttest_ind", lambda *args, **kwargs: SimpleNamespace(statistic=2.0, df=1.5,
                                                                                              pvalue=p))
    figures.welch("welch", [("S", ["S5-s*"]), ("R", ["R5-s*"])], results=tmp_path, out=tmp_path / "f")
    assert figures.VALUES["welch/s/p"] == figures.tex(text)


@pytest.mark.parametrize("groups, message", [
    ([("S", ["S5-s0"]), ("R", ["R5-s*"])], "at least two runs"),
    ([("S", ["S5-s*"]), ("R", ["S5-s*"])], "share runs"),
    ([("S", ["S5-s*"]), ("R", ["R5-s*"])], "the same in every run"),  # no variance in either group
])
def test_welch_t_test_refuses_what_it_cannot_test(tmp_path, figures, groups, message):
    for seed in range(2):
        write_run(tmp_path, f"S5-s{seed}", best_val_acc=0.7)
        write_run(tmp_path, f"R5-s{seed}", best_val_acc=0.6)
    with pytest.raises(ValueError, match=message):
        figures.welch("welch", groups, results=tmp_path, out=tmp_path / "f")


def test_legend_of_the_learning_curves_fits_the_width_of_the_figure(tmp_path, monkeypatch, figures):
    labels = ["Final configuration", "no augmentation", "no dropout and no weight decay at all",
              "no batch normalization in any layer", "SGD without momentum and without Nesterov", "no warmup"]
    for group in range(6):
        for seed in range(3):
            write_run(tmp_path, f"S6-v{group}-s{seed}")
    saved = []
    monkeypatch.setattr(figures, "save", lambda fig, name, out: saved.append(fig))  # keep the figure to measure it
    figures.curves("x", [(label, [f"S6-v{group}-s*"]) for group, label in enumerate(labels)], tmp_path, tmp_path)
    fig = saved[0]
    legend, = fig.legends  # the legends that did not fit were removed
    assert legend.get_window_extent(fig.canvas.get_renderer()).width <= fig.bbox.width
    assert [text.get_text() for text in legend.get_texts()] == [*labels, "training", "validation",
                                                                "mean ± 1 SD of 3 runs"]
    figures.plt.close(fig)


def test_figures_fail_loudly_on_a_missing_run(tmp_path, figures):
    write_run(tmp_path, "S5-s0")
    write_run(tmp_path, "S5-s1", finished=False)
    with pytest.raises(FileNotFoundError, match="S6-noaug"):
        figures.expand(["S5-s*", "S6-noaug-s*"], tmp_path)
    with pytest.raises(FileNotFoundError, match="no metrics.json"):
        figures.read_groups([("Final", ["S5-s*"])], tmp_path)
    with pytest.raises(SystemExit, match="S6-noaug"):
        out = ["--out-dir", str(tmp_path), "--figures-dir", str(tmp_path / "f")]
        figures.main([*out, "ablation", "x", "A=S6-noaug-s*"])


def test_index_has_one_row_per_run_and_shows_diverged(tmp_path, figures):
    write_run(tmp_path, "S3-t1")
    write_run(tmp_path, "S3-t2", diverged=True)
    write_run(tmp_path, "S3-t3", finished=False)
    header, _, *rows = figures.index(tmp_path).splitlines()
    cells = [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]
    column = [cell.strip() for cell in header.strip("|").split("|")].index
    assert [(row[0], row[column("diverged")], row[column("state")]) for row in cells] == [
        ("S3-t1", "False", "finished"), ("S3-t2", "True", "finished"), ("S3-t3", "", "unfinished")]
    assert cells[1][column("best val")] == ""
    assert [row[column("batch")] for row in cells] == ["128"] * 3  # from config.json, finished or not


def test_index_marks_a_run_whose_last_training_loss_is_at_chance_level_as_collapsed(tmp_path, figures):
    chance = math.log(29)  # the cross-entropy of a uniform guess over the 29 classes
    write_run(tmp_path, "S3-t1", train_loss=(3.46, chance))  # as S1-w0.03125-drop0.5
    write_run(tmp_path, "S3-t2", train_loss=(chance, 0.95 * chance))  # on the threshold
    write_run(tmp_path, "S3-t3", train_loss=(chance, 0.95 * chance - 0.001))  # just below: it began to learn
    write_run(tmp_path, "S3-t4", val_acc=(), diverged=True)  # no finished epoch, nothing to judge
    write_run(tmp_path, "S3-t5", val_acc=(0.1,), train_loss=(chance,), finished=False)  # its epochs so far
    write_run(tmp_path, "S3-t6", train_loss=(1.0, chance))  # learned, then fell back: the last epoch decides
    header, _, *rows = figures.index(tmp_path).splitlines()
    cells = [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]
    column = [cell.strip() for cell in header.strip("|").split("|")].index
    assert [(row[0], row[column("collapsed")]) for row in cells] == [
        ("S3-t1", "True"), ("S3-t2", "True"), ("S3-t3", "False"), ("S3-t4", ""), ("S3-t5", "True"), ("S3-t6", "True")]


def write_eval(results, run_id, split, accuracy, counts=None):
    """eval_<split>.json of a synthetic run: every metric of plain is accuracy and of mirror accuracy + 0.01, the
    confusion counts are the given ones (or the identity) for both; the class names as data.py sorts them."""
    import figures

    names = sorted(name for group in figures.CLASS_GROUPS.values() for name in group)
    counts = counts or [[int(i == j) for j in range(29)] for i in range(29)]
    variants = {variant: {"accuracy": value, "mean_class_accuracy": value, "macro_f1": value, "confusion": counts}
                for variant, value in (("plain", accuracy), ("mirror", accuracy + 0.01))}
    (results / run_id / f"eval_{split}.json").write_text(json.dumps({"class_names": names, **variants}))


def test_class_groups_partition_the_classes_of_the_records(figures):
    names = json.loads((Path(figures.RESULTS) / "S5-w0.5-s1" / "eval_val.json").read_text())["class_names"]
    grouped = [name for group in figures.CLASS_GROUPS.values() for name in group]
    assert sorted(grouped) == sorted(names) and len(grouped) == len(set(grouped)) == 29  # each class once


def test_welch_t_test_takes_a_metric_per_group(tmp_path, figures):
    a, b = [0.80, 0.82, 0.85], [0.84, 0.85, 0.87]
    for seed, (x, y) in enumerate(zip(a, b), start=1):
        write_run(tmp_path, f"S5-s{seed}")
        write_run(tmp_path, f"R5-s{seed}")
        write_eval(tmp_path, f"S5-s{seed}", "test", x)
        write_eval(tmp_path, f"R5-s{seed}", "test", y)
    groups = [("S, mirror", ["S5-s*"]), ("R, plain", ["R5-s*"])]
    metrics = ["test.mirror.mean_class_accuracy", "test.plain.mean_class_accuracy"]
    result = figures.welch("welch", groups, metrics, tmp_path, tmp_path / "f")
    expected = figures.stats.ttest_ind([x + 0.01 for x in a], b, equal_var=False)  # mirror is plain + 0.01 in write_eval
    assert (result["t"], result["df"], result["p"]) == pytest.approx((expected.statistic, expected.df, expected.pvalue))
    assert "| S, mirror | 3 | 83.3 ± 2.5 |" in (tmp_path / "f" / "welch.md").read_text()
    for other in (["test.mirror.accuracy", "test.plain.loss"], ["val.mirror.accuracy", "test.plain.accuracy"]):
        with pytest.raises(ValueError, match="different quantities"):  # another key, or another split
            figures.welch("x", groups, other, tmp_path, tmp_path / "f")
    options = ["--out-dir", str(tmp_path), "--figures-dir", str(tmp_path / "g")]
    figures.main([*options, "welch", "welch", "S, mirror=S5-s*", "R, plain=R5-s*", "--metric", metrics[0],
                  "--metric", metrics[1]])
    assert (tmp_path / "g" / "welch.md").read_text() == (tmp_path / "f" / "welch.md").read_text()


def test_summed_confusion_top_confusions_and_class_groups(tmp_path, figures):
    names = sorted(name for group in figures.CLASS_GROUPS.values() for name in group)
    index = names.index
    first = [[10 * int(i == j) for j in range(29)] for i in range(29)]  # 10 correct images per class
    second = [row[:] for row in first]
    first[index("Etching")][index("Engraving")] = 3  # inside the group prints
    second[index("Etching")][index("Engraving")] = 2
    second[index("Etching")][index("Gold")] = 4  # from prints to metals
    first[index("Gold")][index("Bronze")] = 1  # inside metals, in one seed only
    for seed, counts in ((1, first), (2, second)):
        write_run(tmp_path, f"S5-s{seed}")
        write_eval(tmp_path, f"S5-s{seed}", "test", 0.8, counts)
    runs = [figures.read_run(f"S5-s{seed}", tmp_path) for seed in (1, 2)]
    _, summed = figures.summed_confusion(runs, "test", "plain")
    assert summed == [[x + y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(first, second)]
    figures.confusion("c", ["S5-s*"], "test", "plain", tmp_path, tmp_path / "f")
    top = (tmp_path / "f" / "c-top.md").read_text().splitlines()
    # the summed counts per true class: Etching 20 correct, 5 as Engraving and 4 as Gold; Gold 20 and 1 as Bronze
    assert top[2:5] == ["| Etching | Engraving | 5 | 17.2 |", "| Etching | Gold | 4 | 13.8 |",
                        "| Gold | Bronze | 1 | 4.8 |"]
    assert top[0].startswith("| True class (plain) |")  # the variant is named
    # ten rows, the last seven of them zeros, in the order of class_names, true class first
    assert len(top) == 2 + 10 and top[5] == "| Albumen photograph | Bronze | 0 | 0.0 |"
    groups = (tmp_path / "f" / "c-groups.md").read_text()
    # prints: recall 20/29 for Etching and 1 for the other 7; of its 9 errors, 5 stay in the group
    assert f"| prints | 8 | {100 * (7 + 20 / 29) / 8:.1f} | 55.6 |" in groups
    assert "| metals | 5 | 99.0 | 100.0 |" in groups  # Gold 20/21; its one error is a metal
    assert "| stone | 2 | 100.0 |  |" in groups  # no error, so no share
    write_eval(tmp_path, "S5-s2", "test", 0.8)
    data = json.loads((tmp_path / "S5-s2" / "eval_test.json").read_text())
    data["class_names"] = data["class_names"][::-1]
    (tmp_path / "S5-s2" / "eval_test.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="other classes"):
        figures.confusion("c", ["S5-s*"], "test", "plain", tmp_path, tmp_path / "f")


def test_values_tex_holds_every_cell_with_a_key_and_escaped(tmp_path, figures, monkeypatch):
    monkeypatch.setattr(figures, "VALUES", {})
    header = ["Model", "Val. accuracy (%)", "Difference (points)", "p"]
    rows = [["S5-w0.5, final", "82.9 ± 0.8", "", "< 0.001"], ["A & B_1 #2", "50.0", "-0.46", "0.03"]]
    figures.write_table("ablation-x", header, rows, tmp_path)
    figures.write_values(tmp_path)
    assert (tmp_path / "values.tex").read_text().splitlines() == [
        r"\setval{ablation-x/a-b-1-2/difference-points}{$-$0.46}",  # a minus sign, not a hyphen
        r"\setval{ablation-x/a-b-1-2/model}{A \& B\_1 \#2}",
        r"\setval{ablation-x/a-b-1-2/p}{0.03}",
        r"\setval{ablation-x/a-b-1-2/val-accuracy}{50.0}",
        r"\setval{ablation-x/s5-w0.5-final/model}{S5-w0.5, final}",  # the dot of a run ID stays
        r"\setval{ablation-x/s5-w0.5-final/p}{$<$ 0.001}",
        r"\setval{ablation-x/s5-w0.5-final/val-accuracy}{82.9 $\pm$ 0.8}",  # the empty cell is no value
    ]
    assert r"Val. accuracy (\%)" in (tmp_path / "ablation-x.tex").read_text()
    with pytest.raises(ValueError, match="same label"):
        figures.write_table("y", ["Model", "p"], [["A b", "1"], ["a-B", "2"]], tmp_path)
    with pytest.raises(ValueError, match="no value key"):
        figures.write_table("Upper", ["Model", "p"], [["a", "1"]], tmp_path)
    with pytest.raises(ValueError, match="two columns"):  # both headers slug to accuracy
        figures.write_table("z", ["Model", "Accuracy (%)", "Accuracy"], [["a", "1", "2"]], tmp_path)
    with pytest.raises(ValueError, match="empty value key"):
        figures.write_table("z", ["Model", "±"], [["a", "1"]], tmp_path)
    with pytest.raises(ValueError, match="written twice"):  # a table name used twice would overwrite its values
        figures.write_table("ablation-x", ["Model", "q"], [["other", "1"]], tmp_path)


def test_curves_have_the_page_widths_and_no_tick_at_epoch_0(tmp_path, monkeypatch, figures):
    write_run(tmp_path, "S5-s1", val_acc=tuple(i / 200 for i in range(100)))
    saved = []
    monkeypatch.setattr(figures, "save", lambda fig, name, out: saved.append(fig))  # keep the figure to look at it
    figures.curves("x", [("S", ["S5-s1"])], tmp_path, tmp_path)
    figures.curves("y", [("S", ["S5-s1"])], tmp_path, tmp_path, wide=True)  # another name: its values are new
    assert [fig.get_figwidth() for fig in saved] == pytest.approx([252 / 72.27, 516 / 72.27])  # IEEEtran a4paper
    for fig in saved:
        for ax in fig.axes:
            assert ax.get_xlim() == (1, 100)
            assert [tick for tick in ax.get_xticks() if 1 <= tick <= 100] == [20, 40, 60, 80, 100]
        figures.plt.close(fig)


def drawn_architecture(monkeypatch, figures, tmp_path):
    saved = []
    monkeypatch.setattr(figures, "save", lambda fig, name, out: saved.append(fig))
    figures.architecture("architecture", tmp_path)
    return saved[0]


def test_architecture_diagram_is_read_from_models_py(tmp_path, monkeypatch, figures):
    """The labels come from the networks models.py builds, so the diagram cannot drift from the code."""
    fig = drawn_architecture(monkeypatch, figures, tmp_path)
    texts = {text.get_text() for text in fig.axes[0].texts}
    assert {"2× conv 3×3, 32w", "2× conv 3×3, 256w", "flatten, 8×8×256w", "FC 512w, dropout", "FC 29", "256²", "16²",
            "conv 3×3, 32k", "2 basic blocks, 256k", "global average pool", "max-pool", "stride 2",
            "conv 3×3\nBN, ReLU", "conv 3×3\nBN", "SE", "identity, or 1×1 conv and BN"} <= texts
    figures.plt.close(fig)
    monkeypatch.setattr(models, "STANDARD_WIDTHS", [16, 24, 40, 48, 56])
    monkeypatch.setattr(models, "RESIDUAL_WIDTHS", [16, 24, 40, 48])
    fig = drawn_architecture(monkeypatch, figures, tmp_path)
    texts = {text.get_text() for text in fig.axes[0].texts}
    assert {"2× conv 3×3, 56w", "flatten, 8×8×56w", "conv 3×3, 16k", "2 basic blocks, 48k"} <= texts
    assert "2× conv 3×3, 256w" not in texts
    figures.plt.close(fig)


def test_architecture_diagram_is_one_column_wide_and_its_8_pt_labels_fit(tmp_path, monkeypatch, figures):
    """At 8 pt, the size of the captions, no label overlaps another or leaves its box or the figure."""
    fig = drawn_architecture(monkeypatch, figures, tmp_path)
    assert fig.get_figwidth() == pytest.approx(252 / 72.27)  # \columnwidth of IEEEtran a4paper
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    texts = [(text, text.get_window_extent(renderer)) for text in ax.texts if text.get_text()]  # not the arrows
    boxes = [patch.get_window_extent(renderer) for patch in ax.patches]
    for i, (text, extent) in enumerate(texts):
        assert text.get_fontsize() >= 8, text.get_text()
        assert fig.bbox.contains(extent.x0, extent.y0) and fig.bbox.contains(extent.x1, extent.y1), text.get_text()
        for other, other_extent in texts[i + 1:]:
            assert not extent.overlaps(other_extent), (text.get_text(), other.get_text())
        anchor = ax.transData.transform(text.get_position())
        for box in boxes:
            if box.contains(*anchor):  # a label inside a box stays inside it
                assert box.x0 < extent.x0 and extent.x1 < box.x1 and box.y0 < extent.y0 and extent.y1 < box.y1, \
                    text.get_text()
            else:  # and a label outside, such as that of an arrow, touches no box
                assert not extent.overlaps(box), text.get_text()
    figures.plt.close(fig)


def report_patterns(args):
    """The run patterns of a command line of figures.REPORT; the architecture diagram reads models.py, no run."""
    return args.patterns if args.command == "confusion" else [p for _, ps in getattr(args, "groups", []) for p in ps]


def test_report_makes_every_figure_table_and_value_from_synthetic_records(tmp_path, figures):
    run_ids = set()
    for command in figures.REPORT:
        args = figures.parse_args(command)
        patterns = report_patterns(args)
        # a glob such as S5-w1-s* stands for the seeds 1 to 3 only, so REPORT writes out other lists (S3-t1,...,S3-t8)
        for pattern in patterns:
            run_ids |= {pattern.replace("*", str(seed)) for seed in (1, 2, 3)} if "*" in pattern else {pattern}
    for number, run_id in enumerate(sorted(run_ids)):
        write_run(tmp_path, run_id, best_val_acc=0.5 + number / 1000)
        write_eval(tmp_path, run_id, "test", 0.5 + number / 1000)
        write_eval(tmp_path, run_id, "val", 0.5 + number / 1000)
    figures.main(["--out-dir", str(tmp_path), "--figures-dir", str(tmp_path / "f"), "report"])
    written = {path.name for path in (tmp_path / "f").iterdir()}
    assert {"architecture.pdf", "standard-steps.pdf", "test-results.tex", "welch-finals.tex", "welch-quarter-size.md", "confusion-standard.pdf",
            "confusion-residual-top.tex", "confusion-residual-groups.tex", "standard-ablations.tex"} <= written
    values = (tmp_path / "f" / "values.tex").read_text().splitlines()
    keys = [re.fullmatch(r"\\setval\{([a-z0-9./-]+)\}\{.+\}", line)[1] for line in values]
    assert {"welch-finals/s5-w0.5-mirror/t", "welch-finals/s5-w0.5-mirror/p", "welch-2.8m/s5-w0.5-plain/df",
            "test-results/r5-k2-plain/mean-class-acc", "confusion-standard-top/10/share",
            "standard-ablations/no-dropout/difference-to-first-row-points", "welch-finals/difference",
            "val-results/s5-w0.5-mirror/mean-class-acc", "confusion-residual-recall/ivory/recall"} <= set(keys)
    assert len(keys) == len(set(keys))  # no key set twice
    (tmp_path / "S5-w1-s2" / "eval_test.json").unlink()
    with pytest.raises(SystemExit, match="S5-w1-s2 has no eval_test.json"):
        figures.main(["--out-dir", str(tmp_path), "--figures-dir", str(tmp_path / "f"), "report"])
    assert not (tmp_path / "f" / "values.tex").exists()  # a failed run leaves no values of an earlier one


def test_report_follows_the_test_protocol_fixed_at_gate_g5(tmp_path, figures):
    """The protocol fixed before the test evaluation: the finals in their headline variants (S5-w0.5 mirror, R5-k2
    plain), the matched-size pairs and H1 in plain, the error analysis on the summed confusion of the three seeds in
    the headline variant. In the synthetic records mirror is plain + 1 point, so a Welch test on the wrong variant
    gives another mean."""
    seeds = {"S5-w1": 0.80, "S5-w0.5": 0.78, "R5-k2": 0.84, "R5-k1": 0.82}
    for model, accuracy in seeds.items():
        for seed in (1, 2, 3):
            write_run(tmp_path, f"{model}-s{seed}", best_val_acc=accuracy)
            write_eval(tmp_path, f"{model}-s{seed}", "test", accuracy + seed / 100)
            write_eval(tmp_path, f"{model}-s{seed}", "val", accuracy)
    for seed in (1, 2, 3):  # the ablation without SE, read on validation only (H4); it has no test records
        write_run(tmp_path, f"R6-nose-s{seed}", best_val_acc=0.85)
        write_eval(tmp_path, f"R6-nose-s{seed}", "val", 0.85)
    options = ["--out-dir", str(tmp_path), "--figures-dir", str(tmp_path / "f")]
    for command in figures.REPORT:
        if command[0] in ("results", "welch", "confusion", "baselines"):  # the curves and ablations need no evaluation
            figures.run(figures.parse_args([*options, *command]), echo=False)
    values = figures.VALUES
    headline = {"welch-finals": ("s5-w0.5-mirror", "r5-k2-plain"), "welch-11m": ("s5-w1-plain", "r5-k2-plain"),
                "welch-2.8m": ("s5-w0.5-plain", "r5-k1-plain"), "welch-quarter-size": ("r5-k1-plain", "s5-w1-plain")}
    for table, rows in headline.items():
        for row in rows:  # each mean of a Welch test is the mean per-class test accuracy of that row of test-results
            assert values[f"{table}/{row}/mean-sd"] == values[f"test-results/{row}/mean-class-acc"], (table, row)
    for name, variant in (("confusion-standard", "mirror"), ("confusion-residual", "plain")):
        # the first header of each table names the variant, so it is part of the key of its first column
        for key in (f"{name}-top/1/true-class-{variant}", f"{name}-groups/prints/class-group-{variant}",
                    f"{name}-recall/engraving/class-{variant}"):
            assert key in values
    for row in ("s5-w0.5-mirror", "s5-w0.5-plain", "r5-k2-mirror", "r5-k2-plain"):  # where the variants were chosen
        assert f"val-results/{row}/mean-class-acc" in values
    for name in ("val-confusion-r5-k2", "val-confusion-r6-nose"):  # H4 reads the plain validation recall of both
        assert f"{name}-recall/gold/class-plain" in values
    # the paper comparison shows each final in its headline variant only, to 2 decimals: S5-w0.5 mirror is
    # 0.78 + seed / 100 + 0.01 (plain would be 80.00), R5-k2 plain 0.84 + seed / 100 (mirror would be 87.00)
    for row, text in (("s5-w0.5-mirror", "81.00 ± 1.00"), ("r5-k2-plain", "86.00 ± 1.00")):
        assert values[f"baselines/{row}/mean-class-acc"] == figures.tex(text), row
    assert [key for key in values if key.startswith("baselines/") and key.endswith("/model")] == [
        f"baselines/{row}/model" for row in ("efficientnet-b3", "resnet50", "efficientnet-b0", "resnet18", "vgg11",
                                               "vgg16", "densenet121", "s5-w0.5-mirror", "r5-k2-plain")]


def test_paper_baselines_are_the_published_values(figures):
    """Parés et al., arXiv:2007.13693 v3, Table 4, row R65k, column FS, written here because the delivery has no
    docs/; in the repository, the dataset card quotes them too, and the two must not drift."""
    published = [("EfficientNet-B3", "85.11"), ("ResNet50", "84.29"), ("EfficientNet-B0", "83.73"),
                 ("ResNet18", "83.33"), ("VGG11", "81.35"), ("VGG16", "81.20"), ("DenseNet121", "73.14")]
    assert [(model, f"{accuracy:.2f}") for model, accuracy in figures.PAPER_BASELINES.items()] == published
    docs = Path(figures.ROOT) / "docs"
    if docs.is_dir():  # the repository: a missing or moved card fails here instead of leaving out the check
        card = (docs / "dataset-card.md").read_text(encoding="utf-8")
        section = card.split("## Reference results from the paper\n")[1].split("\n## ")[0]
        assert re.findall(r"^\| ([^|]+?) \| (\d+\.\d\d)% \|$", section, re.MULTILINE) == published


def test_baselines_table_lists_the_paper_as_published_and_each_group_in_its_variant(tmp_path, figures):
    # classes of different sizes and recalls, so that the per-class standard error differs from one of the pooled
    # recall: 14 classes with 9 of 10 images right, 15 with 1 of 2; each error goes to the next class
    sizes, right = [10] * 14 + [2] * 15, [9] * 14 + [1] * 15
    counts = [[right[i] if j == i else (sizes[i] - right[i]) * (j == (i + 1) % 29) for j in range(29)]
              for i in range(29)]
    for seed, accuracy in ((1, 0.80), (2, 0.82)):
        write_run(tmp_path, f"S5-s{seed}")
        write_eval(tmp_path, f"S5-s{seed}", "test", accuracy, counts)
    markdown = figures.baselines("b", [("S", ["S5-s*"])], ["mirror"], tmp_path, tmp_path / "f")
    published = [f"| {model} | ImageNet-pretrained | {accuracy:.2f} |"
                 for model, accuracy in figures.PAPER_BASELINES.items()]
    # mirror is plain + 1 point in write_eval: 81 and 83, so 82.00 ± 1.41, to the 2 decimals of the paper
    assert markdown.splitlines()[2:] == [*published, "| S, mirror | from scratch | 82.00 ± 1.41 |"]
    # the values for the text: the mean minus each published value, and the standard error of one mean per-class
    # accuracy, (14 * 0.9 * 0.1 / 10 + 15 * 0.5 * 0.5 / 2) ** 0.5 / 29 = 4.88 points (the mean recall 0.693 over all
    # 170 images would give 3.54)
    assert figures.VALUES["b/s-mirror/minus-efficientnet-b3"] == "$-$3.11"
    assert figures.VALUES["b/s-mirror/minus-vgg11"] == "+0.65"
    assert figures.VALUES["b/s-mirror/standard-error"] == "4.88"
    with pytest.raises(ValueError, match="one --variant per group"):
        figures.baselines("c", [("S", ["S5-s*"])], ["mirror", "plain"], tmp_path, tmp_path / "f")


def test_timing_records_the_median_epoch_time_and_the_mean_time_per_run(tmp_path, figures):
    for run_id, seconds, total in (("S5-s1", (40, 10, 11), 70.0), ("S5-s2", (30, 12, 13), 110.0), ("R5-s1", (9, 8), 60.0)):
        write_run(tmp_path, run_id, val_acc=(0.1,) * len(seconds))
        history = (tmp_path / run_id / "history.csv").read_text().splitlines()
        rows = [line.rpartition(",")[0] + f",{second}" for line, second in zip(history[1:], seconds, strict=True)]
        (tmp_path / run_id / "history.csv").write_text("\n".join([history[0], *rows]) + "\n")
        metrics = json.loads((tmp_path / run_id / "metrics.json").read_text())
        (tmp_path / run_id / "metrics.json").write_text(json.dumps({**metrics, "train_seconds": total}))
    times = figures.timing("t", [("Standard CNN", ["S5-s*"]), ("Residual", ["R5-s1"])], tmp_path)
    # the median over all six epochs of both runs (10, 11, 12, 13, 30, 40), so that a slow first epoch does not count
    assert times == {"Standard CNN": (12.5, 90.0), "Residual": (8.5, 60.0)}
    assert {key: text for key, text in figures.VALUES.items() if key.startswith("t/")} == {
        "t/standard-cnn/seconds-per-epoch": "12.5", "t/standard-cnn/minutes-per-run": "1.5",
        "t/residual/seconds-per-epoch": "8.5", "t/residual/minutes-per-run": "1.0"}
    with pytest.raises(ValueError, match="the value t/residual/seconds-per-epoch is written twice"):
        figures.timing("t", [("Residual", ["R5-s1"])], tmp_path)


def test_report_names_only_recorded_runs(figures):
    for command in figures.REPORT:
        args = figures.parse_args(command)
        patterns = report_patterns(args)
        figures.expand(patterns)  # a pattern without a run record in results/ fails


def test_batch_size_check_values_are_the_differences_of_the_3_seed_means_in_the_records(tmp_path, figures):
    """What the report quotes of the batch-size check, recomputed from the records by the reading rule fixed before
    the runs: on the unrounded 3-seed means of best_val_acc, each final at 64 and 256 minus itself at 128, and the
    residual minus the standard final at each size; only runs that trained count, and all 12 did."""
    def mean(group):
        run_dirs = [train.ROOT / "results" / f"{group}-s{seed}" for seed in (1, 2, 3)]
        runs = [json.loads((run_dir / "metrics.json").read_text()) for run_dir in run_dirs]
        assert not any(run["diverged"] or figures.collapsed(figures.read_history(run_dir))
                       for run, run_dir in zip(runs, run_dirs)), group
        return sum(run["best_val_acc"] for run in runs) / 3

    for command in figures.REPORT:
        if "batch" in command[1]:
            figures.run(figures.parse_args(["--figures-dir", str(tmp_path), *command]), echo=False)
    expected = {"standard-batch-size/s7-b64-batch-64": mean("S7-b64") - mean("S5-w0.5"),
                "standard-batch-size/s7-b256-batch-256": mean("S7-b256") - mean("S5-w0.5"),
                "residual-batch-size/r7-b64-batch-64": mean("R7-b64") - mean("R5-k2"),
                "residual-batch-size/r7-b256-batch-256": mean("R7-b256") - mean("R5-k2"),
                "batch-lead-128/r5-k2": mean("R5-k2") - mean("S5-w0.5"),
                "batch-lead-64/r7-b64": mean("R7-b64") - mean("S7-b64"),
                "batch-lead-256/r7-b256": mean("R7-b256") - mean("S7-b256")}
    for row, difference in expected.items():
        assert figures.VALUES[f"{row}/difference-to-first-row-points"] == figures.tex(f"{100 * difference:+.2f}"), row
        assert figures.VALUES[f"{row}/runs"] == "3", row  # no repeated run (-v2) counted twice


REPORT = Path(__file__).resolve().parent / "report" / "report.tex"


@pytest.mark.skipif(shutil.which("latexmk") is None, reason="LaTeX (latexmk) is not installed")
def test_report_builds_without_undefined_references_and_has_at_most_9_pages(tmp_path):
    """At most 9 pages, references and appendices included. It makes the figures, tables and values from the
    run records into tmp_path, as the README's build does into figures/, so it never reads a stale figures/."""
    root = REPORT.parent.parent
    made = subprocess.run([sys.executable, "figures.py", "--figures-dir", str(tmp_path / "figures"), "report"],
                          cwd=root, capture_output=True, text=True)
    assert made.returncode == 0, made.stderr
    # A fresh copy of the sources without the build outputs, so that an old .bbl left in report/ is not reused (latexmk
    # would then skip BibTeX); everything else, hand-made images or a .sty included, is copied.
    shutil.copytree(REPORT.parent, tmp_path / "report", ignore=shutil.ignore_patterns(
        "*.aux", "*.bbl", "*.blg", "*.log", "*.fls", "*.fdb_latexmk", "*.out", "report.pdf"))
    build = subprocess.run(
        ["latexmk", "-pdf", "-cd", "-interaction=nonstopmode", "-halt-on-error", str(tmp_path / "report" / "report.tex")],
        capture_output=True, text=True,
    )
    errors = [line for line in build.stdout.splitlines() if line.startswith("!")]  # TeX starts its errors with "!"
    assert build.returncode == 0, "the report does not build: " + ("\n".join(errors) or build.stdout[-2000:])
    log = (tmp_path / "report" / "report.log").read_text(errors="replace").replace("\n", "")  # TeX wraps its log lines
    # An undefined citation or reference prints as [?] or ?? in the PDF and is only a warning to LaTeX.
    assert "undefined" not in log, re.findall(r"LaTeX Warning: [^.]*undefined", log)
    assert "multiply defined" not in log, re.findall(r"LaTeX Warning: [^.]*multiply defined", log)
    # The figure widths (\columnwidth, \textwidth) exist to avoid an overflow into the margin.
    assert "Overfull \\hbox" not in log, re.findall(r"Overfull \\hbox \([^)]*\)[^.]*", log)
    # A column or page that TeX must stretch to the bottom shows as a hole, for example between a float and the text.
    holes = re.findall(r"Underfull \\vbox \(badness \d+\) has occurred while \\output is active", log)
    assert not holes, holes
    assert "Warning--" not in (tmp_path / "report" / "report.blg").read_text(), "BibTeX warns about references.bib"
    pages = int(re.search(r"Output written on .*?\((\d+) pages?,", log).group(1))
    assert pages <= 9, f"the report has {pages} pages; at most 9 are allowed, references and appendices included"


def test_report_text_names_no_requirement_decision_or_work_package_id():
    """The professor receives the report and the code, not the project's planning documents (.gitattributes), so a
    requirement, decision or work-package ID in the report text means nothing to him; H1 to H5 are defined in the
    report itself. The ID prefixes are written here because the delivery does not contain the list of requirements."""
    identifier = re.compile(r"\b(?:(?:ADV|DATA|DEL|METH|MOD|REP)-\d+|D-\d{3}|WP-\d+)")
    for path in [REPORT, *sorted((REPORT.parent / "sections").glob("*.tex"))]:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            text = re.sub(r"(?<!\\)%.*", "", line)  # a LaTeX comment runs from an unescaped % to the end of the line
            assert not identifier.search(text), f"{path.name}:{number} names {identifier.search(text)[0]}: {text}"
